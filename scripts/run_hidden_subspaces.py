"""Compare full, signed sparse and cross-question MLP patches in actual decoding."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from trace_qa.counterfactual import mlp_activation_hook
from trace_qa.hidden import capture_states
from trace_qa.io import file_sha256, read_jsonl, write_json
from trace_qa.protocol import answer_metrics, stable_hash
from trace_qa.runtime import LocalRunner
from trace_qa.safety import environment, guard_model_load, model_inventory


def vectors(difference, down, pair, bases, config):
    zero = torch.zeros_like(difference)
    if config.get("mode") == "contrast":
        yield "natural", zero
        yield "reverse_full", -difference
        reference_norm = down(difference).norm()
        for replicate in range(config["random_replicates"]):
            seed = int(stable_hash("question_contrast_random", [pair["pair_id"], replicate], config["seed"])[:8], 16)
            noise = torch.randn(difference.shape, generator=torch.Generator().manual_seed(seed)).to(difference.device)
            noise *= reference_norm / down(noise).norm().clamp_min(1e-12)
            yield f"random_reverse_{replicate}", noise
        return
    selected = pair["selected_units"]
    sparse = zero.clone()
    sparse[selected] = difference[selected]
    yield "natural", zero
    yield "full", difference
    yield "sparse32", sparse
    yield "complement32", difference - sparse
    eligible = torch.tensor([i for i in range(len(difference)) if i not in selected])
    norm = down(sparse).norm()
    for replicate in range(config["random_replicates"]):
        seed = int(stable_hash("cohort_sparse", [pair["pair_id"], replicate], config["seed"])[:8], 16)
        chosen = eligible[torch.randperm(len(eligible), generator=torch.Generator().manual_seed(seed))[:config["sparse_count"]]]
        candidate = zero.clone()
        candidate[chosen.to(difference.device)] = difference[chosen.to(difference.device)]
        denominator = down(candidate).norm()
        if denominator < 1e-12 and norm > 0:
            raise RuntimeError("Random feature mask has zero projected norm")
        candidate *= norm / denominator.clamp_min(1e-12)
        yield f"random_sparse_{replicate}", candidate
    for rank in config["ranks"]:
        basis = torch.from_numpy(bases["learned"][:, :rank].copy()).to(difference.device)
        if "output_basis" in bases:
            output_basis = torch.from_numpy(bases["output_basis"][:, :rank].copy()).to(difference.device)
            projected = basis @ (output_basis.T @ down(difference))
        else:
            projected = basis @ (basis.T @ difference)
        yield f"subspace{rank}", projected
        reference_norm = down(projected).norm()
        for replicate in range(config["random_replicates"]):
            random = torch.from_numpy(bases["random"][replicate, :, :rank].copy()).to(difference.device)
            candidate = random @ (random.T @ difference)
            candidate *= reference_norm / down(candidate).norm().clamp_min(1e-12)
            yield f"random_subspace{rank}_{replicate}", candidate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data")
    parser.add_argument("--data-manifest")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--max-answer-tokens", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    prepared = Path(config["prepared"])
    preparation = json.loads((prepared / "manifest.json").read_text())
    preparation_config = (json.loads(Path(config["preparation_config"]).read_text())
                          if config.get("preparation_config") else config)
    assert preparation["status"] == "complete" and preparation["config"] == preparation_config
    if config.get("preparation_config"):
        assert all(config[key] == value for key, value in preparation_config.items() if key != "plan_file")
    all_pairs = read_jsonl(prepared / "pairs.jsonl")
    pairs = [p for p in all_pairs if p["test_generation"]][:args.limit]
    for name in ("pairs.jsonl", "weights.npz", "features.npz"):
        assert file_sha256(prepared / name) == preparation["output_sha256"][name]
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "initializing", "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "environment": environment(), "pairs": len(pairs), "directions": len(pairs) * 2,
        "weights_edited": False, "vector_width": 4864, "vector_dtype": "<f4",
        "source_sha256": {str(p): file_sha256(p) for p in (Path(args.config), Path(config["plan_file"]), prepared / "manifest.json")},
        "code_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for folder in ("src", "scripts", "configs", "tests")
                        for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in (".py", ".json")}}
    for name in manifest["code_sha256"]:
        destination = args.output / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    write_json(args.output / "manifest.json", manifest)
    started = time.monotonic()
    captured = {"features": np.zeros((len(all_pairs), 2, 4864), dtype=np.float32),
                "residuals": np.zeros((len(all_pairs), 2, 896), dtype=np.float32)}
    source_features = np.load(prepared / "features.npz")["cue"]
    maximum_reconstruction = maximum_generation_norm_error = maximum_source_score_error = 0.0
    maximum_feature_delta = 0.0
    count = 0
    try:
        inventory = model_inventory(config["model"])
        manifest["memory_guard"] = guard_model_load(
            {**inventory, "weight_bytes": inventory["weight_bytes"] * 2}, config["device"],
            config["max_gpu_gib"], config["reserve_gpu_gib"], config["max_gpu_fraction"], config["reserve_host_gib"])
        torch.set_num_threads(config["cpu_threads"])
        torch.manual_seed(config["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_device(config["device"])
        torch.cuda.reset_peak_memory_stats()
        runner = LocalRunner.load(config["model"], config["device"], config["max_prompt_tokens"], torch.float32)
        layer = config["layer"]
        assert layer == len(runner.model.model.layers) - 1
        down = runner.model.model.layers[layer].mlp.down_proj
        assert np.array_equal(down.weight.cpu().numpy(), np.load(prepared / "weights.npz")["down"])
        manifest["status"] = "running"
        write_json(args.output / "manifest.json", manifest)
        with (args.output / "interventions.jsonl").open("w") as stream, (args.output / "patches.f32").open("wb") as bank:
            for number, pair in enumerate(pairs):
                index = pair["pair_index"]
                assert pair["divergence"]["index"] == 1
                features, residuals = [], []
                for side in ("left", "right"):
                    row = pair[side]
                    prompt = row["prompt_token_ids"]
                    assert row["split"] == "discovery" and runner.prompt(row["question"])[1] == prompt
                    with mlp_activation_hook(runner, layer, len(prompt)) as hook:
                        runner.forward(prompt + [pair["cue_token_id"]], use_cache=False, last_only=True)
                    features.append(hook.before)
                    values = capture_states(runner, prompt + [pair["cue_token_id"]], [len(prompt)])
                    residuals.append(values["states"][0, layer, 3])
                feature_array = torch.stack(features).cpu().numpy()
                maximum_feature_delta = max(maximum_feature_delta, float(np.max(np.abs(feature_array-source_features[index]))))
                assert np.allclose(feature_array, source_features[index], atol=1e-3, rtol=1e-4)
                captured["features"][index] = feature_array
                captured["residuals"][index] = torch.stack(residuals).cpu().numpy()
                basis_file = prepared / pair["subspace_file"]
                assert file_sha256(basis_file) == preparation["output_sha256"][basis_file.name]
                bases = np.load(basis_file)
                patch_vectors = list(vectors(features[1]-features[0], down, pair, bases, config))
                if config.get("only_subspaces"):
                    patch_vectors = [(name, value) for name, value in patch_vectors
                                     if name in ("natural", "full") or "subspace" in name]
                expected_methods = 5 if config.get("mode") == "contrast" else 10 if config.get("only_subspaces") else 15
                assert len(patch_vectors) == expected_methods
                natural_correct = []
                for side_index, side in enumerate(("left", "right")):
                    own, donor = pair[side], pair["right" if side == "left" else "left"]
                    prompt, cue = own["prompt_token_ids"], pair["cue_token_id"]
                    position = len(prompt)
                    own_token = pair["divergence"][side + "_token"]
                    donor_token = pair["divergence"][("right" if side == "left" else "left") + "_token"]
                    natural_margin = None
                    for method, left_vector in patch_vectors:
                        vector = left_vector if side_index == 0 else -left_vector
                        with mlp_activation_hook(runner, layer, position, vector, config["alpha"]) as forward_hook:
                            logits = runner.forward(prompt + [cue], use_cache=False, last_only=True).logits[0, -1].float()
                        assert len(forward_hook.events) == 1
                        delta = down(forward_hook.after-forward_hook.before)
                        actual_norm = float(delta.norm())
                        predicted = runner.model.lm_head(runner.model.model.norm(residuals[side_index] + delta)).float()
                        error = float((predicted[[own_token, donor_token]]-logits[[own_token, donor_token]]).abs().max())
                        maximum_reconstruction = max(maximum_reconstruction, error)
                        assert error < 1e-3 and int(predicted.argmax()) == int(logits.argmax())
                        margin = float(logits[own_token]-logits[donor_token])
                        if method == "natural":
                            natural_margin = margin
                            old_margin = pair[side + "_expected_logodds"] * (1 if side_index == 0 else -1)
                            maximum_source_score_error = max(maximum_source_score_error, abs(margin-old_margin))
                            assert abs(margin-old_margin) < 1e-3
                        with mlp_activation_hook(runner, layer, position, vector, config["alpha"]) as generation_hook:
                            generated = runner.generate(prompt, max_answer_tokens=args.max_answer_tokens, forced_cue=cue)
                        assert len(generation_hook.events) == 1
                        generation_norm = float(down(generation_hook.after-generation_hook.before).norm())
                        norm_error = abs(generation_norm-actual_norm)
                        maximum_generation_norm_error = max(maximum_generation_norm_error, norm_error)
                        assert norm_error < max(1e-4, actual_norm*1e-4)
                        text = runner.tokenizer.decode(generated.answer_token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        own_em = answer_metrics(text, own["accepted_answers"])["em"]
                        donor_em = answer_metrics(text, donor["accepted_answers"])["em"]
                        if method == "natural":
                            natural_correct.append(own_em)
                        vector_cpu = vector.cpu().numpy().astype("<f4", copy=False)
                        bank.write(vector_cpu.tobytes())
                        row = {"vector_index": count, "pair_index": index, "pair_id": pair["pair_id"], "cohort": pair["cohort"],
                            "both_cued_correct": pair["both_cued_correct"], "cue_token_id": cue, "side": side, "method": method,
                            "position": position, "alpha": config["alpha"], "own_token": own_token, "donor_token": donor_token,
                            "margin": margin, "shift_to_donor": natural_margin-margin, "top_token": int(logits.argmax()),
                            "output_norm": actual_norm, "generation_output_norm": generation_norm,
                            "forward_events": forward_hook.events, "generation_events": generation_hook.events,
                            "generation": {**generated.asdict(), "text": text}, "accepts_own": own_em, "accepts_donor": donor_em}
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                        count += 1
                    stream.flush()
                    bank.flush()
                assert bool(all(natural_correct)) == pair["both_cued_correct"]
                if (number + 1) % 4 == 0:
                    print(f"Completed {number+1}/{len(pairs)} pairs ({count} records)", flush=True)
            np.savez(args.output / "native_states.npz", **captured,
                     captured_indices=np.array([p["pair_index"] for p in pairs]))
        assert not runner.active_hooks
        validation = {"passed": True, "pairs": len(pairs), "records": count,
            "max_feature_source_delta": maximum_feature_delta, "max_source_score_delta": maximum_source_score_error,
            "max_readout_reconstruction_delta": maximum_reconstruction, "max_cached_norm_delta": maximum_generation_norm_error,
            "checks": ["exact source prompts", "frozen model/down weights", "first-suffix-only free generation", "one-shot input hook",
                       "actual full-vocabulary argmax reconstruction", "cached/full patch norm agreement", "frozen baseline labels"]}
        write_json(args.output / "validation.json", validation)
        write_json(args.output / "summary.json", {"pairs": len(pairs), "records": count, "wall_seconds": time.monotonic()-started,
            "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
            "torch_peak_allocated_gib": torch.cuda.max_memory_allocated()/1024**3,
            "torch_peak_reserved_gib": torch.cuda.max_memory_reserved()/1024**3})
        manifest.update(status="complete", vector_count=count,
                        output_sha256={p.name: file_sha256(p) for p in args.output.iterdir() if p.is_file() and p.name != "manifest.json"})
        write_json(args.output / "manifest.json", manifest)
    except Exception as error:
        manifest.update(status="failed", error=str(error), completed_records=count)
        write_json(args.output / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
