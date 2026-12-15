"""Small-model E2 natural entity transfer, with paired and matched-norm controls."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from trace_qa.check_stats import cluster_stats
from trace_qa.counterfactual import Component, capture_components, component_hook, matched_random_delta
from trace_qa.io import file_sha256, read_jsonl, write_json, write_jsonl
from trace_qa.popqa import compatible, contains_own_answer
from trace_qa.protocol import answer_metrics, stable_hash
from trace_qa.runtime import LocalRunner
from trace_qa.safety import environment, guard_model_load, model_inventory
from trace_qa.transfer import capture_at, competition, first_divergence


def generate_result(runner, row, cue=None):
    result = runner.generate(row["prompt_token_ids"], max_answer_tokens=50, forced_cue=cue)
    text = runner.tokenizer.decode(result.answer_token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    metrics = answer_metrics(text,row["accepted_answers"]) if result.answer_token_ids else {"em":0,"f1":0.0}
    return {**result.asdict(), "text": text, **metrics}


def measure_direction(runner, own, other, component, alpha, seeds, native_cued, verify_generation=False, neutral_prompt=None):
    prompt, cue = own["prompt_token_ids"], own["cue_token_id"]
    donor = capture_components(runner, other["prompt_token_ids"], cue, [component])[component.key]
    divergence = first_divergence(own["answer_token_ids"], other["answer_token_ids"])
    def odds():
        return competition(runner, prompt, divergence["common_prefix"], divergence["left_token"], divergence["right_token"])
    result = {"recipient_id": own["question_id"], "donor_id": other["question_id"],
              "divergence": divergence, "baseline_cued": native_cued}
    if divergence:
        natural = odds()
        with component_hook(runner, component, len(prompt), lambda before: donor - before, 0):
            identity = odds()
        if natural != identity:
            raise RuntimeError("Alpha-zero entity-competition check failed")
        with component_hook(runner, component, len(prompt), lambda before: donor - before, alpha) as true:
            patched = odds()
        true_norm = float((true.after - true.before).norm())
        controls = []
        for base in seeds:
            seed = int(stable_hash("natural_random", [own["question_id"], other["question_id"], component.key, base])[:8], 16)
            with component_hook(runner, component, len(prompt),
                                lambda before, fixed=seed: matched_random_delta(donor-before, fixed), alpha) as random:
                random_odds = odds()
            random_norm = float((random.after-random.before).norm())
            if abs(true_norm-random_norm) > max(1e-5, true_norm*1e-4):
                raise RuntimeError("Natural-transfer random norm mismatch")
            controls.append({"seed": seed, "logodds": random_odds, "norm": random_norm,
                             "shift_to_donor": natural["own_minus_other_logodds"] - random_odds["own_minus_other_logodds"]})
        donor_last = capture_at(runner, other["prompt_token_ids"], len(prompt)-1, component)
        with component_hook(runner, component, len(prompt)-1, lambda before: donor_last-before, alpha) as question_hook:
            question_patch = odds()
        shift = natural["own_minus_other_logodds"] - patched["own_minus_other_logodds"]
        if component.layer == len(runner.model.model.layers)-1 and component.kind == "mlp":
            if divergence["index"] > 1 and abs(shift) > 1e-6:
                raise RuntimeError("Last-layer MLP cue patch changed a later teacher-forced divergence")
            if abs(natural["own_minus_other_logodds"]-question_patch["own_minus_other_logodds"]) > 1e-6:
                raise RuntimeError("Last-layer MLP question-position patch changed a later divergence")
        result.update(natural=natural, identity=identity, alpha_zero_identical=natural==identity,
                      patched=patched, shift_to_donor=shift, random_controls=controls,
                      true_applied_norm=true_norm, random_shift=sum(c["shift_to_donor"] for c in controls)/len(controls),
                      last_question_applied_norm=float((question_hook.after-question_hook.before).norm()),
                      last_question_patch=question_patch,
                      last_question_shift=natural["own_minus_other_logodds"] - question_patch["own_minus_other_logodds"])
        result["specific_shift"] = shift - result["random_shift"]
    with component_hook(runner, component, len(prompt), lambda before: donor-before, alpha) as hook:
        generated = generate_result(runner, own, cue)
    if len(hook.events) != 1:
        raise RuntimeError("Free-generation transfer patch did not occur once")
    result.update(patched_generation=generated, patch_events=hook.events,
                  true_generation_applied_norm=float((hook.after-hook.before).norm()),
                  patched_accepts_donor=answer_metrics(generated["text"], other["accepted_answers"])["em"],
                  native_accepts_donor=answer_metrics(native_cued["text"], other["accepted_answers"])["em"])
    seed = int(stable_hash("natural_random", [own["question_id"],other["question_id"],component.key,seeds[0]])[:8],16)
    with component_hook(runner,component,len(prompt),lambda before:matched_random_delta(donor-before,seed),alpha) as random_free:
        random_generation = generate_result(runner,own,cue)
    random_norm=float((random_free.after-random_free.before).norm())
    true_norm=result["true_generation_applied_norm"]
    if len(random_free.events)!=1 or abs(random_norm-true_norm)>max(1e-5,true_norm*1e-4):
        raise RuntimeError("Free-generation random control is not one-shot/norm matched")
    result.update(random_generation=random_generation,random_generation_seed=seed,
                  random_generation_applied_norm=random_norm,
                  random_accepts_donor=answer_metrics(random_generation["text"],other["accepted_answers"])["em"])
    if verify_generation:
        with component_hook(runner,component,len(prompt),lambda before:donor-before,0):
            zero=generate_result(runner,own,cue)
        with component_hook(runner,component,len(prompt),lambda before:torch.zeros_like(before),1):
            self_fill=generate_result(runner,own,cue)
        repeated=[generated]
        for _ in range(2):
            with component_hook(runner,component,len(prompt),lambda before:donor-before,alpha):
                repeated.append(generate_result(runner,own,cue))
        if zero!=native_cued or self_fill!=native_cued or any(r!=generated for r in repeated):
            raise RuntimeError("Targeted free-generation identity/repetition check failed")
        with component_hook(runner,component,len(prompt),
                            lambda before:-before*((donor-before).norm()/before.norm().clamp_min(1e-12)),alpha) as shrink_hook:
            shrink=generate_result(runner,own,cue)
        shrink_norm=float((shrink_hook.after-shrink_hook.before).norm())
        if abs(shrink_norm-result["true_generation_applied_norm"])>max(1e-5,result["true_generation_applied_norm"]*1e-4):
            raise RuntimeError("Suppression control is not norm matched")
        with component_hook(runner,component,len(prompt),lambda before:-before,alpha) as ablation_hook:
            ablated=generate_result(runner,own,cue)
        reproduction={"passed":True,"alpha_zero":zero,"self_fill":self_fill,"true_repetitions":repeated,
                      "matched_suppression":shrink,"matched_suppression_applied_norm":shrink_norm,
                      "zero_reference":ablated,"zero_reference_applied_norm":float((ablation_hook.after-ablation_hook.before).norm())}
        if neutral_prompt is not None:
            neutral=capture_components(runner,neutral_prompt,cue,[component])[component.key]
            with component_hook(runner,component,len(prompt),lambda before:neutral-before,alpha):
                reproduction["neutral_donor_generation"]=generate_result(runner,own,cue)
            reproduction["neutral_donor_cue_position"]=len(neutral_prompt)
            reproduction["recipient_cue_position"]=len(prompt)
        result["generation_reproduction"]=reproduction
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--data-manifest", required=True)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--max-answer-tokens", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    config["model"] = str(Path(config["model"]).expanduser())
    data_manifest = json.loads(Path(args.data_manifest).read_text())
    if config["dtype"] != "float32" or config["attention_backend"] != "eager":
        parser.error("Natural-pair discovery uses validated FP32/eager settings")
    for name, digest in data_manifest["tokenizer_sha256"].items():
        if file_sha256(Path(config["model"])/name) != digest:
            parser.error("Tokenizer does not match frozen natural pairs")
    directory = Path(config["pair_directory"])
    for path in (Path(args.data), directory / "discovery_questions.jsonl"):
        assert file_sha256(path) == data_manifest["files_sha256"][path.name]
    if Path(args.data).name != "discovery_pairs.jsonl" or not 1 <= args.limit <= 64 or args.max_answer_tokens != 50:
        parser.error("Use the fixed discovery queue, 1..64 pairs, and 50-token answer budget")
    offset=config.get("pair_offset",0)
    pairs = read_jsonl(args.data)[offset:offset+args.limit]
    if len(pairs)!=args.limit:parser.error("Requested pair range is unavailable")
    lookup = {r["question_id"]: r for r in read_jsonl(directory / "discovery_questions.jsonl")}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "initializing", "config": config, "environment": environment(),
                "started_utc": datetime.now(timezone.utc).isoformat(), "data_manifest_sha256": file_sha256(args.data_manifest),
                "pair_ids": [p["pair_id"] for p in pairs], "split": "discovery",
                "code_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for folder in ("src", "scripts", "configs")
                                for p in sorted((ROOT/folder).rglob("*")) if p.is_file() and p.suffix in (".py", ".json")}}
    for name in manifest["code_sha256"]:
        target = args.output / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, target)
    write_json(args.output / "manifest.json", manifest)
    write_jsonl(args.output / "pairs.jsonl", pairs)
    selected_ids = {p[k] for p in pairs for k in ("left_id", "right_id")}
    write_jsonl(args.output / "questions.jsonl", [lookup[k] for k in sorted(selected_ids)])
    started = time.monotonic()
    try:
        inventory = model_inventory(config["model"])
        manifest["memory_guard"] = guard_model_load({**inventory, "weight_bytes": 2*inventory["weight_bytes"]},
            config["device"], config["max_gpu_gib"], config["reserve_gpu_gib"], config["max_gpu_fraction"], config["reserve_host_gib"])
        torch.set_num_threads(2); torch.manual_seed(config["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_device(config["device"]); torch.cuda.reset_peak_memory_stats()
        runner = LocalRunner.load(config["model"], config["device"], config["max_prompt_tokens"], torch.float32)
        manifest.update(status="running", actual_dtype=str(next(runner.model.parameters()).dtype))
        write_json(args.output / "manifest.json", manifest)
        baseline, results, neutral_cache = [], [], {}
        _, neutral_prompt = runner.prompt(config["neutral_question"])
        manifest["neutral_prompt_token_ids"] = neutral_prompt
        write_json(args.output / "manifest.json", manifest)
        components = [] if config.get("baseline_only",False) else [Component(layer, kind) for layer in config["layers"] for kind in config["components"]]
        with (args.output / "transfers.jsonl").open("w") as stream:
            for index, pair in enumerate(pairs):
                a, b = lookup[pair["left_id"]], lookup[pair["right_id"]]
                assert compatible(a,b) and a["pair_eligible"] and b["pair_eligible"]
                for row in (a,b):
                    assert not contains_own_answer(row["question"], row["normalized_answers"])
                    _, actual = runner.prompt(row["question"])
                    assert actual == row["prompt_token_ids"]
                native_a, cue_a = generate_result(runner,a), generate_result(runner,a,a["cue_token_id"])
                native_b, cue_b = generate_result(runner,b), generate_result(runner,b,b["cue_token_id"])
                cue = a["cue_token_id"]
                if cue not in neutral_cache:
                    neutral_cache[cue] = generate_result(runner, {"prompt_token_ids":neutral_prompt,"accepted_answers":[]},cue)
                neutral = neutral_cache[cue]
                base = {"pair_id": pair["pair_id"], "left_native": native_a, "right_native": native_b,
                        "left_cued": cue_a, "right_cued": cue_b, "both_cued_correct": bool(cue_a["em"] and cue_b["em"]),
                        "cue_only_generation": neutral,
                        "cue_only_left_em":answer_metrics(neutral["text"],a["accepted_answers"])["em"],
                        "cue_only_right_em":answer_metrics(neutral["text"],b["accepted_answers"])["em"]}
                baseline.append(base)
                write_jsonl(args.output / "baselines.jsonl", baseline)
                for component in components:
                    directions = [measure_direction(runner,a,b,component,config["alpha"],config["random_seeds"],cue_a,config.get("verify_generation",False),neutral_prompt),
                                  measure_direction(runner,b,a,component,config["alpha"],config["random_seeds"],cue_b,config.get("verify_generation",False),neutral_prompt)]
                    eligible = [d for d in directions if d["divergence"] is not None]
                    record = {"pair_id": pair["pair_id"], "component": component.key, "cue_token_id": pair["cue_token_id"],
                              "relation": a["relation"], "both_cued_correct": base["both_cued_correct"], "directions": directions}
                    for field in ("shift_to_donor", "random_shift", "specific_shift", "last_question_shift"):
                        record[field] = sum(d[field] for d in eligible)/len(eligible) if eligible else None
                    record["donor_generation_gain"] = sum(d["patched_accepts_donor"]-d["native_accepts_donor"] for d in directions)/2
                    record["specific_donor_generation_gain"] = sum(d["patched_accepts_donor"]-d["random_accepts_donor"] for d in directions)/2
                    results.append(record); stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n"); stream.flush()
                os.fsync(stream.fileno())
                print(f"[{index+1}/{len(pairs)}] natural pair {pair['pair_id']} baseline {cue_a['em']}/{cue_b['em']} done",flush=True)
        summary = {"pairs": len(pairs), "native_correct": sum(r[k]["em"] for r in baseline for k in ("left_native","right_native")),
                   "baseline_only":config.get("baseline_only",False),
                   "cued_correct": sum(r[k]["em"] for r in baseline for k in ("left_cued","right_cued")),
                   "cue_only_correct":sum(r[k] for r in baseline for k in ("cue_only_left_em","cue_only_right_em")),
                   "question_denominator": 2*len(pairs), "both_cued_correct_pairs": sum(r["both_cued_correct"] for r in baseline),
                   "components": {}, "scope": "Gold-defined natural-pair mechanism discovery; not a label-free QA method"}
        for component in components:
            summary["components"][component.key] = {}
            for clean in (False,True):
                chosen = [r for r in results if r["component"] == component.key and (not clean or r["both_cued_correct"])]
                label = "both_cued_correct" if clean else "all_pairs"
                summary["components"][component.key][label] = {field: cluster_stats([r[field] for r in chosen if r[field] is not None],
                    [r["pair_id"] for r in chosen if r[field] is not None]) for field in
                    ("shift_to_donor", "random_shift", "specific_shift", "last_question_shift", "donor_generation_gain", "specific_donor_generation_gain")}
                eligible = [r for r in chosen if r["specific_shift"] is not None]
                by_cue = {}
                for record in eligible:
                    by_cue.setdefault(record["cue_token_id"], []).append(record["specific_shift"])
                cue_means = [sum(values)/len(values) for values in by_cue.values()]
                summary["components"][component.key][label]["cue_macro_specific_shift"] = sum(cue_means)/len(cue_means) if cue_means else None
                leave_out = [sum(r["specific_shift"] for r in eligible if r["cue_token_id"] != cue)
                             / sum(r["cue_token_id"] != cue for r in eligible)
                             for cue in by_cue if sum(r["cue_token_id"] != cue for r in eligible)]
                summary["components"][component.key][label]["leave_one_cue_out_range"] = [min(leave_out),max(leave_out)] if leave_out else None
        summary.update(wall_seconds=time.monotonic()-started,
                       peak_host_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                       peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                       peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
        write_json(args.output / "summary.json", summary)
        manifest.update(status="complete", wall_seconds=summary["wall_seconds"])
        write_json(args.output / "manifest.json", manifest)
        print(json.dumps({k:v for k,v in summary.items() if k != "components"},indent=2),flush=True)
    except Exception as error:
        manifest.update(status="failed",error=str(error)); write_json(args.output / "manifest.json",manifest)
        raise


if __name__ == "__main__":
    main()
