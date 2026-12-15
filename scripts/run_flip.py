"""Confirmatory first-divergence study (see configs/flip_protocol_20261203.json).

Stages, all for one model:
  pools    label-free Char36 pools for discovery and validation questions
  fit      discovery only: answer prior, late-MLP means, ridge linear lens
  trace    per item: exact DLA, raw/linear-lens margins per layer, prior, interventions
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from trace_qa.e1 import evaluate_pool
from trace_qa.flip import Model, Recorder, band_layers, late_layers, select_item


def read(path):
    return [json.loads(line) for line in open(path)]


def stage_pools(model, protocol, out, splits):
    for split in splits:
        path = protocol["questions"][split]
        target = out / f"pools_{split}.jsonl"
        done = {r["question_id"] for r in read(target)} if target.exists() else set()
        rows = read(path)[:protocol["max_questions"][split]]
        start = time.time()
        with open(target, "a") as f:
            for i, row in enumerate(rows):
                if row["question_id"] in done:
                    continue
                prompt = model.prompt(row["question"])
                candidates = model.pool(prompt, protocol["max_answer_tokens"])
                # Labels are consulted only after the full pool exists.
                evaluation = evaluate_pool(candidates, row["accepted_answers"])
                f.write(json.dumps({"question_id": row["question_id"], "question": row["question"],
                                    "accepted_answers": row["accepted_answers"], "prompt_token_ids": prompt,
                                    "candidates": candidates, "evaluation": evaluation}) + "\n")
                f.flush()
                if i % 50 == 0:
                    print(f"pools {split} {i}/{len(rows)} {time.time() - start:.0f}s", flush=True)


@torch.inference_mode()
def stage_fit(model, protocol, out):
    records = read(out / "pools_discovery.jsonl")
    K, d = model.n_layers, model.model.config.hidden_size
    dev = model.device
    norm = model.model.model.norm
    # Answer prior and late-MLP means: answer position of discovery prompts.
    prompts = [r["prompt_token_ids"] for r in records]
    random.Random(protocol["seed"]).shuffle(prompts)
    prompts = prompts[:protocol["prior_prompts"]]
    prior = torch.zeros(model.model.config.vocab_size, device=dev, dtype=torch.float64)
    means = torch.zeros(K, d, device=dev, dtype=torch.float64)
    with Recorder(model) as rec:
        for ids in prompts:
            logits = model.model(torch.tensor([ids], device=dev)).logits[0, -1].float()
            prior += logits.log_softmax(-1).double()
            means += torch.stack([rec.out[("mlp", i)][0] for i in range(K)]).double()
    prior /= len(prompts)
    means /= len(prompts)
    # Ridge linear lens: RMS-normalized residual after block l -> final normed state.
    captured = {}
    hooks = [layer.register_forward_hook(lambda m, a, o, i=i: captured.__setitem__(
        i, (o[0] if isinstance(o, tuple) else o)[0].float())) for i, layer in enumerate(model.layers)]
    hooks.append(norm.register_forward_hook(lambda m, a, o: captured.__setitem__("final", o[0].float())))
    stats = {s: {"xx": torch.zeros(K, d + 1, d + 1, device=dev, dtype=torch.float64),
                 "xy": torch.zeros(K, d + 1, d, device=dev, dtype=torch.float64),
                 "yy": torch.zeros((), device=dev, dtype=torch.float64), "n": 0} for s in ("train", "hold")}
    per_question = protocol["lens_candidates_per_question"]
    try:
        for qi, record in enumerate(records):
            split = "hold" if qi % 10 == 0 else "train"
            cands = [c for c in record["candidates"] if c["answer_token_ids"]]
            cands = cands[:1] + sorted(cands[1:], key=lambda c: -c["ll_mean"])[:per_question - 1]
            for cand in cands:
                prompt = record["prompt_token_ids"]
                ids = torch.tensor([prompt + cand["answer_token_ids"]], device=dev)
                model.model(ids)
                lo, hi = len(prompt) - 1, ids.shape[1] - 1
                y = captured["final"][lo:hi].double()
                st = stats[split]
                st["yy"] += (y * y).sum()
                st["n"] += y.shape[0]
                for i in range(K):
                    h = captured[i][lo:hi]
                    x = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
                    x = torch.cat([x, torch.ones_like(x[:, :1])], 1).double()
                    st["xx"][i] += x.T @ x
                    st["xy"][i] += x.T @ y
    finally:
        for h in hooks:
            h.remove()
    lens = torch.zeros(K, d + 1, d, device=dev, dtype=torch.float32)
    report = []
    eye = torch.eye(d + 1, device=dev, dtype=torch.float64)
    tr, ho = stats["train"], stats["hold"]
    for i in range(K):
        scale = torch.diagonal(tr["xx"][i]).mean()
        best = None
        for lam in protocol["lens_ridge_grid"]:
            A = torch.linalg.solve(tr["xx"][i] + lam * scale * eye, tr["xy"][i])
            mse = (ho["yy"] - 2 * (A * ho["xy"][i]).sum() + (A * (ho["xx"][i] @ A)).sum()) / ho["n"]
            if best is None or mse < best[0]:
                best = (float(mse), lam, A)
        lens[i] = best[2].float()
        report.append({"layer": i, "holdout_mse": best[0], "ridge": best[1],
                       "holdout_y_power": float(ho["yy"] / ho["n"])})
        del best
    torch.save({"prior": prior.float().cpu(), "mlp_means": means.float().cpu(), "lens": lens.half().cpu(),
                "lens_report": report, "prior_prompts": len(prompts),
                "train_positions": tr["n"], "holdout_positions": ho["n"]}, out / "fit.pt")
    json.dump({"lens_report": report, "train_positions": tr["n"], "holdout_positions": ho["n"]},
              open(out / "fit_report.json", "w"), indent=1)
    print(f"fit: lens train positions {tr['n']} holdout {ho['n']}", flush=True)


@torch.inference_mode()
def stage_trace(model, protocol, out, split):
    fit = torch.load(out / "fit.pt")
    dev = model.device
    K = model.n_layers
    prior = fit["prior"].to(dev)
    lens = fit["lens"].to(dev).float()
    means = fit["mlp_means"].to(dev)
    late = late_layers(K, protocol["late_fraction"])
    mid_layer = band_layers(K, *protocol["contrast_layer_depth"])[0]
    norm = model.model.model.norm
    gamma, eps = norm.weight.float(), norm.variance_epsilon
    W = model.model.lm_head.weight
    embed = model.model.model.embed_tokens
    rows, excluded = [], {}
    for record in read(out / f"pools_{split}.jsonl"):
        item, reason = select_item(record)
        if item is None:
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        ids = torch.tensor([item["prefix"]], device=dev)
        toks = {k: item[k] for k in ("winner", "correct", "foil")}
        dirs = {"cw": W[toks["correct"]].float() - W[toks["winner"]].float(),
                "cf": W[toks["correct"]].float() - W[toks["foil"]].float(),
                "wf": W[toks["winner"]].float() - W[toks["foil"]].float()}
        with Recorder(model) as rec:
            logits = model.model(ids).logits[0, -1].float()
            e = embed(ids)[0, -1].float()
            resid = rec.residuals(e[None])[0]
            attn = torch.stack([rec.out[("attn", i)][0] for i in range(K)])
            mlp = torch.stack([rec.out[("mlp", i)][0] for i in range(K)])
            rec.edit = {i: means[i] for i in late}
            centered = model.model(ids).logits[0, -1].float()
        scale = torch.rsqrt(resid[-1].pow(2).mean() + eps)
        x = resid * torch.rsqrt(resid.pow(2).mean(-1, keepdim=True) + 1e-6)
        lens_state = torch.einsum("ki,kid->kd", torch.cat([x, torch.ones_like(x[:, :1])], 1), lens)
        raw_state = norm(resid.to(norm.weight.dtype)).float()
        row = {k: item[k] for k in ("group", "question_id", "winner", "correct", "foil")}
        for name, v in dirs.items():
            w = gamma * v * scale
            row[f"dla_attn_{name}"] = (attn @ w).tolist()
            row[f"dla_mlp_{name}"] = (mlp @ w).tolist()
            row[f"dla_embed_{name}"] = float(e @ w)
            row[f"raw_{name}"] = (raw_state @ v).tolist()
            row[f"lens_{name}"] = (lens_state @ v).tolist()
            letter = {"c": toks["correct"], "w": toks["winner"], "f": toks["foil"]}
            row[f"prior_{name}"] = float(prior[letter[name[0]]] - prior[letter[name[1]]])
        row["final_cw"] = float(logits[toks["correct"]] - logits[toks["winner"]])
        row["final_cf"] = float(logits[toks["correct"]] - logits[toks["foil"]])
        row["dla_check"] = abs(row["final_cw"] - row["dla_embed_cw"] - sum(row["dla_attn_cw"]) - sum(row["dla_mlp_cw"]))
        logp = logits.log_softmax(-1)
        mid = (lens_state[mid_layer] @ W.float().T).log_softmax(-1)
        settings = {"none": logits, "mean_center_late_mlp": centered}
        for lam in protocol["prior_lambdas"]:
            settings[f"prior_{lam}"] = logp - lam * prior
        for lam in protocol["contrast_lambdas"]:
            settings[f"layer_contrast_{lam}"] = logp - lam * mid
        row["top1_correct"] = {k: int(v.argmax()) == toks["correct"] for k, v in settings.items()}
        row["top1_winner"] = {k: int(v.argmax()) == toks["winner"] for k, v in settings.items()}
        rows.append(row)
    with open(out / f"trace_{split}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    worst = max(r["dla_check"] for r in rows)
    meta = {"split": split, "items": len(rows), "excluded": excluded, "late_layers": late,
            "contrast_layer": mid_layer, "max_dla_error": worst}
    json.dump(meta, open(out / f"trace_{split}_meta.json", "w"), indent=1)
    print(json.dumps(meta), flush=True)
    if worst > protocol["max_dla_error"]:
        raise RuntimeError(f"DLA does not reconstruct the final margin: {worst}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stages", default="pools,fit,trace")
    parser.add_argument("--splits", default="discovery", help="splits to pool and trace")
    parser.add_argument("--pool-splits", help="splits to pool (default: --splits plus discovery)")
    args = parser.parse_args()
    protocol = json.load(open(args.protocol))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = Model(args.model, torch.float32)
    json.dump({"model": args.model, "protocol": args.protocol, "torch": torch.__version__,
               "n_layers": model.n_layers}, open(out / "manifest.json", "w"), indent=1)
    stages = args.stages.split(",")
    if "pools" in stages:
        pool_splits = args.pool_splits.split(",") if args.pool_splits else \
            list(dict.fromkeys(["discovery", *args.splits.split(",")]))
        stage_pools(model, protocol, out, pool_splits)
    if "fit" in stages:
        stage_fit(model, protocol, out)
    if "trace" in stages:
        for split in args.splits.split(","):
            stage_trace(model, protocol, out, split)


if __name__ == "__main__":
    main()
