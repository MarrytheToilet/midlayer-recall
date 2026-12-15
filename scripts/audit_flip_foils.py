"""Counterpart to collect_flip_prompt_states.py. Score fixed questions with alternative foils.

The original ridge readout is reported for the original foil only. The shared
ridge uses discovery prompt positions only. No evaluation label enters fitting.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

if __package__:
    from .audit_flip_choices import write
else:
    from audit_flip_choices import write

LABELS = ("top", "second", "nearest", "uniform")


def select_rivals(pool, trace):
    """Match the original selection rule, then change only the incorrect rival."""
    cs = [c for c in pool if c["scorable"] and c["answer_token_ids"]]

    def first(c):
        return c["answer_token_ids"][0]

    correct = {first(c) for c in cs if c["em"]}
    by_id = {first(c): c for c in cs}
    if (
        len(by_id) != len(cs)
        or trace["correct"] not in correct
        or first(pool[0]) != trace["winner"]
    ):
        raise ValueError("Candidate identity mismatch")
    orig = [c for c in cs if first(c) not in correct and first(c) != trace["winner"]]
    ranked = sorted(orig, key=lambda c: -c["ll_mean"])
    if len(ranked) < 2 or first(ranked[0]) != trace["foil"]:
        raise ValueError("Original foil mismatch or insufficient alternatives")
    score = by_id[trace["correct"]]["token_logprobs"][0]
    nearest = min(orig, key=lambda x: abs(x["token_logprobs"][0] - score))
    ids = [trace["winner"], trace["correct"], first(nearest)] + [
        first(c) for c in ranked
    ]
    return ids, [abs(by_id[t]["token_logprobs"][0] - score) for t in ids]


def records(keys):
    archive = {}
    for dataset, split, index, qid in keys:
        key = (dataset, split)
        if key not in archive:
            folder = "flip_popqa" if dataset == "PopQA" else "flip"
            path = Path("outputs") / folder / "Qwen3-4B"
            with (path / f"trace_{split}.jsonl").open() as source:
                traces = {r["question_id"]: r for r in map(json.loads, source)}
            items = {}
            with (path / f"pools_{split}.jsonl").open() as source:
                for j, q in enumerate(map(json.loads, source)):
                    trace = traces.get(q["question_id"])
                    if trace is not None:
                        ids, diffs = select_rivals(q["candidates"], trace)
                        items[j] = trace, ids, diffs
            archive[key] = items
        rec = archive[key][index]
        assert rec[0]["question_id"] == qid
        yield rec


def normalized(h):
    return h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)


def shared_fit(states, protocol, root):
    """Solve the ridge problem in sample space, using a fixed validation fold."""
    assert states["layers"] == list(range(14, 25)) + [35]
    for ds in ["TriviaQA", "PopQA"]:
        assert [
            i
            for name, split, i, q in states["keys"]
            if name == ds and split == "discovery"
        ] == list(range(500))
    hold = torch.tensor([i % 10 == 0 for _, _, i, _ in states["keys"]])
    y = (normalized(states["states"][-1]) * states["gain"]).double()
    result = []
    info = []
    for layer, h in zip(states["layers"][:-1], states["states"][:-1]):
        x = torch.cat(
            [normalized(h).double(), torch.ones(len(y), 1, dtype=torch.double)], dim=1
        )
        x0 = x[~hold]
        K = x0 @ x0.T
        scale = x0.square().sum() / x0.shape[1]
        vals, vecs = torch.linalg.eigh(K)
        basis = vecs.T @ y[~hold]
        test = x[hold] @ x0.T @ vecs

        def evaluate(lam):
            coeff = basis / (vals[:, None] + lam * scale)
            err = ((test @ coeff - y[hold]) ** 2).sum(1).mean().item()
            return err, lam, coeff

        mse, lam, coeff = min(
            map(evaluate, protocol["lens_ridge_grid"]), key=lambda v: v[0]
        )
        result.append((x0.T @ (vecs @ coeff)).float())
        info.append(dict(block=layer + 1, ridge=lam, holdout_mse=mse))
    write(root / "shared_fit.csv", info)
    return torch.stack(result)


def states_for_scores(data, maps):
    assert data["layers"] == list(range(14, 25))
    x = normalized(data["states"])
    out = {"raw": x * data["gain"]}
    if maps is not None:
        unit = torch.ones((*x.shape[:2], 1))
        out["shared"] = torch.bmm(torch.cat([x, unit], dim=-1), maps)
    return out


def evaluate(data, weight, maps):
    details = list(records(data["keys"]))
    states = states_for_scores(data, maps)
    out = []
    for i, ((ds, split, idx, qid), (row, ids, gap)) in enumerate(
        zip(data["keys"], details)
    ):
        vectors = weight[ids].float()
        for view, H in states.items():
            m = H[:, i, :] @ (vectors - vectors[0]).T
            if view == "raw":
                c0 = np.array(row["raw_cw"])[14:25]
                f0 = -np.array(row["raw_wf"])[14:25]
                maxerr = np.max(
                    np.abs(m[:, [1, 3]].numpy() - np.stack([c0, f0], axis=1))
                )
                disagree = int(
                    (c0.mean() > 0) != (m[:, 1].mean().item() > 0)
                    or (f0.mean() > 0) != (m[:, 3].mean().item() > 0)
                )
            else:
                maxerr = disagree = None
            means = m.double().mean(dim=0).numpy()
            leads = (means > 0).astype(float)
            for rule, k in zip(LABELS, [3, 4, 2, slice(3, None)]):
                out.append(
                    dict(
                        dataset=ds,
                        split=split,
                        index=idx,
                        group=row["group"],
                        readout=view,
                        foil=rule,
                        c_lead=leads[1],
                        f_lead=np.mean(leads[k]),
                        cf=means[1] - np.mean(means[k]),
                        final_distance=np.mean(gap[k]),
                        raw_max_error=maxerr,
                        raw_disagree=disagree,
                    )
                )
    return out


def summarize(rows, protocol):
    out = []
    for ds, view, rule in sorted(
        {(r["dataset"], r["readout"], r["foil"]) for r in rows}
    ):
        s = [
            r
            for r in rows
            if (r["dataset"], r["readout"], r["foil"]) == (ds, view, rule)
        ]
        flips = [r for r in s if r["group"] == "flip"]
        ctrl = [r for r in s if r["group"] == "control"]
        assert len(flips) == (337 if ds == "TriviaQA" else 175)
        leads = np.array([[r["c_lead"], r["f_lead"]] for r in flips])
        d = leads[:, 0] - leads[:, 1]
        rng = np.random.default_rng(protocol["seed"])
        idx = rng.integers(
            len(d), size=(protocol["hypotheses"]["bootstrap"]["samples"], len(d))
        )
        lo, hi = 100 * np.percentile(d[idx].mean(axis=1), [5, 95])
        if ctrl:
            assert len(ctrl) == (572 if ds == "TriviaQA" else 205)
            c = np.array([r["cf"] for r in ctrl])
            ci = rng.integers(len(c), size=(len(idx), len(c)))
            lower = np.percentile(c[ci].mean(axis=1), 5)
        out.append(
            dict(
                dataset=ds,
                readout=view,
                foil=rule,
                flips=len(d),
                control_n=len(ctrl),
                control_margin=c.mean() if ctrl else "",
                control_lower=lower if ctrl else "",
                flip_margin=np.mean([r["cf"] for r in flips]),
                correct_pct=100 * leads[:, 0].mean(),
                foil_pct=100 * leads[:, 1].mean(),
                excess_pp=100 * d.mean(),
                low_pp=lo,
                high_pp=hi,
                distance=np.mean([r["final_distance"] for r in flips]),
            )
        )
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--root", type=Path, default=Path("outputs/flip_camera_revision/robustness")
    )
    p.add_argument("--stage", choices=["raw", "discovery", "full"], default="full")
    args = p.parse_args()
    torch.set_num_threads(3)
    root = args.root
    protocol = json.loads(Path("configs/flip_protocol_20261203.json").read_text())

    def load(section):
        return torch.load(root / f"{section}.pt", weights_only=True, map_location="cpu")

    index = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    key = "model.embed_tokens.weight"
    with safe_open(args.model / index[key], framework="pt", device="cpu") as f:
        weight = f.get_tensor(key)
    maps = (
        None if args.stage == "raw" else shared_fit(load("discovery"), protocol, root)
    )
    rows = evaluate(load("flip"), weight, maps)
    if args.stage == "full":
        rows.extend(evaluate(load("control"), weight, maps))
    for group in ["flip", "control"]:
        raw = [
            r
            for r in rows
            if r["foil"] == "top" and r["readout"] == "raw" and r["group"] == group
        ]
        if raw:
            print(
                group,
                len(raw),
                "max logit error",
                max(r["raw_max_error"] for r in raw),
                "items with changed raw indicators",
                sum(r["raw_disagree"] for r in raw),
            )
    write(root / f"{args.stage}_items.csv", rows)
    summary = summarize(rows, protocol)
    write(root / f"{args.stage}_foils.csv", summary)
    for r in summary:
        print(
            r["dataset"],
            r["readout"],
            r["foil"],
            round(r["excess_pp"], 2),
            round(r["control_margin"], 2) if r["control_n"] else "-",
        )


if __name__ == "__main__":
    main()
