"""Post-primary checks on reference prompts, without any model calls."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_popqa_decoys import write_csv
from trace_qa.popqa_decoys import draw_indices, sha, uniform_pass
from trace_qa.popqa_matching import disjoint_matched, nearest_disjoint, strongest_expected


def audit(folder, cfg, setup, setup_hash, no_probe):
    data = dict(np.load(folder / "reference.npz"))
    items = json.loads((folder / "reference_items.json").read_text())
    passed = {}
    for reader in ("raw", "ridge"):
        peak = data[reader + "_peak"]
        passed[reader] = peak[:, :1] > peak
    heads = {("raw", -1): passed["raw"], ("ridge", -1): passed["ridge"]}
    two = passed["raw"] & passed["ridge"]
    heads["raw+ridge", -1] = two
    if not no_probe:
        meta = json.loads((folder / "probe_metadata.json").read_text())
        assert meta["setup_sha256"] == setup_hash
        assert meta["reference_sha256"] == sha(folder / "reference.npz")
        assert [r["seed"] for r in meta["runs"]] == setup["seeds"]
        peaks = np.load(folder / "probe.npz")["peaks"]
        assert np.isfinite(peaks).all()
        assert peaks.shape == (len(setup["seeds"]), 2, *data["ids"].shape)
        for j, seed in enumerate(setup["seeds"]):
            for a, r in enumerate(("probe", "random")):
                p = peaks[j, a]
                wins = p[:, :1] > p
                heads[r, seed] = wins
                heads["consensus" if not a else "random_consensus", seed] = two & wins
    stats, diagnostics, sample = defaultdict(list), [], []
    k = max(cfg["decoy_counts"])
    for i, row in enumerate(items):
        if row["group"] != "flip" or not row["content_target"]:
            continue
        ids, final = data["ids"][i], data["final"][i].astype(float)
        ix = {int(t): j for j, t in enumerate(ids) if t != row["target"]}
        pools = [[ix[v] for v in row[src] if v != row["winner"]] for src in ("other", "same")]
        if min(map(len, pools)) < k:
            continue
        left, right = [sorted(p, key=lambda j: (-final[j], ids[j])) for p in pools]
        uniforms = (left, right)
        draws = [[p[j] for j in draw_indices(len(p), cfg["draw_seed"], row["id"], name)]
                 for p, name in zip(map(sorted, pools), ("relation", "same"))]
        shared = set(left) & set(right)
        disjoint = [[t for t in p if t not in shared] for p in uniforms]
        rules = {"uniform": uniforms, "top_final": (left[:k], right[:k])}
        if len(shared) >= k:
            # Keep the relation bank. Vary only whether its tokens must be generated here.
            rules["relation_vs_intersection"] = left, sorted(shared)
            rules["original_on_intersection_subset"] = uniforms
        diag = dict(model=folder.name, question_id=row["id"], relation=row["relation"],
                    n_overlap=len(shared))
        for p, tag in zip(uniforms, ("other", "same")):
            diag[tag + "_max_logp"] = strongest_expected(final[p], k)
            diag[tag + "_at_least_target"] = 1 - uniform_pass(int((final[p] < final[0]).sum()), len(p), k)
            diag[tag + "_pool_n"] = len(p)
        for tol in setup["calipers"]:
            a, b = disjoint_matched(*disjoint, final, tol)
            diag[f"pairs_{tol}"] = len(a)
            diag[f"mad_{tol}"] = float(np.abs(final[a] - final[b]).mean()) if a else ""
            c, d = nearest_disjoint(*disjoint, final, tol)
            assert len(c) == len(a)
            diag[f"nearest_mad_{tol}"] = float(np.abs(final[c] - final[d]).mean()) if c else ""
            diag[f"nearest_bias_{tol}"] = float((final[c] - final[d]).mean()) if c else ""
            if len(a) >= k:
                rules[f"nearest_{tol}"] = c, d
                rules[f"original_{tol}"] = uniforms
                rules[f"disjoint_{tol}"] = disjoint
                rules[f"matched_{tol}"] = a, b
        diagnostics.append(diag)
        for (reader, seed), matrix in heads.items():
            wins = matrix[i]
            entry = dict(model=folder.name, question_id=row["id"], reader=reader, seed=seed)
            for tag, pool in zip(("relation", "same"), draws):
                entry[tag] = int(wins[pool].all())
            sample.append(entry)
            for rule, (a, b) in rules.items():
                x = uniform_pass(int(wins[a].sum()), len(a), k)
                y = uniform_pass(int(wins[b].sum()), len(b), k)
                stats[rule, reader, seed].append((x, y))
    summary = []
    draws_by_size = {}
    for (rule, reader, seed), values in stats.items():
        n = len(values)
        if n not in draws_by_size:
            rng = np.random.default_rng(cfg["draw_seed"])
            draws_by_size[n] = rng.multinomial(n, np.ones(n) / n, size=cfg["bootstrap"]) / n
        x, y = np.array(values).T * 100
        lo, hi = np.percentile(draws_by_size[n] @ (x - y), [2.5, 97.5])
        summary.append(dict(model=folder.name, reader=reader, seed=seed, rule=rule, n=n,
                            relation=round(x.mean(), 6), same=round(y.mean(), 6),
                            gap=round((x - y).mean(), 6), gap_lo=round(lo, 6), gap_hi=round(hi, 6)))
    return summary, diagnostics, sample


def relation_sensitivity(path):
    """Omit one observed relation at a time without refitting or redrawing."""
    groups = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        for r in csv.DictReader(f):
            gap = 100 * (float(r["raw_peak_relation"]) - float(r["raw_peak_same"]))
            groups[r["model"], r["arm"]][r["relation"]].append(gap)
    rows = []
    for (model, arm), by_relation in groups.items():
        for name, values in sorted(by_relation.items()):
            keep = [y for key, ys in by_relation.items() if key != name for y in ys]
            rows.append(dict(model=model, arm=arm, relation=name, n=len(values),
                             gap=round(float(np.mean(values)), 6), retained=len(keep),
                             gap_omitting_relation=round(float(np.mean(keep)), 6)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--protocol", type=Path, default=Path("configs/popqa_decoys_20261227.json"))
    p.add_argument("--followup", type=Path, default=Path("configs/popqa_decoys_followup_20261227.json"))
    p.add_argument("--output", type=Path)
    p.add_argument("--no-probe", action="store_true")
    args = p.parse_args()
    cfg, setup = (json.loads(f.read_text()) for f in (args.protocol, args.followup))
    assert setup["parent_sha256"] == sha(args.protocol)
    out = args.output or args.root
    out.mkdir(exist_ok=True, parents=True)
    with (args.root / "comparisons.csv").open() as f:
        primary = {(r["model"], r["rule"], r["score"]): r for r in csv.DictReader(f)
                   if r["arm"] == "reference" and r["k"] == "8"}
    summary, details, draws = [], [], []
    for model in cfg["models"]:
        rows, diag, example = audit(args.root / model, cfg, setup, sha(args.followup), args.no_probe)
        for r in rows:
            if r["reader"] in ("raw", "ridge") and r["rule"] in ("uniform", "top_final"):
                old = primary[model, r["rule"], r["reader"] + "_peak"]
                assert all(np.isclose(r[j], float(old[j]), atol=1e-5)
                           for j in ("n", "gap", "relation", "same", "gap_lo", "gap_hi"))
        summary.extend(rows)
        details.extend(diag)
        draws.extend(example)
    write_csv(out / "relation_sensitivity.csv", relation_sensitivity(args.root / "paired_records.csv"))
    write_csv(out / "followup.csv", summary)
    write_csv(out / "final_scores.csv", details)
    write_csv(out / "seeded_decisions.csv", draws)


if __name__ == "__main__":
    main()
