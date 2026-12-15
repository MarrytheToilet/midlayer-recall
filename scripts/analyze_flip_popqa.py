"""PopQA replication analysis (configs/flip_popqa_protocol_20261203.json).

H1-H6 reuse analyze_flip_confirm.analyze; P1/P2 enter the per-model Holm family, P3 and the tercile table are
descriptive. Usage: python scripts/analyze_flip_popqa.py --runs outputs/flip_popqa/* --split validation,confirmation
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_flip_confirm import analyze, holm  # noqa: E402
from trace_qa.flip import band_layers, select_item  # noqa: E402


def popularity(protocol):
    pop = {}
    for path in protocol["questions"].values():
        for line in open(path):
            q = json.loads(line)
            pop[q["question_id"]] = q["s_pop"]
    cut = np.quantile([np.log10(max(json.loads(l)["s_pop"], 1)) for l in open(protocol["questions"]["discovery"])],
                      [1 / 3, 2 / 3])
    return pop, cut


def popqa_tests(run, split, protocol, pop, cut):
    K = json.load(open(Path(run) / "manifest.json"))["n_layers"]
    mid = band_layers(K, *protocol["mid_band_depth"])
    rows = [json.loads(l) for s in split.split(",") for l in open(Path(run) / f"trace_{s}.jsonl")]
    lp = lambda r: np.log10(max(pop[r["question_id"]], 1))
    mid_cf = lambda r: float(np.mean([r["lens_cf"][l] for l in mid]))
    flip = [r for r in rows if r["group"] == "flip"]
    control = [r for r in rows if r["group"] == "control"]
    out = {}
    fp, cp = np.array([lp(r) for r in flip]), np.array([lp(r) for r in control])
    u = stats.mannwhitneyu(cp, fp, alternative="greater")
    out["P1"] = {"median_log10_spop_control": float(np.median(cp)), "median_log10_spop_flip": float(np.median(fp)),
                 "U": float(u.statistic), "p": float(u.pvalue)}
    both = flip + control
    rho = stats.spearmanr([lp(r) for r in both], [mid_cf(r) for r in both])
    out["P2"] = {"rho": float(rho.statistic), "n": len(both),
                 "p": float(rho.pvalue / 2 if rho.statistic > 0 else 1 - rho.pvalue / 2)}
    cy = np.array([mid_cf(r) for r in control])
    slope, intercept = np.polyfit(cp, cy, 1)
    fres = np.array([mid_cf(r) for r in flip]) - (intercept + slope * fp)
    cres = cy - (intercept + slope * cp)
    out["P3"] = {"slope": float(slope), "flip_mean_residual": float(fres.mean()),
                 "p_descriptive": float(stats.ttest_ind(fres, cres, equal_var=False, alternative="less").pvalue)}
    # Descriptive: flip rate and pool coverage by popularity tercile over all questions in the split.
    pools = [json.loads(l) for s in split.split(",") for l in open(Path(run) / f"pools_{s}.jsonl")]
    terc = {}
    for r in pools:
        t = int(np.searchsorted(cut, np.log10(max(pop[r["question_id"]], 1)), side="right"))
        item, _ = select_item(r)
        d = terc.setdefault(t, {"n": 0, "greedy_em": 0, "covered": 0, "flip": 0, "control": 0})
        d["n"] += 1
        d["greedy_em"] += int(bool(r["candidates"][0]["em"]))
        d["covered"] += int(any(c["em"] for c in r["candidates"]))
        if item is not None:
            d[item["group"]] += 1
    for d in terc.values():
        d["flip_rate"] = d["flip"] / max(d["flip"] + d["control"], 1)
    out["terciles"] = {["low", "mid", "high"][t]: terc[t] for t in sorted(terc)}
    out["tercile_cuts_log10"] = cut.tolist()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="configs/flip_popqa_protocol_20261203.json")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", default="validation,confirmation")
    parser.add_argument("--output")
    args = parser.parse_args()
    protocol = json.load(open(args.protocol))
    margins = protocol.get("tost_margin") or {}
    if args.split != "discovery" and not margins:
        raise SystemExit("Freeze PopQA tost_margin from discovery before analyzing confirmatory splits.")
    pop, cut = popularity(protocol)
    results = []
    for run in args.runs:
        name = Path(run).name
        r = analyze(run, args.split, protocol, margins.get(name))
        r.update(popqa_tests(run, args.split, protocol, pop, cut))
        r["model"] = name
        p = {h: r[h]["p"] for h in ("H1", "H2", "H3", "H3b", "H4", "H6", "P1", "P2") if "p" in r[h]}
        r["holm"] = holm(p)
        results.append(r)
        print(f"\n== {name} PopQA ({args.split}) flip {r['n_flip']} control {r['n_control']}")
        print(f"H2 control mid c-f {r['H2']['mean']:.2f} p {r['H2']['p']:.2g} | H3 flip mid c-f {r['H3']['mean']:.2f}"
              f" CI90 {np.round(r['H3']['ci90'], 2)} p {r['H3'].get('p')} | H3b {r['H3b']['control_minus_flip']:.2f}"
              f" | H6 excess {r['H6']['excess']:+.2f} CI90 {np.round(r['H6']['ci90'], 2)}")
        print(f"P1 median log10 s_pop control {r['P1']['median_log10_spop_control']:.2f} flip "
              f"{r['P1']['median_log10_spop_flip']:.2f} p {r['P1']['p']:.2g} | P2 rho {r['P2']['rho']:.2f} "
              f"p {r['P2']['p']:.2g} | P3 flip residual {r['P3']['flip_mean_residual']:+.2f} "
              f"(p {r['P3']['p_descriptive']:.2g})")
        print("terciles " + json.dumps({k: {"n": v["n"], "greedy": v["greedy_em"], "covered": v["covered"],
                                             "flip_rate": round(v["flip_rate"], 2)} for k, v in r["terciles"].items()}))
        print("holm " + json.dumps({k: round(v, 4) for k, v in r["holm"].items()}))
    if args.split == "discovery":
        rule = {r["model"]: round(0.5 * abs(r["control_mid_lens_cf"]), 3) for r in results}
        print("\nPopQA TOST margins (0.5 x |discovery control mid-band lens c-f|):", json.dumps(rule))
    if args.output:
        json.dump(results, open(args.output, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
