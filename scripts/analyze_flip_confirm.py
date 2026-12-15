"""Confirmatory analysis for flip_protocol_20261203.

Usage: python scripts/analyze_flip_confirm.py --protocol configs/flip_protocol_20261203.json \
           --runs outputs/flip/* --split validation
With --split discovery it reports the per-model TOST margins to freeze into the protocol.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from trace_qa.flip import band_layers, late_layers


def load(run, split):
    rows, meta = [], {"excluded": {}, "max_dla_error": 0.0}
    for s in split.split(","):
        rows += [json.loads(l) for l in open(Path(run) / f"trace_{s}.jsonl")]
        m = json.load(open(Path(run) / f"trace_{s}_meta.json"))
        for k, v in m["excluded"].items():
            meta["excluded"][k] = meta["excluded"].get(k, 0) + v
        meta["max_dla_error"] = max(meta["max_dla_error"], m["max_dla_error"])
    return rows, meta


def boot(values, fn, samples, seed):
    rng = np.random.default_rng(seed)
    n = len(values[0])
    out = np.empty(samples)
    for s in range(samples):
        idx = rng.integers(0, n, n)
        out[s] = fn(*(v[idx] for v in values))
    return out


def holm(pvalues):
    names = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for rank, name in enumerate(names):
        running = max(running, min(1.0, (len(names) - rank) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def analyze(run, split, protocol, margin):
    rows, meta = load(run, split)
    K = len(rows[0]["dla_mlp_cw"])
    late = late_layers(K, protocol["late_fraction"])
    mid = band_layers(K, *protocol["mid_band_depth"])
    hyp = protocol["hypotheses"]["bootstrap"]
    B, seed = hyp["samples"], protocol["seed"]
    flip = [r for r in rows if r["group"] == "flip"]
    control = [r for r in rows if r["group"] == "control"]
    arr = lambda rs, f: np.array([f(r) for r in rs], dtype=float)
    late_dla = lambda r: sum(r["dla_mlp_cw"][l] + r["dla_attn_cw"][l] for l in late)
    late_mlp = lambda r: sum(r["dla_mlp_cw"][l] for l in late)
    mid_mean = lambda key: (lambda r: float(np.mean([r[key][l] for l in mid])))
    result = {"run": str(run), "split": split, "n_layers": K, "late_layers": late, "mid_layers": mid,
              "n_flip": len(flip), "n_control": len(control), "excluded": meta["excluded"],
              "max_dla_error": meta["max_dla_error"]}
    # H1: share of the flip final margin produced by the late band.
    num, den = arr(flip, late_dla), arr(flip, lambda r: r["final_cw"])
    share = num.mean() / den.mean()
    dist = boot([num, den], lambda a, b: a.mean() / b.mean(), B, seed)
    result["H1"] = {"late_share": share, "ci95": np.percentile(dist, [2.5, 97.5]).tolist(),
                    "p": float((np.sum(dist <= 0.5) + 1) / (B + 1)),
                    "late_mlp_mean": arr(flip, late_mlp).mean(), "final_mean": den.mean()}
    # H2: control items separate correct from foil in the mid band.
    c_mid = arr(control, mid_mean("lens_cf"))
    result["H2"] = {"mean": c_mid.mean(), "ci95": np.percentile(boot([c_mid], np.mean, B, seed), [2.5, 97.5]).tolist(),
                    "p": float(stats.ttest_1samp(c_mid, 0, alternative="greater").pvalue)}
    # H3: flip items show no latent correct-over-foil advantage in the mid band (non-superiority).
    f_mid = arr(flip, mid_mean("lens_cf"))
    h3 = {"mean": f_mid.mean(), "ci90": np.percentile(boot([f_mid], np.mean, B, seed), [5, 95]).tolist(),
          "margin": margin}
    if margin is not None:
        h3["p"] = float(stats.ttest_1samp(f_mid, margin, alternative="less").pvalue)
    result["H3"] = h3
    # H3b: control items separate correct from foil more than flip items.
    diff = boot([c_mid], np.mean, B, seed) - boot([f_mid], np.mean, B, seed + 1)
    result["H3b"] = {"control_minus_flip": c_mid.mean() - f_mid.mean(), "ci95": np.percentile(diff, [2.5, 97.5]).tolist(),
                     "p": float(stats.ttest_ind(c_mid, f_mid, equal_var=False, alternative="greater").pvalue)}
    # Robustness: the same mid-band contrasts under the raw logit lens.
    raw_c, raw_f = arr(control, mid_mean("raw_cf")), arr(flip, mid_mean("raw_cf"))
    result["raw_lens"] = {"control_mid_cf": raw_c.mean(), "flip_mid_cf": raw_f.mean(),
                          "flip_final_cf": arr(flip, lambda r: r["final_cf"]).mean(),
                          "control_final_cf": arr(control, lambda r: r["final_cf"]).mean()}
    # H4: the late-MLP push toward the winner tracks the answer prior.
    rho = stats.spearmanr(arr(flip, lambda r: -r["prior_cw"]), arr(flip, lambda r: -late_mlp(r)))
    result["H4"] = {"rho": rho.statistic, "p": float(rho.pvalue / 2 if rho.statistic > 0 else 1 - rho.pvalue / 2)}
    # H6: the correct answer leads the eventual winner mid-band no more often than the foil does.
    h6_margin = protocol.get("h6_margin")
    for lens in ("lens", "raw"):
        c_ahead = arr(flip, mid_mean(f"{lens}_cw")) > 0
        f_ahead = arr(flip, mid_mean(f"{lens}_wf")) < 0
        excess = c_ahead.astype(float) - f_ahead.astype(float)
        dist = boot([excess], np.mean, B, seed)
        entry = {"p_correct_ahead": c_ahead.mean(), "p_foil_ahead": f_ahead.mean(), "excess": excess.mean(),
                 "ci90": np.percentile(dist, [5, 95]).tolist(), "margin": h6_margin,
                 "control_p_foil_ahead": float(np.mean(arr(control, mid_mean(f"{lens}_cf")) < 0))}
        if h6_margin is not None:
            entry["p"] = float(stats.ttest_1samp(excess, h6_margin, alternative="less").pvalue)
        if lens == "lens":
            result["H6"] = entry
        else:
            result["raw_lens"]["H6"] = entry
    # Descriptive: how much of the flip loss the lens already reads before the late band.
    pre = late[0] - 1
    result["readable_before_late"] = {
        "lens": arr(flip, lambda r: r["lens_cw"][pre]).mean() / den.mean(),
        "raw": arr(flip, lambda r: r["raw_cw"][pre]).mean() / den.mean(),
        "lens_mid_cw": arr(flip, mid_mean("lens_cw")).mean()}
    # H5: interventions, net questions gained.
    result["H5"] = {}
    for setting in flip[0]["top1_correct"]:
        gained = sum(r["top1_correct"][setting] for r in flip)
        lost = sum(not r["top1_correct"][setting] for r in control)
        result["H5"][setting] = {"flip_gained": gained, "control_lost": lost, "net": gained - lost}
    p = {h: result[h]["p"] for h in ("H1", "H2", "H3", "H3b", "H4", "H6") if "p" in result[h]}
    result["holm"] = holm(p)
    # Descriptive per-layer curves for figures.
    result["curves"] = {f"{g}_{k}": np.mean([r[k] for r in rs], 0).tolist()
                        for g, rs in (("flip", flip), ("control", control))
                        for k in ("lens_cf", "lens_cw", "raw_cf", "raw_cw")}
    result["curves"].update({f"{g}_dla_{c}_{k}": np.mean([r[f"dla_{c}_{k}"] for r in rs], 0).tolist()
                             for g, rs in (("flip", flip), ("control", control))
                             for c in ("attn", "mlp") for k in ("cw", "cf")})
    result["control_mid_lens_cf"] = c_mid.mean()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output")
    args = parser.parse_args()
    protocol = json.load(open(args.protocol))
    margins = protocol.get("tost_margin") or {}
    if args.split != "discovery" and not margins:
        raise SystemExit("Freeze tost_margin from discovery before analyzing validation.")
    results = []
    for run in args.runs:
        name = Path(run).name
        r = analyze(run, args.split, protocol, margins.get(name))
        r["model"] = name
        results.append(r)
        print(f"\n== {name} ({args.split}) flip {r['n_flip']} control {r['n_control']} dla_err {r['max_dla_error']:.1e}")
        print(f"H1 late share {r['H1']['late_share']:.2f} CI {np.round(r['H1']['ci95'], 2)} p {r['H1']['p']:.4f}"
              f" | late MLP {r['H1']['late_mlp_mean']:.2f} final {r['H1']['final_mean']:.2f}")
        print(f"H2 control mid lens c-f {r['H2']['mean']:.2f} CI {np.round(r['H2']['ci95'], 2)} p {r['H2']['p']:.2g}")
        print(f"H3 flip mid lens c-f {r['H3']['mean']:.2f} CI90 {np.round(r['H3']['ci90'], 2)} p {r['H3'].get('p')}"
              f" margin {r['H3']['margin']}")
        print(f"H3b control-flip {r['H3b']['control_minus_flip']:.2f} CI {np.round(r['H3b']['ci95'], 2)} p {r['H3b']['p']:.2g}"
              f" | raw lens mid c-f control {r['raw_lens']['control_mid_cf']:.2f} flip {r['raw_lens']['flip_mid_cf']:.2f}"
              f" | final c-f control {r['raw_lens']['control_final_cf']:.2f} flip {r['raw_lens']['flip_final_cf']:.2f}")
        print(f"H4 rho {r['H4']['rho']:.2f} p {r['H4']['p']:.2g}")
        h6 = r["H6"]
        print(f"H6 c-ahead {h6['p_correct_ahead']:.2f} f-ahead {h6['p_foil_ahead']:.2f} excess {h6['excess']:+.2f}"
              f" CI90 {np.round(h6['ci90'], 2)} p {h6.get('p')} | control f-ahead {h6['control_p_foil_ahead']:.2f}"
              f" | raw excess {r['raw_lens']['H6']['excess']:+.2f}")
        rb = r["readable_before_late"]
        print(f"readable before late: lens {rb['lens']:.2f} raw {rb['raw']:.2f} | mid lens c-w {rb['lens_mid_cw']:.2f}")
        print("H5 " + " ".join(f"{k}:{v['net']:+d}" for k, v in r["H5"].items()))
        print("holm " + json.dumps({k: round(v, 4) for k, v in r["holm"].items()}))
    if args.split == "discovery":
        rule = {r["model"]: round(0.5 * abs(r["control_mid_lens_cf"]), 3) for r in results}
        print("\nTOST margins (0.5 x |discovery control mid-band lens c-f|):", json.dumps(rule))
    if args.output:
        json.dump(results, open(args.output, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
