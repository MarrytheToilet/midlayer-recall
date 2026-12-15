"""Threshold and readout sensitivity of the regime assignment.

Reviewer-facing robustness for the frozen protocol:

R1  Does the weak-retrieval / suppression split depend on the two frozen numbers
    (the multiplier k in delta = k * |control mid-band lens c-f|, and the H6
    excess margin in points)?  For each model we solve for the critical value at
    which its own label would flip, then ask for the interval of k that leaves
    every gated model in its reported regime.
R2  Does the split survive a readout that is not fitted at all -- the raw logit
    lens?  Same bands, same rule, delta rescaled to that readout's own control
    effect.
R3  Is a per-item latent lead usable?  For each frozen intervention, does a
    flip item's mid-band lens lead predict whether that item's first token is
    recovered?  A usable readout should correlate; a useless one should not.

Usage:
  PYTHONPATH=src python scripts/analyze_flip_sensitivity.py \
      --parent configs/flip_protocol_20261203.json \
      --runs outputs/flip/Qwen2.5-0.5B-Instruct outputs/flip/Llama-3.2-3B-Instruct \
             outputs/flip/Llama-3.1-8B-Instruct outputs/flip/Qwen3-4B outputs/flip/Qwen3-8B \
      --popqa configs/flip_popqa_protocol_20261203.json \
      --popqa-runs outputs/flip_popqa/Qwen2.5-0.5B-Instruct ... \
      [--report reports/flip_sensitivity.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_flip_confirm import analyze, holm, load  # noqa: E402
from trace_qa.flip import band_layers  # noqa: E402

FAMILY = ("H1", "H2", "H3", "H3b", "H4", "H6")
ALPHA = 0.05
FROZEN_K = 0.5


def p_with(base, name, p):
    """Holm-adjusted p for one hypothesis with its p replaced, family held fixed."""
    fam = {h: base[h]["p"] for h in FAMILY if "p" in base.get(h, {})}
    fam[name] = p
    return holm(fam)[name]


def mid_means(rows, mid, key):
    return np.array([np.mean([r[key][l] for l in mid]) for r in rows], dtype=float)


def split_groups(rows, mid, lens):
    flip = [r for r in rows if r["group"] == "flip"]
    control = [r for r in rows if r["group"] == "control"]
    return {g: {"cf": mid_means(rs, mid, f"{lens}_cf"),
                "cw": mid_means(rs, mid, f"{lens}_cw"),
                "wf": mid_means(rs, mid, f"{lens}_wf")}
            for g, rs in (("flip", flip), ("control", control))}


def excess(g):
    """Per item: correct ahead mid-band minus foil ahead mid-band."""
    return (g["cw"] > 0).astype(float) - (g["wf"] < 0).astype(float)


def p_h3(flip_cf, delta):
    return float(stats.ttest_1samp(flip_cf, delta, alternative="less").pvalue)


def p_h6(exc, margin):
    return float(stats.ttest_1samp(exc, margin, alternative="less").pvalue)


def crit(base, name, pf, lo, hi, steps=2401):
    """Smallest comparand in the bracket still significant after Holm.

    Both H3 (mean lead below delta) and H6 (excess below margin) are one-sided
    tests that reject *more* easily as the comparand grows, so the significant
    set is a half-line [v*, inf) and v* is the value at which that model's label
    would flip.  Flag in {"in", "below", "above"} says whether v* was bracketed;
    "below" and "above" mean the boundary lies outside the search range.
    """
    grid = np.linspace(lo, hi, steps)
    flags = np.array([p_with(base, name, pf(v)) < ALPHA for v in grid])
    if flags.all():
        return float(grid[0]), "below"
    if not flags.any():
        return float(grid[-1]), "above"
    return float(grid[np.min(np.where(flags))]), "in"


def regime(base, g, delta, h6_margin):
    if p_with(base, "H2", base["H2"]["p"]) >= ALPHA:
        return "gated"
    if p_with(base, "H3", p_h3(g["flip"]["cf"], delta)) < ALPHA:
        return "weak"
    return "suppressed"


def scan(base, g, control_scale, h6_margin, ks):
    out = []
    for k in ks:
        delta = k * abs(control_scale)
        out.append({"k": k, "delta": delta,
                    "H3_p": p_with(base, "H3", p_h3(g["flip"]["cf"], delta)),
                    "H6_p": p_with(base, "H6", p_h6(excess(g["flip"]), h6_margin)),
                    "regime": regime(base, g, delta, h6_margin)})
    return out


def one_run(run, protocol, ks, label, band=None, lens_list=("lens", "raw"), seed=0):
    name = Path(run).name
    split = ",".join(protocol["confirmatory_splits"])
    base = analyze(run, split, protocol, (protocol.get("tost_margin") or {}).get(name))
    rows, meta = load(run, split)
    mid = band_layers(len(rows[0]["dla_mlp_cw"]), *(band or protocol["mid_band_depth"]))
    h6_margin = protocol.get("h6_margin")
    entry = {"model": name, "dataset": label, "n_flip": base["n_flip"],
             "n_control": base["n_control"], "max_dla_error": meta["max_dla_error"],
             "band": list(mid), "gate": p_with(base, "H2", base["H2"]["p"]) < ALPHA,
             "readouts": {}}
    rng = np.random.default_rng(seed)
    for lens in lens_list:
        g = split_groups(rows, mid, lens)
        scale = float(g["control"]["cf"].mean())
        exc = excess(g["flip"])
        ratio = float(g["flip"]["cf"].mean()) / scale if scale else float("nan")
        # Bootstrap the ratio directly: a delta-free description of how much of the
        # control latent lead a flip item retains.
        n = len(g["flip"]["cf"])
        idx = rng.integers(0, n, (2000, n))
        draws = g["flip"]["cf"][idx].mean(1) / scale if scale else np.full(2000, np.nan)
        d = {"control_mid_cf": scale,
             "flip_mid_cf": float(g["flip"]["cf"].mean()),
             "delta_frozen": FROZEN_K * abs(scale),
             "protocol_delta": (protocol.get("tost_margin") or {}).get(name),
             "h6_excess": float(exc.mean()),
             "h2_p": p_with(base, "H2", base["H2"]["p"]),
             "ratio": ratio,
             "ratio_ci90": np.nanpercentile(draws, [5, 95]).tolist()}
        # Protocol deltas are frozen numbers keyed to the discovery split, so they
        # need not equal 0.5 * the confirmation control effect. Both are reported.
        v3, s3 = crit(base, "H3", lambda v: p_h3(g["flip"]["cf"], v), -2.0, 20.0)
        v6, s6 = crit(base, "H6", lambda v: p_h6(exc, v), -0.30, 0.70)
        d.update({"delta_star": v3, "delta_star_flag": s3,
                  "k_star": v3 / abs(scale) if scale else float("nan"),
                  "h6_margin_star": v6, "h6_pts_star": 100 * v6,
                  "h6_margin_star_flag": s6,
                  "regime_frozen": regime(base, g, d["delta_frozen"], h6_margin),
                  "regime_protocol": regime(base, g, d["protocol_delta"], h6_margin),
                  "scan": scan(base, g, scale, h6_margin, ks)})
        entry["readouts"][lens] = d
    return entry


def k_window(entries, lens="lens"):
    """Interval of k over which every gated model keeps its reported label.

    Larger delta makes H3 easier to reject, i.e. favours the weak label, so a
    weak verdict needs k above its own k* and a suppressed verdict needs k below.
    """
    lo, hi, binding = 0.0, float("inf"), {}
    for e in entries:
        d = e["readouts"][lens]
        if d["regime_protocol"] == "gated":
            continue
        if d["regime_protocol"] == "weak":
            if d["k_star"] > lo:
                lo, binding["lower"] = d["k_star"], e["model"]
        elif d["k_star"] < hi:
            hi, binding["upper"] = d["k_star"], e["model"]
    return {"low": lo, "high": hi, "ok": lo <= hi, "binding": binding,
            "crosses_frozen": lo <= FROZEN_K <= hi}


def scale_window(entries, lens="lens"):
    """Range of common multipliers s on the frozen deltas that keeps every label.

    Each model's frozen delta is a number from its own discovery split, so the
    honest question about the reported split is not "is delta = 0.5 right" but
    "how far would all deltas have to move together before a label changes".
    Replacing delta by s * delta for every model, a weak verdict survives only
    for s >= k*/k_frozen and a suppressed verdict only for s <= k*/k_frozen,
    because a larger delta makes H3 easier to reject.
    """
    lo, hi, binding = 0.0, float("inf"), {}
    for e in entries:
        d = e["readouts"][lens]
        if d["regime_protocol"] == "gated" or not d["control_mid_cf"]:
            continue
        k_frozen = d["protocol_delta"] / abs(d["control_mid_cf"])
        s = d["k_star"] / k_frozen
        if d["regime_protocol"] == "weak":
            if s > lo:
                lo, binding["lower"] = s, e["model"]
        elif s < hi:
            hi, binding["upper"] = s, e["model"]
    return {"low": lo, "high": hi, "ok": lo <= hi <= float("inf") and lo <= 1.0,
            "contains_one": lo <= 1.0 <= hi, "binding": binding}


POOLED = "validation,confirmation"


def stability(run, protocol, label, band=None, splits=("discovery", "validation",
                                                       "confirmation", POOLED)):
    """Does a model keep its regime when the split changes?

    The frozen protocol delta is held fixed across splits, so a change of verdict
    here cannot come from refitting the margin; it can only come from the
    phenomenon itself moving.
    """
    name = Path(run).name
    frozen = (protocol.get("tost_margin") or {}).get(name)
    h6_margin = protocol.get("h6_margin")
    out = {"model": name, "dataset": label, "frozen_delta": frozen, "splits": {}}
    for split in splits:
        try:
            rows, _ = load(run, split)
        except FileNotFoundError:
            continue
        if not any(r["group"] == "flip" for r in rows):
            continue
        mid = band_layers(len(rows[0]["dla_mlp_cw"]), *(band or protocol["mid_band_depth"]))
        base = analyze(run, split, protocol, frozen)
        g = split_groups(rows, mid, "lens")
        scale = float(g["control"]["cf"].mean())
        exc = excess(g["flip"])
        out["splits"]["pooled" if split == POOLED else split] = {
            "n_flip": int(len(g["flip"]["cf"])), "n_control": int(len(g["control"]["cf"])),
            "control_mid_cf": scale, "flip_mid_cf": float(g["flip"]["cf"].mean()),
            "h2_p": p_with(base, "H2", base["H2"]["p"]),
            "h3_p_frozen": p_with(base, "H3", p_h3(g["flip"]["cf"], frozen)),
            "h6_p": p_with(base, "H6", p_h6(exc, h6_margin)),
            "h6_excess": float(exc.mean()),
            "regime_frozen": regime(base, g, frozen, h6_margin),
            "regime_own": regime(base, g, FROZEN_K * abs(scale), h6_margin),
        }
    return out


def report_stability(entries, label):
    print(f"\n{'=' * 112}\nSplit stability, {label}  (protocol delta held fixed)\n{'=' * 112}")
    print(f"{'model':26s} {'split':14s} {'n':>4s} {'ctrl':>7s} {'flip':>7s} "
          f"{'H2 p':>8s} {'H3 p':>8s} {'H6%':>6s} {'regime(frozen d)':>17s} {'regime(own d)':>14s}")
    agree = total = 0
    for e in entries:
        seen = []
        for split, d in e["splits"].items():
            print(f"{e['model']:26s} {split:14s} {d['n_flip']:4d} {d['control_mid_cf']:+7.2f} "
                  f"{d['flip_mid_cf']:+7.2f} {d['h2_p']:8.2g} {d['h3_p_frozen']:8.2g} "
                  f"{100 * d['h6_excess']:+6.1f} {d['regime_frozen']:>17s} {d['regime_own']:>14s}")
            seen.append(d["regime_frozen"])
        if len(seen) > 1:
            total += 1
            agree += int(len(set(seen)) == 1)
        print()
    if total:
        print(f"regime identical across all splits in {agree}/{total} model-dataset pairs")
    return {"agree": agree, "pairs": total}


def report(entries, label):
    print(f"\n{'=' * 112}\n{label}\n{'=' * 112}")
    print(f"{'model':23s} {'gate':4s} {'read':4s} {'band':>7s} {'ctrl':>6s} {'flip':>6s} "
          f"{'ratio':>6s} {'90% CI':>13s} {'d*':>7s} {'k*':>7s} {'H6pt':>6s} {'H6*pt':>6s} {'regime':>10s}")
    for e in entries:
        for lens, d in e["readouts"].items():
            star = "" if d["delta_star_flag"] == "in" else d["delta_star_flag"][0]
            ci = f"[{d['ratio_ci90'][0]:+.2f},{d['ratio_ci90'][1]:+.2f}]"
            print(f"{e['model']:23s} {'PASS' if e['gate'] else 'fail':4s} {lens:4s} "
                  f"{e['band'][0]:3d}-{e['band'][-1]:3d} "
                  f"{d['control_mid_cf']:+6.2f} {d['flip_mid_cf']:+6.2f} "
                  f"{d['ratio']:+6.2f} {ci:>13s} {d['delta_star']:+6.2f}{star:1s} {d['k_star']:+7.3f} "
                  f"{100 * d['h6_excess']:+6.1f} {d['h6_pts_star']:+6.1f} {d['regime_protocol']:>10s}")
    return entries


def recovery(runs, protocol, label):
    print(f"\n{'=' * 100}\nR3  per-item latent lead vs. first-token recovery -- {label}\n{'=' * 100}")
    out = []
    for run in runs:
        name = Path(run).name
        split = ",".join(protocol["confirmatory_splits"])
        base = analyze(run, split, protocol, (protocol.get("tost_margin") or {}).get(name))
        if p_with(base, "H2", base["H2"]["p"]) >= ALPHA:
            print(f"{name:23s} gate fail -- no regime, skipped")
            continue
        rows, _ = load(run, split)
        mid = band_layers(len(rows[0]["dla_mlp_cw"]), *protocol["mid_band_depth"])
        g = split_groups(rows, mid, "lens")
        flip = [r for r in rows if r["group"] == "flip"]
        control = [r for r in rows if r["group"] == "control"]
        lead = g["flip"]["cf"]
        terc = np.digitize(lead, np.quantile(lead, [1 / 3, 2 / 3]))
        reg = regime(base, g, (protocol.get("tost_margin") or {}).get(name),
                     protocol.get("h6_margin"))
        entry = {"model": name, "regime": reg, "h6_excess": float(excess(g["flip"]).mean()),
                 "settings": {}}
        for s in flip[0]["top1_correct"]:
            if s == "none":
                continue  # unedited baseline: constant, correlation undefined
            hit = np.array([bool(r["top1_correct"][s]) for r in flip])
            rho = stats.spearmanr(lead, hit.astype(float))
            entry["settings"][s] = {
                "flip_gained": int(hit.sum()),
                "control_lost": int(sum(not r["top1_correct"][s] for r in control)),
                "rho": float(rho.statistic), "p": float(rho.pvalue),
                "recovery_terciles": [float(hit[terc == t].mean()) if (terc == t).any() else float("nan")
                                      for t in range(3)]}
        for v in entry["settings"].values():
            v["net"] = v["flip_gained"] - v["control_lost"]
        entry["best"] = max(entry["settings"], key=lambda s: entry["settings"][s]["rho"])
        print(f"{name:23s} {reg:11s} lead one-third recovery; best rho edit = {entry['best']}")
        for s, v in entry["settings"].items():
            print(f"    {s:24s} net {v['net']:+4d}  rho {v['rho']:+.3f} p {v['p']:.2g}  "
                  + "/".join(f"{100 * x:>3.0f}" for x in v["recovery_terciles"]))
        out.append(entry)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--popqa")
    ap.add_argument("--popqa-runs", nargs="+", default=[])
    ap.add_argument("--bands", default="",
                    help="extra mid-band depths to sweep, e.g. 0.30:0.60,0.50:0.80")
    ap.add_argument("--scan", default="0.20:1.10:0.05")
    ap.add_argument("--report")
    args = ap.parse_args()
    lo, hi, step = (float(x) for x in args.scan.split(":"))
    ks = [round(float(k), 4) for k in np.arange(lo, hi + 1e-9, step)]
    bands = [tuple(float(x) for x in b.split(":")) for b in args.bands.split(",") if b]

    parent = json.load(open(args.parent))
    out = {"k_grid": ks, "frozen_k": FROZEN_K, "alpha": ALPHA, "family": list(FAMILY),
           "parent_band": parent["mid_band_depth"]}
    out["parent"] = report([one_run(r, parent, ks, "parent") for r in args.runs],
                           "R1/R2  Parent (TriviaQA): lens vs. raw lens, rule vs. protocol margin")
    out["parent_k_window"] = k_window(out["parent"])
    out["parent_scale_window"] = scale_window(out["parent"])
    out["parent_stability"] = [stability(r, parent, "parent") for r in args.runs]
    out["parent_stability_agreement"] = report_stability(out["parent_stability"], "Parent (TriviaQA)")
    if args.popqa:
        popqa = json.load(open(args.popqa))
        out["popqa_band"] = popqa["mid_band_depth"]
        out["popqa"] = report([one_run(r, popqa, ks, "popqa") for r in args.popqa_runs],
                              "R1/R2  PopQA: lens vs. raw lens, rule vs. protocol margin")
        out["popqa_k_window"] = k_window(out["popqa"])
        out["popqa_scale_window"] = scale_window(out["popqa"])
        out["recovery"] = recovery(args.popqa_runs, popqa, "PopQA")
        out["popqa_stability"] = [stability(r, popqa, "popqa") for r in args.popqa_runs]
        out["popqa_stability_agreement"] = report_stability(out["popqa_stability"],
                                                           "PopQA")
        if bands:
            out["band_sweep"] = {}
            for band in bands:
                key = f"{band[0]:.2f}-{band[1]:.2f}"
                entries = report([one_run(r, popqa, ks, "popqa", band=band, lens_list=("lens",))
                                  for r in args.popqa_runs],
                                 f"R2b  PopQA under mid band {key} of depth")
                out["band_sweep"][key] = {"entries": entries, "k_window": k_window(entries),
                                          "scale_window": scale_window(entries)}
                print()
            print("band sweep, PopQA, fitted lens (s = common multiplier on frozen delta):")
            for key, v in out["band_sweep"].items():
                w = v["scale_window"]
                print(f"  {key}: s in [{w['low']:.2f}, {w['high']:.2f}] "
                      f"({'OK' if w['ok'] else 'BREAKS'}), contains 1.0: {w['contains_one']}, "
                      f"binding {w['binding']}")

    print("\n" + "=" * 112)
    for tag in ("parent", "popqa"):
        w = out.get(f"{tag}_scale_window")
        if w:
            print(f"{tag:7s} delta scaling s in [{w['low']:.2f}, {w['high']:.2f}] keeps every "
                  f"gated label ({'OK' if w['ok'] else 'BREAKS'}), contains 1.0: "
                  f"{w['contains_one']}, binding {w['binding']}")
    if args.report:
        Path(args.report).write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
