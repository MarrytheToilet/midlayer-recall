"""Emit the sensitivity and stability numbers as LaTeX macros and tables.

Reads reports/flip_sensitivity.json and reports/flip_recovery.json (both produced
by the analysis scripts) and writes generated/flip_stability_macros.tex plus the
two appendix tables. The sensitivity analysis varies the layer band and threshold.

Usage:
  PYTHONPATH=src python scripts/report_stability.py \
      --sensitivity reports/flip_sensitivity.json \
      --recovery reports/flip_recovery.json \
      --paper paper/acl
"""

import argparse
import json
from pathlib import Path

import numpy as np

from flip_tables import edit_label

FROZEN_K = 0.5
STRENGTH = "layer_contrast_0.5"


def rng(vals, fmt="{:.2f}"):
    """A min--max range with the sign kept, as printed in the text."""
    lo, hi = min(vals), max(vals)
    return f"${fmt.format(lo)}$--${fmt.format(hi)}$"


def signed(v, fmt="{:+.2f}"):
    return f"${fmt.format(v)}$"


def sci(p):
    """A p-value as a LaTeX number, scientific notation below 0.001."""
    if p >= 0.001:
        return f"${p:.3f}$"
    exp = int(np.floor(np.log10(p)))
    mant = p / 10 ** exp
    if mant >= 9.95:
        mant, exp = mant / 10, exp + 1
    return f"${mant:.0f}\\times10^{{{exp}}}$"


def sci_rng(vals):
    lo, hi = min(vals), max(vals)
    return f"{sci(lo)}--{sci(hi)}"


def gate_pass(entry):
    return entry["gate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", required=True)
    ap.add_argument("--recovery", required=True)
    ap.add_argument("--paper", required=True)
    args = ap.parse_args()

    sens = json.load(open(args.sensitivity))
    rec = json.load(open(args.recovery))
    macros = {}
    tables = {}

    # ---- band sweep -------------------------------------------------------
    popqa_entries = {e["model"]: e for e in sens["popqa"]}
    bands = {tuple(sens["popqa_band"]): "base"}
    for key, v in sens.get("band_sweep", {}).items():
        lo, hi = (float(x) for x in key.split("-"))
        bands[(lo, hi)] = key
    order = sorted(bands)
    gated = [m for m, e in popqa_entries.items() if gate_pass(e)]
    labels = {}
    for band in order:
        if bands[band] == "base":
            labels[band] = {m: popqa_entries[m]["readouts"]["lens"]["regime_protocol"]
                            for m in gated}
        else:
            labels[band] = {e["model"]: e["readouts"]["lens"]["regime_protocol"]
                            for e in sens["band_sweep"][bands[band]]["entries"]
                            if e["gate"]}
    base = labels[tuple(sens["popqa_band"])]
    alternatives = [b for b in order if bands[b] != "base"]
    flips = sum(labels[b][m] != base[m] for b in alternatives for m in gated)
    held = 0
    for b in order:
        if bands[b] == "base":
            continue
        held += int(bool(sens["band_sweep"][bands[b]]["scale_window"]["contains_one"]))
    macros["BandSweepN"] = str(len(order))
    macros["BandSweepModels"] = str(len(gated))
    macros["BandSweepFlips"] = str(flips)
    macros["BandSweepComparisons"] = str((len(order) - 1) * len(gated))
    macros["BandSweepHeld"] = str(held)
    macros["BandSweepExtra"] = str(len(order) - 1)
    macros["BandLowLo"] = f"{alternatives[0][0]:.2f}"
    macros["BandHighHi"] = f"{alternatives[-1][1]:.2f}"
    scales = [sens["band_sweep"][bands[b]]["scale_window"] for b in alternatives]
    macros["BandScaleLow"] = f"{min(w['low'] for w in scales):.2f}"
    macros["BandScaleHigh"] = f"{max(w['high'] for w in scales):.2f}"

    # how far every frozen delta could move together before a label changes
    for tag in ("popqa", "parent"):
        w = sens[f"{tag}_scale_window"]
        pre = "Scale" if tag == "popqa" else "ScaleParent"
        macros[f"{pre}Low"] = f"{w['low']:.2f}"
        macros[f"{pre}High"] = ("$\\infty$" if w["high"] == float("inf")
                                else f"{w['high']:.2f}")
        macros[f"{pre}Binding"] = (w["binding"].get("lower") or "none").replace("_", "\\_")

    # how far the reported suppression verdict is from moving at k = 0.5
    supp = [popqa_entries[m]["readouts"]["lens"] for m in gated
            if popqa_entries[m]["readouts"]["lens"]["regime_protocol"] == "suppressed"]
    weak = [popqa_entries[m]["readouts"]["lens"] for m in gated
            if popqa_entries[m]["readouts"]["lens"]["regime_protocol"] == "weak"]
    macros["SuppKStarMin"] = f"{min(d['k_star'] for d in supp):.3f}"
    macros["WeakKStarMax"] = f"{max(d['k_star'] for d in weak):.3f}"
    macros["HStarMinSupp"] = f"{min(d['h6_pts_star'] for d in supp):.0f}"
    macros["HStarMinWeak"] = f"{min(d['h6_pts_star'] for d in weak):.0f}"

    # ---- split stability --------------------------------------------------
    stab = sens["popqa_stability"]
    by_model = {e["model"]: e for e in stab}
    supp_models = [m for m in gated
                   if popqa_entries[m]["readouts"]["lens"]["regime_protocol"] == "suppressed"]
    weak_models = [m for m in gated
                   if popqa_entries[m]["readouts"]["lens"]["regime_protocol"] == "weak"]
    split_names = [s for s in ("discovery", "validation", "confirmation")
                   if s in by_model[supp_models[0]]["splits"]]
    macros["StabSplits"] = str(len(split_names))
    supp_ctrl = [v["control_mid_cf"] for m in supp_models for s, v in by_model[m]["splits"].items()]
    supp_h6 = [100 * v["h6_excess"] for m in supp_models for s, v in by_model[m]["splits"].items()]
    weak_ctrl = [v["control_mid_cf"] for m in weak_models for s, v in by_model[m]["splits"].items()]
    weak_h6 = [100 * v["h6_excess"] for m in weak_models for s, v in by_model[m]["splits"].items()]
    macros["StabSuppCtrl"] = rng(supp_ctrl, "{:+.2f}")
    macros["StabSuppHSix"] = rng(supp_h6, "{:+.0f}")
    macros["StabWeakCtrl"] = rng(weak_ctrl, "{:+.2f}")
    macros["StabWeakHSix"] = rng(weak_h6, "{:+.0f}")
    macros["StabSuppCtrlPositive"] = "yes" if all(v > 0 for v in supp_ctrl) else "no"
    macros["StabSuppRuns"] = str(2 * 3)
    # the two tests a suppressed verdict needs, evaluated in every single run
    macros["StabSuppGateP"] = sci_rng([v["h2_p"] for m in supp_models
                                      for v in by_model[m]["splits"].values()])
    macros["StabSuppHThreeP"] = rng([v["h3_p_frozen"] for m in supp_models
                                     for v in by_model[m]["splits"].values()], "{:.2f}")
    # the frozen rule is only ever applied to the pooled confirmatory sample; the
    # per-split halves are reported as statistics because they are half-size
    splits = ("discovery", "validation", "confirmation")
    same = sum(all(by_model[m]["splits"][split]["regime_frozen"]
                   == by_model[m]["splits"]["pooled"]["regime_frozen"] for split in splits)
               for m in gated)
    macros["StabAgree"] = str(same)
    macros["StabPairs"] = str(len(gated))

    # TriviaQA margins per split for the two models that pass the gate
    by_p = {e["model"]: e for e in sens["parent_stability"]}
    qwen = [m for m in by_p if "Qwen3" in m]
    macros["StabTrivFlip"] = rng([by_p[m]["splits"][x]["flip_mid_cf"] for m in qwen
                                  for x in splits], "{:+.2f}")
    macros["StabTrivCtrl"] = rng([by_p[m]["splits"][x]["control_mid_cf"] for m in qwen
                                  for x in splits], "{:+.2f}")
    pctrl = [v["control_mid_cf"] for e in sens["parent_stability"]
             for v in e["splits"].values()]
    macros["StabParentCtrl"] = rng(pctrl, "{:+.2f}")
    macros["StabParentCtrlConf"] = rng(
        [e["splits"]["confirmation"]["control_mid_cf"] for e in sens["parent_stability"]
         if "confirmation" in e["splits"]], "{:+.2f}")
    macros["StabParentWeak"] = str(sum(
        1 for e in sens["parent_stability"]
        for v in e["splits"].values() if v["regime_frozen"] == "weak"))

    rows = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll|rrr|rrr|rrr@{}}",
        r"\firstline",
        r"\headcell{Dataset} & \headcell{Model} & \multicolumn{3}{c}{Discovery} & \multicolumn{3}{c}{Validation}"
        r" & \multicolumn{3}{c}{Confirmation} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        "& & " + " & ".join(["Ctrl & Flip & Excess"] * 3) + r" \\",
        r"\midrule",
    ]
    for label, dataset in (("parent", "TriviaQA"), ("popqa", "PopQA")):
        entries = sens[f"{label}_stability"]
        for i, entry in enumerate(entries):
            group = rf"\multirow{{{len(entries)}}}{{*}}{{{dataset}}}" if not i else ""
            row = [group, entry["model"].removesuffix("-Instruct")]
            for split in ("discovery", "validation", "confirmation"):
                v = entry["splits"].get(split)
                if v is None:
                    row.extend(["--"] * 3)
                else:
                    row.extend([f"${v['control_mid_cf']:.2f}$", f"${v['flip_mid_cf']:.2f}$",
                                f"${100 * v['h6_excess']:+.1f}$"])
            rows.append(" & ".join(row) + r" \\")
        if label == "parent":
            rows.append(r"\groupline")
    rows += [r"\lastline", r"\end{tabular*}"]
    tables["stability"] = "\n".join(rows) + "\n"

    # ---- recovery ---------------------------------------------------------
    cells = [c for c in rec["cells"] if c["gate"] and STRENGTH in c["edits"]]
    pool = rec["pooled"][STRENGTH]
    macros["RecoveryCells"] = str(len(cells))
    macros["RecoveryLowTercile"] = f"{100 * pool['by_lead_mean'][0]:.0f}"
    macros["RecoveryTopTercile"] = f"{100 * pool['by_lead_mean'][2]:.0f}"
    macros["RecoveryNeg"] = f"{pool['n_negative']}"
    macros["RecoveryFisherP"] = sci(pool["fisher_p"])
    macros["RecoveryPartialRho"] = signed(pool["partial_mean"])
    macros["RecoveryPartialP"] = sci(pool["partial_fisher_p"])
    macros["GapLowTercile"] = f"{100 * pool['by_gap_mean'][0]:.0f}"
    macros["GapTopTercile"] = f"{100 * pool['by_gap_mean'][2]:.0f}"
    macros["RecoveryNet"] = f"${pool['net_sum']}$"
    # does lead still lose once the item is already close?
    gap_beats_lead = pool["by_gap_mean"][2] > pool["by_lead_mean"][0]
    macros["GapBeatsLead"] = "yes" if gap_beats_lead else "no"

    rows = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr|rrr|rrr|rr@{}}",
        r"\firstline",
        r"\headcell{Edit} & \headcell{$\alpha$} & \headcell{Net} & \multicolumn{3}{c}{Mid-layer lead} & \multicolumn{3}{c}{Final margin}"
        r" & \multicolumn{2}{c}{Lead vs.\ gain} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
        r"& & & Low & Mid & High & Far & Mid & Near & $\rho$ & Partial $\rho$ \\",
        r"\midrule",
    ]
    for key in sorted(rec["pooled"], key=lambda k: (k != "mean_center_late_mlp", not k.startswith("prior"), k)):
        v = rec["pooled"][key]
        name, alpha = edit_label(key, rows)
        row = [name, alpha, f"${v['net_sum']:+d}$"]
        for group in ("by_lead_mean", "by_gap_mean"):
            row.extend(f"{100 * x:.1f}" for x in v[group])
        row.extend([f"${v['rho_mean']:+.2f}$", f"${v['partial_mean']:+.2f}$"])
        rows.append(" & ".join(row) + r" \\")
    rows += [r"\lastline", r"\end{tabular*}"]
    tables["recovery"] = "\n".join(rows) + "\n"

    # ---- raw lens ---------------------------------------------------------
    raw_flips = [m for m in gated
                 if popqa_entries[m]["readouts"]["raw"]["regime_protocol"]
                 != popqa_entries[m]["readouts"]["lens"]["regime_protocol"]]
    macros["RawLensFlips"] = str(len(raw_flips))
    macros["RawLensGated"] = str(len(gated))
    macros["RawLensFlipModels"] = ", ".join(m.replace("_", "\\_") for m in raw_flips)
    qwen = [m for m in gated if m.startswith("Qwen3")]
    macros["RawQwenCtrl"] = rng([popqa_entries[m]["readouts"]["raw"]["control_mid_cf"]
                                 for m in qwen], "{:+.2f}")
    macros["RawQwenHSix"] = rng([100 * popqa_entries[m]["readouts"]["raw"]["h6_excess"]
                                 for m in qwen], "{:+.0f}")
    macros["RawQwenCtrlFit"] = rng([popqa_entries[m]["readouts"]["lens"]["control_mid_cf"]
                                    for m in qwen], "{:+.2f}")

    lines = ["% Generated by scripts/report_stability.py -- do not edit by hand."]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out = Path(args.paper) / "generated"
    (out / "flip_stability_macros.tex").write_text("\n".join(lines) + "\n")
    for k, v in tables.items():
        (out / f"flip_{k}_table.tex").write_text(v)
    print("\n".join(f"  {k:26s} {v}" for k, v in macros.items()))
    print(f"\nwrote {out}/flip_stability_macros.tex and tables {sorted(tables)}")


if __name__ == "__main__":
    main()
