"""Does a flip item's latent lead predict whether a frozen edit recovers it?

The paper's correction results say every frozen intervention is net-negative.
This asks a sharper question: *which items* do those interventions convert, and
is the answer the items the lens flags?  For each gated model-dataset pair we
correlate a flip item's mid-band lens lead (correct minus foil) with first-token
recovery under each frozen edit, and then re-test the correlation after partialling
out the final correct-minus-winner gap -- an edit that adds a fixed vector in logit
space can only convert items that were already close, so lead must beat that
control to be informative.

Usage:
  PYTHONPATH=src python scripts/analyze_flip_recovery.py \
      --parent configs/flip_protocol_20261203.json --runs outputs/flip/* \
      --popqa configs/flip_popqa_protocol_20261203.json --popqa-runs outputs/flip_popqa/* \
      [--report reports/flip_recovery.json]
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

ALPHA = 0.05
FAMILY = ("H1", "H2", "H3", "H3b", "H4", "H6")
# Edits grouped by what they move. "prior" subtracts a per-candidate answer prior;
# "layer_contrast" scales an attention/MLP direction along the candidate axis;
# "mean_center" recentres the late MLP output.
KINDS = {"prior": "prior", "layer_contrast": "contrast", "mean_center": "centre"}


def kind_of(setting):
    for prefix, kind in KINDS.items():
        if setting.startswith(prefix):
            return kind
    return "other"


def partial_rho(x, y, z):
    """Spearman of x and z after removing the rank-linear effect of y from both."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(ry, a, 1), ry)
    out = stats.pearsonr(res(rx), res(rz))
    return float(out.statistic), float(out.pvalue)


def cell(run, protocol, label):
    name = Path(run).name
    split = ",".join(protocol["confirmatory_splits"])
    margin = (protocol.get("tost_margin") or {}).get(name)
    base = analyze(run, split, protocol, margin)
    gate = holm({h: base[h]["p"] for h in FAMILY if "p" in base[h]})["H2"] < ALPHA
    rows, _ = load(run, split)
    mid = band_layers(len(rows[0]["dla_mlp_cw"]), *protocol["mid_band_depth"])
    flip = [r for r in rows if r["group"] == "flip"]
    control = [r for r in rows if r["group"] == "control"]
    lead = np.array([np.mean([r["lens_cf"][l] for l in mid]) for r in flip])
    gap = np.array([r["final_cw"] for r in flip])
    result = {"model": name, "dataset": label, "gate": bool(gate),
              "n_flip": len(flip), "n_control": len(control), "edits": {}}
    if not gate:
        return result
    terc = np.digitize(lead, np.quantile(lead, [1 / 3, 2 / 3]))
    qgap = np.digitize(gap, np.quantile(gap, [1 / 3, 2 / 3]))
    for s in flip[0]["top1_correct"]:
        if s == "none":
            continue
        hit = np.array([bool(r["top1_correct"][s]) for r in flip])
        rho = stats.spearmanr(lead, hit.astype(float))
        prho, pp = partial_rho(lead, gap, hit.astype(float))
        g = stats.spearmanr(gap, hit.astype(float))
        result["edits"][s] = {
            "kind": kind_of(s),
            "flip_gained": int(hit.sum()),
            "control_lost": int(sum(not r["top1_correct"][s] for r in control)),
            "rho": float(rho.statistic), "p": float(rho.pvalue),
            "partial_rho": prho, "partial_p": pp,
            "gap_rho": float(g.statistic),
            "by_lead": [float(hit[terc == t].mean()) for t in range(3)],
            "by_gap": [float(hit[qgap == t].mean()) for t in range(3)],
        }
        result["edits"][s]["net"] = (result["edits"][s]["flip_gained"]
                                     - result["edits"][s]["control_lost"])
        result["edits"][s]["by_lead_n"] = [int((terc == t).sum()) for t in range(3)]
    return result


def fisher(ps):
    ps = [max(p, 1e-12) for p in ps if np.isfinite(p)]
    if not ps:
        return 1.0
    return float(stats.chi2.sf(-2 * np.sum(np.log(ps)), 2 * len(ps)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--popqa")
    ap.add_argument("--popqa-runs", nargs="+", default=[])
    ap.add_argument("--report")
    args = ap.parse_args()

    cells = []
    parent = json.load(open(args.parent))
    cells += [cell(r, parent, "parent") for r in args.runs]
    if args.popqa:
        popqa = json.load(open(args.popqa))
        cells += [cell(r, popqa, "popqa") for r in args.popqa_runs]
    gated = [c for c in cells if c["gate"]]

    print(f"\n{'=' * 122}\nRecovery vs. latent lead on gated model-dataset pairs "
          f"({len(gated)} of {len(cells)})\n{'=' * 122}")
    settings = sorted({s for c in gated for s in c["edits"]})
    for c in gated:
        print(f"\n{c['model']}  /  {c['dataset']}   n_flip={c['n_flip']} n_ctrl={c['n_control']}")
        print(f"  {'edit':22s} {'net':>5s} {'by lead-tercile':>20s} {'rho':>7s} {'p':>8s} "
              f"{'partial rho':>12s} {'p':>8s} {'gap rho':>8s}")
        for s in settings:
            if s not in c["edits"]:
                continue
            e = c["edits"][s]
            print(f"  {s:22s} {e['net']:+5d} "
                  + "/".join(f"{100 * v:3.0f}" for v in e["by_lead"]).rjust(20)
                  + f" {e['rho']:+7.3f} {e['p']:8.2g} {e['partial_rho']:+12.3f} "
                    f"{e['partial_p']:8.2g} {e['gap_rho']:+8.3f}")

    print(f"\n{'=' * 122}\nPooled across the {len(gated)} gated cells\n{'=' * 122}")
    summary = {}
    for s in settings:
        es = [c["edits"][s] for c in gated if s in c["edits"]]
        rhos = [e["rho"] for e in es]
        prs = [e["partial_rho"] for e in es]
        summary[s] = {
            "kind": es[0]["kind"],
            "n_cells": len(es),
            "rho_mean": float(np.mean(rhos)),
            "rho_min": float(np.min(rhos)), "rho_max": float(np.max(rhos)),
            "n_negative": int(sum(r < 0 for r in rhos)),
            "fisher_p": fisher([e["p"] for e in es]),
            "partial_mean": float(np.mean(prs)),
            "n_partial_negative": int(sum(r < 0 for r in prs)),
            "partial_fisher_p": fisher([e["partial_p"] for e in es]),
            "net_sum": int(sum(e["net"] for e in es)),
            "by_lead_mean": [float(np.mean([e["by_lead"][t] for e in es])) for t in range(3)],
            "by_gap_mean": [float(np.mean([e["by_gap"][t] for e in es])) for t in range(3)],
        }
    print(f"{'edit':22s} {'kind':8s} {'net':>5s} {'lead terciles':>16s} {'gap terciles':>16s} "
          f"{'rho mean':>9s} {'neg':>5s} {'Fisher p':>10s} {'partial':>8s} {'Fisher p':>10s}")
    for s, v in summary.items():
        print(f"{s:22s} {v['kind']:8s} {v['net_sum']:+5d} "
              + "/".join(f"{100 * x:3.0f}" for x in v["by_lead_mean"]).rjust(16) + " "
              + "/".join(f"{100 * x:3.0f}" for x in v["by_gap_mean"]).rjust(16) + " "
              f"{v['rho_mean']:+9.3f} {v['n_negative']:2d}/{v['n_cells']:<2d} "
              f"{v['fisher_p']:10.2g} {v['partial_mean']:+8.3f} {v['partial_fisher_p']:10.2g}")

    by_kind = {}
    for s, v in summary.items():
        by_kind.setdefault(v["kind"], []).append(v)
    print("\nby intervention family (cell means):")
    for kind, vs in by_kind.items():
        print(f"  {kind:8s} edits {len(vs)}  rho mean {np.mean([v['rho_mean'] for v in vs]):+.3f}  "
              f"lead terciles " + "/".join(f"{100 * x:.0f}" for x in
                                           np.mean([v["by_lead_mean"] for v in vs], 0))
              + "  net sum " + f"{sum(v['net_sum'] for v in vs):+d}")

    if args.report:
        Path(args.report).write_text(json.dumps(
            {"cells": cells, "gated_cells": len(gated), "pooled": summary}, indent=1,
            default=float) + "\n")
        print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
