"""Collect the exploratory DoLa-on-PopQA probe: does the regime label predict decoder-level recovery?

Not a registered test. It asks the directional question the TriviaQA S3 study raised: contrastive
decoding can only help if the correct answer exists in the distribution but is masked, which is the
suppression regime's claim. We therefore run DoLa on a 600-question PopQA confirmatory subset for the
four PopQA models that pass the gate, and compare flip-item recovery against control-item damage.
"""

import argparse
import json
import random
import sys
from pathlib import Path

from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trace_qa.flip import select_item

REGIME = {
    "Llama-3.2-3B-Instruct": "weak",
    "Llama-3.1-8B-Instruct": "weak",
    "Qwen3-4B": "suppressed",
    "Qwen3-8B": "suppressed",
}


def read(path):
    return [json.loads(line) for line in open(path)]


def item_groups(pool_dir):
    """Rebuild each question's flip/control group from its pool candidates, as the runner does."""
    out = {"flip": [], "control": []}
    for split in ("validation", "confirmation"):
        path = pool_dir / f"pools_{split}.jsonl"
        if not path.exists():
            continue
        for r in read(path):
            item, _ = select_item(r)
            if item is not None:
                out[item["group"]].append(r["question_id"])
    return out


def boot_ci(a, b, n=20000, seed=0):
    """Paired bootstrap CI for mean(a) - mean(b) over per-question indicators."""
    rng = random.Random(seed)
    idx = range(len(a))
    diffs = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        diffs.append(sum(a[i] for i in s) / len(s) - sum(b[i] for i in s) / len(s))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/dola_popqa")
    ap.add_argument("--pools", default="outputs/dola_popqa")
    ap.add_argument("--macros", default="paper/acl/generated/dola_popqa_macros.tex")
    ap.add_argument("--report", default="reports/dola_popqa.json")
    args = ap.parse_args()

    rows = {}
    for model, regime in REGIME.items():
        path = Path(args.root) / model / "dola_results.json"
        if not path.exists():
            print(f"skip {model}: no {path}")
            continue
        res = json.load(open(path))
        gens = {}
        for g in read(Path(args.root) / model / "dola_generations.jsonl"):
            gens.setdefault(g["setting"], {})[g["question_id"]] = g
        items = item_groups(Path(args.pools) / model)
        row = {"regime": regime, "n_flip": len(items["flip"]), "n_control": len(items["control"]),
               "greedy_em": res["greedy_rep1.0_em"], "settings": {}}
        for name, v in res.items():
            if not isinstance(v, dict) or "net" not in v:
                continue
            flip = [q for q in items["flip"] if q in gens.get(name, {})]
            ctrl = [q for q in items["control"] if q in gens.get(name, {})]
            gain = [int(bool(gens[name][q]["em"])) for q in flip]
            dmg = [int(not bool(gens[name][q]["em"])) for q in ctrl]
            lo, hi = boot_ci(gain, dmg) if flip and ctrl else (float("nan"), float("nan"))
            row["settings"][name] = {
                "n_flip": len(flip), "gained": sum(gain),
                "n_control": len(ctrl), "lost": sum(dmg),
                "flip_rate": sum(gain) / max(len(flip), 1),
                "control_damage": sum(dmg) / max(len(ctrl), 1),
                "net_rate": sum(gain) / max(len(flip), 1) - sum(dmg) / max(len(ctrl), 1),
                "net_rate_ci": [lo, hi], "net": v["net"],
            }
        rows[model] = row

    print(f"{'model':26s} {'regime':11s} {'setting':13s} {'gain%':>7s} {'dmg%':>7s} {'net rate':>9s}  95% CI")
    for model, row in rows.items():
        for name, s in row["settings"].items():
            lo, hi = s["net_rate_ci"]
            print(f"{model:26s} {row['regime']:11s} {name:13s} {100*s['flip_rate']:7.1f} "
                  f"{100*s['control_damage']:7.1f} {100*s['net_rate']:9.1f}  [{100*lo:+.1f}, {100*hi:+.1f}]")

    print("\nmean net rate by regime, per setting")
    for name in next(iter(rows.values()))["settings"]:
        out = {}
        for regime in ("weak", "suppressed"):
            vals = [r["settings"][name]["net_rate"] for r in rows.values() if r["regime"] == regime]
            out[regime] = sum(vals) / len(vals)
        print(f"  {name:13s} weak {100*out['weak']:+.1f}  suppressed {100*out['suppressed']:+.1f}  "
              f"diff {100*(out['suppressed']-out['weak']):+.1f}")

    pooled = {}
    for name in next(iter(rows.values()))["settings"]:
        agg = {}
        for regime in ("weak", "suppressed"):
            sel = [r["settings"][name] for r in rows.values() if r["regime"] == regime]
            agg[regime] = {
                "g": sum(s["gained"] for s in sel), "gn": sum(s["n_flip"] for s in sel),
                "d": sum(s["lost"] for s in sel), "dn": sum(s["n_control"] for s in sel),
            }
        w, sp = agg["weak"], agg["suppressed"]
        p_gain = fisher_exact([[sp["g"], sp["gn"] - sp["g"]], [w["g"], w["gn"] - w["g"]]])[1]
        p_dmg = fisher_exact([[w["d"], w["dn"] - w["d"]], [sp["d"], sp["dn"] - sp["d"]]])[1]
        pooled[name] = {**agg, "p_gain": p_gain, "p_dmg": p_dmg}

    print("\npooled by regime")
    for name, v in pooled.items():
        w, sp = v["weak"], v["suppressed"]
        print(f"  {name:13s} gain weak {w['g']}/{w['gn']} supp {sp['g']}/{sp['gn']} p={v['p_gain']:.2g}"
              f" | dmg weak {w['d']}/{w['dn']} supp {sp['d']}/{sp['dn']} p={v['p_dmg']:.2g}")

    NQ = json.load(open(Path(args.root) / next(iter(rows)) / "dola_results.json"))["n_questions"]

    def pct(a, b):
        return f"{100 * a / b:.1f}"

    def fmt_p(p):
        if p >= .01:
            return f"${p:.2f}$"
        mantissa, power = f"{p:.1e}".split("e")
        return f"${mantissa}\\times10^{{{int(power)}}}$"

    hi, lo, rp = pooled["dola_high"], pooled["dola_low"], pooled["greedy_rep1.2"]
    lines = [
        "% generated by scripts/analyze_dola_popqa.py -- do not edit",
        f"\\newcommand{{\\DolaPopN}}{{{NQ}}}",
        f"\\newcommand{{\\DolaPopModels}}{{{len(rows)}}}",
        f"\\newcommand{{\\DolaPopWeakGainHi}}{{{hi['weak']['g']}/{hi['weak']['gn']}}}",
        f"\\newcommand{{\\DolaPopSuppGainHi}}{{{hi['suppressed']['g']}/{hi['suppressed']['gn']}}}",
        f"\\newcommand{{\\DolaPopGainHiP}}{{{fmt_p(hi['p_gain'])}}}",
        f"\\newcommand{{\\DolaPopSuppGainHiPct}}{{{pct(hi['suppressed']['g'], hi['suppressed']['gn'])}\\%}}",
        f"\\newcommand{{\\DolaPopWeakDmgHi}}{{{pct(hi['weak']['d'], hi['weak']['dn'])}\\%}}",
        f"\\newcommand{{\\DolaPopSuppDmgHi}}{{{pct(hi['suppressed']['d'], hi['suppressed']['dn'])}\\%}}",
        f"\\newcommand{{\\DolaPopDmgHiP}}{{{fmt_p(hi['p_dmg'])}}}",
        f"\\newcommand{{\\DolaPopSuppGainLo}}{{{lo['suppressed']['g']}/{lo['suppressed']['gn']}}}",
        f"\\newcommand{{\\DolaPopGainLoP}}{{{fmt_p(lo['p_gain'])}}}",
        f"\\newcommand{{\\DolaPopWeakGainRp}}{{{rp['weak']['g']}/{rp['weak']['gn']}}}",
        f"\\newcommand{{\\DolaPopSuppGainRp}}{{{rp['suppressed']['g']}/{rp['suppressed']['gn']}}}",
        f"\\newcommand{{\\DolaPopGainRpP}}{{{fmt_p(rp['p_gain'])}}}",
        "\\newcommand{\\DolaPopSuppModels}{Qwen3-4B and Qwen3-8B}",
        "\\newcommand{\\DolaPopWeakModels}{Llama-3.2-3B and Llama-3.1-8B}",
    ]
    table = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l|rr|rr@{}}",
        r"\firstline",
        r"\headcell{Decoder} & \multicolumn{2}{c}{Llama} & \multicolumn{2}{c}{Qwen3} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"& Gain & Loss & Gain & Loss \\",
        r"\midrule",
    ]
    for name, settings in (("High", hi), ("Low", lo), ("Rep.\\ 1.2", rp)):
        if settings is rp:
            table.append(r"\groupline")
        row = [name]
        for group in ("weak", "suppressed"):
            counts = settings[group]
            row.extend(f"{counts[k]}/{counts[k + 'n']}" for k in ("g", "d"))
        table.append(" & ".join(row) + r" \\")
    table += [r"\lastline", r"\end{tabular*}"]
    Path(args.macros).with_name("dola_popqa_table.tex").write_text("\n".join(table) + "\n")
    Path(args.macros).write_text("\n".join(lines) + "\n")
    print(f"\nwrote {args.macros}")
    Path(args.report).write_text(json.dumps({"rows": rows, "pooled": pooled}, indent=1))
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
