"""Information-addition probe analysis: does supplying the supporting premise help by regime?

Mirrors scripts/analyze_dola_popqa.py so the two intervention classes land in comparable columns.
DoLa changes the decision rule at fixed evidence; this changes the evidence at fixed decoding. The
question is whether the regime label predicts which of the two rescues a failed candidate.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

from scipy.stats import binomtest, fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trace_qa.flip import select_item

REGIME = {
    "Llama-3.2-3B-Instruct": "weak",
    "Llama-3.1-8B-Instruct": "weak",
    "Qwen3-4B": "suppressed",
    "Qwen3-8B": "suppressed",
}
SETTINGS = ("none", "premise_true", "premise_other")


def read(path):
    return [json.loads(line) for line in open(path)]


def item_groups(pool_dir):
    out = {"flip": [], "control": []}
    for split in ("validation", "confirmation"):
        path = pool_dir / f"pools_{split}.jsonl"
        if path.exists():
            for r in read(path):
                item, _ = select_item(r)
                if item is not None:
                    out[item["group"]].append(r["question_id"])
    return out


def boot_ci(a, b, n=20000, seed=0):
    rng = random.Random(seed)
    idx = range(len(a))
    diffs = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        diffs.append(sum(a[i] for i in s) / len(s) - sum(b[i] for i in s) / len(s))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def fmt_p(p):
    if p < 0.01:
        exponent = math.floor(math.log10(p))
        return f"{p / 10 ** exponent:.1f}\\times10^{{{exponent}}}"
    return f"{p:.2f}"


def pct(a, b):
    return f"{100 * a / b:.1f}"


def premise_row(model, row):
    """Keep gains and losses adjacent under each premise and check denominators."""
    cells_at = row["settings"]
    true = cells_at.get("premise_true") or cells_at["premise_other"]
    row_values = [model.removesuffix("-Instruct"), "PopQA",
                  str(true["n_flip"]), str(true["n_control"])]
    for setting in ("premise_true", "premise_other"):
        stats = cells_at.get(setting)
        if not stats:
            row_values.extend(["--", "--"])
            continue
        if any(stats[k] != true[k] for k in ("n_flip", "n_control")):
            raise ValueError(f"Premise denominators differ for {model}")
        row_values.extend([pct(stats["gained"], stats["n_flip"]),
                           pct(stats["lost"], stats["n_control"])])
    return " & ".join(row_values) + r" \\"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/evidence_popqa")
    ap.add_argument("--pools", default="outputs/dola_popqa")
    ap.add_argument("--items", default="data/popqa/rag_items.jsonl")
    ap.add_argument("--macros", default="paper/acl/generated/evidence_macros.tex")
    ap.add_argument("--report", default="reports/evidence_popqa.json")
    args = ap.parse_args()

    rows = {}
    for model, regime in REGIME.items():
        path = Path(args.root) / model / "evidence_generations.jsonl"
        if not path.exists():
            print(f"skip {model}: no {path}")
            continue
        gens = {}
        for g in read(path):
            gens.setdefault(g["setting"], {})[g["question_id"]] = g
        items = item_groups(Path(args.pools) / model)
        row = {"regime": regime, "settings": {}}
        for name in SETTINGS:
            if name not in gens:
                continue
            flip = [q for q in items["flip"] if q in gens[name]]
            ctrl = [q for q in items["control"] if q in gens[name]]
            gain = [int(bool(gens[name][q]["em"])) for q in flip]
            dmg = [int(not bool(gens[name][q]["em"])) for q in ctrl]
            lo, hi = boot_ci(gain, dmg) if flip and ctrl else (float("nan"), float("nan"))
            margins_flip = [gens[name][q]["margin"] for q in flip]
            margins_ctrl = [gens[name][q]["margin"] for q in ctrl]
            row["settings"][name] = {
                "n_flip": len(flip), "gained": sum(gain), "n_control": len(ctrl), "lost": sum(dmg),
                "flip_rate": sum(gain) / max(len(flip), 1),
                "control_damage": sum(dmg) / max(len(ctrl), 1),
                "net_rate": sum(gain) / max(len(flip), 1) - sum(dmg) / max(len(ctrl), 1),
                "net_rate_ci": [lo, hi],
                "margin_flip": sum(margins_flip) / max(len(margins_flip), 1),
                "margin_control": sum(margins_ctrl) / max(len(margins_ctrl), 1),
                "_gain": gain, "_dmg": dmg, "_mflip": margins_flip,
            }
        rows[model] = row

    if not rows:
        print("no results yet")
        return

    header = f"{'model':26s} {'regime':11s} {'setting':14s} {'gain%':>7s} {'dmg%':>7s} {'net':>7s}  {'CI':>16s} {'margin flip':>12s}"
    print(header)
    for model, row in rows.items():
        for name, s in row["settings"].items():
            lo, hi = s["net_rate_ci"]
            print(f"{model:26s} {row['regime']:11s} {name:14s} {100 * s['flip_rate']:7.1f} "
                  f"{100 * s['control_damage']:7.1f} {100 * s['net_rate']:7.1f} "
                  f"[{100 * lo:+6.1f}, {100 * hi:+6.1f}] {s['margin_flip']:12.2f}")

    pooled = {}
    for name in SETTINGS:
        agg = {}
        for regime in ("weak", "suppressed"):
            sel = [r["settings"][name] for r in rows.values() if r["regime"] == regime and name in r["settings"]]
            if not sel:
                agg[regime] = None
                continue
            agg[regime] = {"g": sum(s["gained"] for s in sel), "gn": sum(s["n_flip"] for s in sel),
                           "d": sum(s["lost"] for s in sel), "dn": sum(s["n_control"] for s in sel)}
        if agg.get("weak") and agg.get("suppressed"):
            w, sp = agg["weak"], agg["suppressed"]
            agg["p_gain"] = fisher_exact([[sp["g"], sp["gn"] - sp["g"]], [w["g"], w["gn"] - w["g"]]])[1]
            agg["p_dmg"] = fisher_exact([[w["d"], w["dn"] - w["d"]], [sp["d"], sp["dn"] - sp["d"]]])[1]
            pooled[name] = agg

    print("\npooled by regime (recovery over flip items, damage over control items)")
    for name, v in pooled.items():
        w, sp = v["weak"], v["suppressed"]
        print(f"  {name:14s} gain weak {w['g']}/{w['gn']} ({pct(w['g'], w['gn'])}%) "
              f"supp {sp['g']}/{sp['gn']} ({pct(sp['g'], sp['gn'])}%) p={v['p_gain']:.3g}"
              f" | dmg weak {pct(w['d'], w['dn'])}% supp {pct(sp['d'], sp['dn'])}% p={v['p_dmg']:.3g}")

    print("\npaired within-item contrast: same items, true premise vs contrast premise")
    paired = {}
    for regime in ("weak", "suppressed"):
        sel = [r for r in rows.values() if r["regime"] == regime]
        a, b = [], []
        for r in sel:
            st, so = r["settings"].get("premise_true"), r["settings"].get("premise_other")
            if not st or not so:
                continue
            n = min(len(st["_gain"]), len(so["_gain"]))
            a += st["_gain"][:n]
            b += so["_gain"][:n]
        if a:
            lo, hi = boot_ci(a, b)
            paired[regime] = {"true_only": sum(x and not y for x, y in zip(a, b)),
                              "other_only": sum(y and not x for x, y in zip(a, b)),
                              "n": len(a), "diff": (sum(a) - sum(b)) / len(a), "ci": [lo, hi]}
    for regime, v in paired.items():
        if v["true_only"] or v["other_only"]:
            p = binomtest(v["true_only"], v["true_only"] + v["other_only"], 0.5).pvalue
            v["p"] = p
            print(f"  {regime:11s} n={v['n']} true-only {v['true_only']} other-only {v['other_only']} "
                  f"diff {100 * v['diff']:+.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}] p={p:.3g}")

    # Grading robustness: strict EM is the paper's standard, but a premise that contradicts the model
    # can provoke a correction sentence ("No, X is Y") that exact match rejects. Re-score by containment.
    relaxed = {}
    if Path(args.items).exists():
        canon = {r["question_id"]: r["canonical_answer"] for r in read(args.items)}
        for model, row in rows.items():
            for name in row["settings"]:
                path = Path(args.root) / model / "evidence_generations.jsonl"
                hits = {}
                for g in read(path):
                    if g["setting"] != name:
                        continue
                    from trace_qa.protocol import normalize_trivia_answer
                    gold = normalize_trivia_answer(canon[g["question_id"]])
                    hits[g["question_id"]] = gold in normalize_trivia_answer(g["text"])
                items_g = item_groups(Path(args.pools) / model)
                flip = [q for q in items_g["flip"] if q in hits]
                ctrl = [q for q in items_g["control"] if q in hits]
                relaxed.setdefault(name, {}).setdefault(row["regime"], {"g": 0, "gn": 0, "d": 0, "dn": 0})
                agg = relaxed[name][row["regime"]]
                agg["g"] += sum(hits[q] for q in flip)
                agg["gn"] += len(flip)
                agg["d"] += sum(not hits[q] for q in ctrl)
                agg["dn"] += len(ctrl)
        print("\ncontainment re-scoring (robustness)")
        for name, v in relaxed.items():
            for regime, a in v.items():
                print(f"  {name:14s} {regime:11s} gain {a['g']}/{a['gn']} ({pct(a['g'], a['gn'])}%) "
                      f"dmg {pct(a['d'], a['dn'])}%")

    clean = {m: {k: {kk: vv for kk, vv in s.items() if not kk.startswith("_")}
                 for k, s in r["settings"].items()}
             for m, r in rows.items()}
    out = {"regime": {m: r["regime"] for m, r in rows.items()},
           "models": clean,
           "pooled": {k: {kk: vv for kk, vv in v.items() if kk not in ("weak", "suppressed")} for k, v in pooled.items()},
           "pooled_counts": {k: {r: {kk: v[r][kk] for kk in ("g", "gn", "d", "dn")} for r in ("weak", "suppressed")}
                             for k, v in pooled.items()},
           "paired": paired, "relaxed": relaxed}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.report, "w"), indent=1)

    if pooled.get("premise_true"):
        t = pooled["premise_true"]
        w, sp = t["weak"], t["suppressed"]
        lines = [
            "% generated by scripts/analyze_evidence_popqa.py -- do not edit",
            f"\\newcommand{{\\EvidN}}{{{max(s['n_flip'] + s['n_control'] for s in rows[next(iter(rows))]['settings'].values())}}}",
            f"\\newcommand{{\\EvidModels}}{{{len(rows)}}}",
            f"\\newcommand{{\\EvidWeakGain}}{{{w['g']}/{w['gn']}}}",
            f"\\newcommand{{\\EvidSuppGain}}{{{sp['g']}/{sp['gn']}}}",
            f"\\newcommand{{\\EvidWeakGainPct}}{{{pct(w['g'], w['gn'])}\\%}}",
            f"\\newcommand{{\\EvidSuppGainPct}}{{{pct(sp['g'], sp['gn'])}\\%}}",
            f"\\newcommand{{\\EvidGainP}}{{{fmt_p(t['p_gain'])}}}",
            f"\\newcommand{{\\EvidWeakDmg}}{{{pct(w['d'], w['dn'])}\\%}}",
            f"\\newcommand{{\\EvidSuppDmg}}{{{pct(sp['d'], sp['dn'])}\\%}}",
            f"\\newcommand{{\\EvidDmgP}}{{{fmt_p(t['p_dmg'])}}}",
        ]
        if pooled.get("premise_other"):
            o = pooled["premise_other"]
            lines += [
                f"\\newcommand{{\\EvidWeakGainOther}}{{{o['weak']['g']}/{o['weak']['gn']}}}",
                f"\\newcommand{{\\EvidSuppGainOther}}{{{o['suppressed']['g']}/{o['suppressed']['gn']}}}",
                f"\\newcommand{{\\EvidWeakGainOtherPct}}{{{pct(o['weak']['g'], o['weak']['gn'])}\\%}}",
                f"\\newcommand{{\\EvidSuppGainOtherPct}}{{{pct(o['suppressed']['g'], o['suppressed']['gn'])}\\%}}",
                f"\\newcommand{{\\EvidGainOtherP}}{{{fmt_p(o['p_gain'])}}}",
                f"\\newcommand{{\\EvidWeakDmgOther}}{{{pct(o['weak']['d'], o['weak']['dn'])}\\%}}",
                f"\\newcommand{{\\EvidSuppDmgOther}}{{{pct(o['suppressed']['d'], o['suppressed']['dn'])}\\%}}",
                f"\\newcommand{{\\EvidGap}}{{{float(pct(sp['g'], sp['gn'])) - float(pct(w['g'], w['gn'])):.1f}}}",
            ]
        for regime, label in (("weak", "Weak"), ("suppressed", "Supp")):
            pr = paired.get(regime)
            if pr:
                lines += [
                    f"\\newcommand{{\\EvidPaired{label}True}}{{{pr['true_only']}}}",
                    f"\\newcommand{{\\EvidPaired{label}Only}}{{{pr['other_only']}}}",
                    f"\\newcommand{{\\EvidPaired{label}N}}{{{pr['n']}}}",
                    f"\\newcommand{{\\EvidPaired{label}P}}{{{fmt_p(pr['p'])}}}",
                ]
        lines += ["\\newcommand{\\EvidSuppModels}{Qwen3-4B and Qwen3-8B}",
                  "\\newcommand{\\EvidWeakModels}{Llama-3.2-3B and Llama-3.1-8B}"]
        Path(args.macros).parent.mkdir(parents=True, exist_ok=True)
        Path(args.macros).write_text("\n".join(lines) + "\n")
        body = [premise_row(model, row) for model, row in rows.items()
                if "premise_true" in row["settings"] or "premise_other" in row["settings"]]
        body = [line.replace(" & PopQA & ", (rf" & \multirow{{{len(body)}}}{{*}}{{PopQA}} & "
                                             if i == 0 else " & & ")) for i, line in enumerate(body)]
        table = [
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll|rr|rr|rr@{}}",
            r"\firstline",
            r"\headcell{Model} & \headcell{Dataset} & \multicolumn{2}{c}{Sample size} & \multicolumn{2}{c}{Correct premise (\%)} & \multicolumn{2}{c}{Incorrect premise (\%)} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
            r"& & Flips & Controls & Gain & Loss & Gain & Loss \\",
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textit{Relation statement}} \\",
            *body,
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textit{Question--answer example}} \\",
            r"\inputrows generated/evidence_generic_table.tex",
            r"\lastline",
            r"\end{tabular*}",
        ]
        table_path = Path(args.macros).parent / "evidence_popqa_table.tex"
        table_path.write_text("\n".join(table) + "\n")
        print(f"wrote {table_path}")
        print(f"\nwrote {args.macros} and {args.report}")


if __name__ == "__main__":
    main()
