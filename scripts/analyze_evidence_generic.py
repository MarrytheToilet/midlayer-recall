"""Cross-dataset evidence probe: does the regime label, or the model family, predict repair?

Both Qwen3 models are *suppressed* on PopQA and *weak* on TriviaQA. Running the identical premise
manipulation (``--template qa``) on both datasets holds the model fixed while the question set and
retrieval pattern change. Llama-3.1-8B on PopQA provides a second model family.

Recovery is measured on flip items, damage on control items, exactly as in the relation-template run.
"""

import argparse
import json
import math
import random
from pathlib import Path

from scipy.stats import binomtest, fisher_exact

# Regime labels come from the frozen pooled protocol verdicts, not from these runs.
REGIMES = {
    ("popqa", "Qwen3-4B"): "suppressed",
    ("popqa", "Qwen3-8B"): "suppressed",
    ("popqa", "Llama-3.1-8B-Instruct"): "weak",
    ("triviaqa", "Qwen3-4B"): "weak",
    ("triviaqa", "Qwen3-8B"): "weak",
}
NAMES = {"popqa": "PopQA", "triviaqa": "TriviaQA"}
# LaTeX control words may not contain digits, so model tags are spelled out.
DIGITS = str.maketrans({"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
                        "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"})


def tag_for(model):
    return model.replace(".", "").replace("-", "").translate(DIGITS)
SETTINGS = ("none", "premise_true", "premise_other")


def read(path):
    return [json.loads(line) for line in open(path)]


def pct(a, b):
    return 100 * a / b if b else 0.0


def fmt_p(p):
    if p < 10 ** -100:
        return "<10^{-100}"
    if p >= 0.001:
        return f"{p:.3f}"
    exponent = math.floor(math.log10(p))
    return f"{p / 10 ** exponent:.1f}\\times10^{{{exponent}}}"


def boot_ci(a, b, n=20000, seed=0):
    rng = random.Random(seed)
    idx = range(len(a))
    diffs = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        diffs.append(sum(a[i] for i in s) / len(s) - sum(b[i] for i in s) / len(s))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def summarise(root):
    """Return {run: {setting: {"flip": [hit,...], "control": [damaged,...]}}} per item."""
    out = {}
    for path in sorted(Path(root).glob("*/evidence_generations.jsonl")):
        rows = read(path)
        if not rows:
            continue
        dataset, model = path.parent.name.split("_", 1)
        cells = {}
        for setting in SETTINGS:
            selected = [r for r in rows if r["setting"] == setting]
            cells[setting] = {
                "flip": [int(r["em"]) for r in selected if r["group"] == "flip"],
                "control": [1 - int(r["em"]) for r in selected if r["group"] == "control"],
                "flip_by_q": {r["question_id"]: int(r["em"]) for r in selected if r["group"] == "flip"},
            }
        out[(dataset, model)] = cells
    return out


def paired(cells):
    """Within-item: flip items recovered by the true premise only versus the wrong-premise control."""
    true_by_q, other_by_q = cells["premise_true"]["flip_by_q"], cells["premise_other"]["flip_by_q"]
    shared = sorted(set(true_by_q) & set(other_by_q))
    t = sum(1 for q in shared if true_by_q[q] and not other_by_q[q])
    o = sum(1 for q in shared if other_by_q[q] and not true_by_q[q])
    p = binomtest(t, t + o, 0.5).pvalue if t + o else 1.0
    return t, o, len(shared), p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/evidence_generic")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--macros", default="paper/acl/generated/evidence_generic_macros.tex")
    args = parser.parse_args()

    data = summarise(args.root)
    print(f"{'dataset':9s} {'model':24s} {'regime':11s} {'setting':14s} "
          f"{'recover':>8s} {'CI':>18s} {'damage':>8s}")
    table = {}
    for (dataset, model), cells in data.items():
        regime = REGIMES.get((dataset, model), "?")
        for setting in SETTINGS:
            flip, ctrl = cells[setting]["flip"], cells[setting]["control"]
            gain = sum(flip)
            lo, hi = boot_ci(flip, cells["none"]["flip"]) if flip and cells["none"]["flip"] else (0.0, 0.0)
            dmg = sum(ctrl)
            table[(dataset, model, setting)] = (gain, len(flip), dmg, len(ctrl))
            print(f"{dataset:9s} {model:24s} {regime:11s} {setting:14s} "
                  f"{pct(gain, len(flip)):7.1f}% [{100*lo:+6.1f},{100*hi:+7.1f}] "
                  f"{pct(dmg, len(ctrl)):7.1f}%")

    print("\nwithin-item: true premise only versus wrong premise only")
    pairs = {}
    for (dataset, model), cells in data.items():
        t, o, n, p = paired(cells)
        pairs[(dataset, model)] = (t, o, n, p)
        print(f"{dataset:9s} {model:24s} true-only {t:4d}  other-only {o:4d}  n={n:4d}  p={p:.3g}")

    # Pool the two Qwen3 models within each dataset: same weights' family, different regime label.
    print("\nregime test within Qwen3 (identical manipulation, identical models, different dataset)")
    pooled = {}
    for regime, dataset in (("suppressed", "popqa"), ("weak", "triviaqa")):
        gain = den = 0
        for model in ("Qwen3-4B", "Qwen3-8B"):
            key = (dataset, model, "premise_true")
            if key not in table:
                continue
            gain += table[key][0]
            den += table[key][1]
        pooled[regime] = (gain, den)
    for regime, (gain, den) in pooled.items():
        print(f"  {regime:11s} {gain}/{den} ({pct(gain, den):.1f}%)")
    if len(pooled) == 2:
        (a, na), (b, nb) = pooled["suppressed"], pooled["weak"]
        _, p = fisher_exact([[a, na - a], [b, nb - b]])
        print(f"  difference {pct(a, na) - pct(b, nb):+.1f} pts, Fisher p={p:.3g}")

    # Pool the within-item contrast over all six runs: does the premise carry evidence, or just format?
    t_all = sum(v[0] for v in pairs.values())
    o_all = sum(v[1] for v in pairs.values())
    p_all = binomtest(t_all, t_all + o_all, 0.5).pvalue
    print(f"\npooled over all runs: true-only {t_all}, other-only {o_all}, p={p_all:.3g}")

    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    with open(reports / "evidence_generic.json", "w") as f:
        json.dump({"table": {f"{d}|{m}|{s}": v for (d, m, s), v in table.items()},
                   "pooled_qwen3": pooled,
                   "paired": {f"{d}|{m}": list(v) for (d, m), v in pairs.items()},
                   "paired_all": [t_all, o_all, p_all]}, f, indent=1)

    lines = ["% Generated by scripts/analyze_evidence_generic.py. Do not edit by hand."]
    if len(pooled) == 2:
        (a, na), (b, nb) = pooled["suppressed"], pooled["weak"]
        _, p = fisher_exact([[a, na - a], [b, nb - b]])
        lines += [
            f"\\newcommand{{\\GenSupp}}{{${pct(a, na):.1f}\\%$}}",
            f"\\newcommand{{\\GenWeak}}{{${pct(b, nb):.1f}\\%$}}",
            f"\\newcommand{{\\GenDiff}}{{${pct(a, na) - pct(b, nb):+.1f}$}}",
            f"\\newcommand{{\\GenP}}{{{fmt_p(p)}}}",
        ]
    for model in sorted({m for (_, m, _) in table}):
        tag = tag_for(model)
        for dataset in ("popqa", "triviaqa"):
            key = (dataset, model, "premise_true")
            if key in table:
                gain, den, _, _ = table[key]
                lines.append(f"\\newcommand{{\\Gen{tag}{NAMES[dataset]}}}{{${pct(gain, den):.1f}\\%$}}")
    lines += [
        f"\\newcommand{{\\GenPairedTrue}}{{{t_all}}}",
        f"\\newcommand{{\\GenPairedOther}}{{{o_all}}}",
        f"\\newcommand{{\\GenPairedP}}{{{fmt_p(p_all)}}}",
    ]
    Path(args.macros).parent.mkdir(parents=True, exist_ok=True)
    Path(args.macros).write_text("\n".join(sorted(set(lines))) + "\n")

    body = []
    for (dataset, model), cells in sorted(data.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        flip, ctrl = cells["premise_true"]["flip"], cells["premise_true"]["control"]
        oflip, octrl = cells["premise_other"]["flip"], cells["premise_other"]["control"]
        if (len(flip), len(ctrl)) != (len(oflip), len(octrl)):
            raise ValueError(f"Premise denominators differ for {model} on {dataset}")
        values = [model.removesuffix("-Instruct"), NAMES[dataset], str(len(flip)), str(len(ctrl))]
        values.extend(f"{pct(sum(group), len(group)):.1f}" for group in (flip, ctrl, oflip, octrl))
        body.append(" & ".join(values) + r" \\")
    table = []
    for i, row in enumerate(body):
        model, rest = row.split(" & ", 1)
        if i and body[i-1].split(" & ", 1)[0] == model:
            model = ""
        elif i+1 < len(body) and body[i+1].split(" & ", 1)[0] == model:
            model = rf"\multirow{{2}}{{*}}{{{model}}}"
        table.append(model + " & " + rest)
    table_path = Path(args.macros).parent / "evidence_generic_table.tex"
    table_path.write_text("\n".join(table) + "\n")
    print(f"wrote {table_path}")
    print(f"\nwrote {args.macros} and {reports / 'evidence_generic.json'}")


if __name__ == "__main__":
    main()
