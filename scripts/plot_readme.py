"""Rebuild the README charts and per-model selector table from an unpacked numerics-v1 release."""

import argparse
import csv
from html import escape
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


INK, SUBTLE = "#102644", "#475974"
PINK, BLUE, BOTH, NEUTRAL = "#f6bbce", "#add7fa", "#dcd6ef", "#e9ecef"


MODELS = (
    "Qwen2.5-0.5B-Instruct",
    "Llama-3.2-3B-Instruct",
    "Llama-3.1-8B-Instruct",
    "Qwen3-4B",
    "Qwen3-8B",
)


def label(x, y, value, size=20, anchor="start", *, bold=False, serif=False, color=INK):
    font = "Georgia, Cambria, Times New Roman, serif" if serif else "Inter, Arial, sans-serif"
    return (
        f'<text x="{x:.2f}" y="{y}" font-family="{font}" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">'
        f"{escape(str(value))}</text>"
    )


def box(x, y, width, height, color):
    return f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>'


def chart(title, context, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
        f'viewBox="0 0 1000 {height}" role="img">',
        f"<title>{escape(title)} · {escape(context)}</title>",
        box(0, 0, 1000, height, "#fffcf9"),
        label(32, 53, title, 36, serif=True),
        label(968, 51, context, 18, "end", color=SUBTLE),
        box(32, 75, 936, 1, "#aeb8c5"),
    ]


def legend(parts, y, items):
    for x, color, name in items:
        parts.append(box(x, y - 14, 19, 15, color))
        parts.append(label(x + 28, y, name, 18, color=SUBTLE))


def bar(parts, x, y, scale, segments):
    for fraction, color in segments:
        width = scale * fraction
        parts.append(box(x, y - 17, width, 34, color))
        if color != NEUTRAL:
            parts.append(label(x + width / 2, y + 6, f"{fraction:.1%}", 17, "middle"))
        x += width
    return x


def leads(data):
    parts = chart("How often each token leads", "Qwen3-8B  ·  Blocks 15–25", 364)
    legend(
        parts,
        111,
        [
            (32, BOTH, "Both lead"),
            (233, PINK, "Only the correct token leads"),
            (566, BLUE, "Only the foil leads"),
        ],
    )
    parts.append(label(898, 111, "Excess", 18, "middle", bold=True))
    for i, dataset in enumerate(("TriviaQA", "PopQA")):
        with np.load(data / f"{dataset}_Qwen3-8B_margins.npz") as archive:
            rows = archive["rows"]
        errors = rows[rows[:, 2] == 1]
        # Columns 5 and 6 store correct minus winner and winner minus foil.
        correct, foil = errors[:, 5] > 0, errors[:, 6] < 0
        both = correct & foil
        excess = 100 * (correct.mean() - foil.mean())
        y = 157 + i * 116
        parts.extend(
            [
                label(32, y + 15, dataset, 26, serif=True, bold=True),
                label(32, y + 42, f"{len(errors)} errors", 17, color=SUBTLE),
                label(898, y + 31, f"{excess:+.1f} pp", 32, "middle", serif=True, bold=True),
            ]
        )
        for name, mask, color, row in (("Correct", correct, PINK, y), ("Foil", foil, BLUE, y + 43)):
            parts.append(label(233, row + 7, name, 19, "end"))
            end = bar(parts, 249, row, 1000, [(both.mean(), BOTH), ((mask & ~both).mean(), color)])
            parts.append(label(end + 12, row + 7, f"{mask.mean():.1%}", 21, bold=True))
        print(
            dataset,
            len(errors),
            "errors | correct only, foil only, both, neither:",
            (correct & ~foil).sum(),
            (foil & ~correct).sum(),
            both.sum(),
            (~correct & ~foil).sum(),
        )
    parts.append(box(32, 237, 936, 1, "#d6dbe0"))
    return parts


def wins(data, model):
    counts = np.zeros(3, dtype=int)
    for split in ("validation", "confirmation"):
        with np.load(data / f"TriviaQA_{model}_{split}.npz") as archive:
            scores, correct, rival = archive["probe"], archive["em"].astype(bool), archive["rival"]
        eligible = (rival >= 0) & ~correct[:, 0]
        best_correct = np.where(correct, scores, -np.inf).max(axis=1)
        best_wrong = np.where(correct, -np.inf, scores).max(axis=1)
        # Column zero is the greedy answer. Ties do not count as wins.
        counts += [
            eligible.sum(),
            (eligible & (best_correct > scores[:, 0])).sum(),
            (eligible & (best_correct > best_wrong)).sum(),
        ]
    return counts


def competition(data):
    parts = chart("Probe wins against one or all rivals", "TriviaQA  ·  Fixed probe scores", 495)
    legend(
        parts,
        111,
        [
            (32, PINK, "Beats every rival"),
            (283, BLUE, "Win lost to another rival"),
            (607, NEUTRAL, "Fails to beat the greedy error"),
        ],
    )
    for x, title in [(268, "Errors"), (784, "vs. one"), (875, "vs. all"), (968, "Lost")]:
        parts.append(label(x, 157, title, 18, "end", bold=True))
    parts.extend(
        [
            label(32, 157, "Model", 18, bold=True),
            label(295, 157, "Share of eligible errors", 18, bold=True),
        ]
    )
    rows = {m.removesuffix("-Instruct"): wins(data, m) for m in MODELS}
    rows["All models"] = np.sum(list(rows.values()), axis=0)
    for i, (model, (n, one, full)) in enumerate(rows.items()):
        total = model == "All models"
        y = 193 + 50 * i + (10 if total else 0)
        parts.append(label(32, y + 7, model, 20, bold=total))
        bar(parts, 295, y, 393, [(full / n, PINK), ((one - full) / n, BLUE), ((n - one) / n, NEUTRAL)])
        for x, count in [(268, n), (784, one), (875, full), (968, one - full)]:
            parts.append(label(x, y + 7, f"{count:,}", 21, "end", bold=total))
    parts.append(box(32, 423, 936, 1, "#aeb8c5"))
    return parts


def selector_row(data, model):
    """AUC pools finite candidates. Gain/loss instead compare one answer per question."""
    arrays = []
    for split in ("validation", "confirmation"):
        with np.load(data / f"TriviaQA_{model}_{split}.npz") as z:
            arrays.append((z["probe"], z["ll"], z["em"].astype(bool)))
    probe, ll, correct = [np.concatenate(pair) for pair in zip(*arrays)]
    valid = np.isfinite(probe)
    labels = correct[valid]
    positives = labels.sum()
    u = rankdata(probe[valid])[labels].sum() - positives * (positives + 1) / 2
    auc = u / (positives * (~labels).sum())
    row = {"model": model, "auc": f"{auc:.3f}"}
    greedy = correct[:, 0]
    for name, scores in (("probe", probe), ("sum", ll)):
        chosen = correct[np.arange(len(greedy)), scores.argmax(axis=1)]
        row[name + "_gain"] = int((chosen & ~greedy).sum())
        row[name + "_loss"] = int((~chosen & greedy).sum())
        row[name + "_net"] = row[name + "_gain"] - row[name + "_loss"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory containing numeric/ and checks/")
    parser.add_argument("--output", type=Path, default=Path("assets"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, draw in (("paired-leads", leads), ("answer-competition", competition)):
        elements = draw(args.archive / "numeric")
        (args.output / f"{name}.svg").write_text("\n".join([*elements, "</svg>", ""]), encoding="utf-8")

    summary = [selector_row(args.archive / "numeric", name) for name in MODELS]
    with (args.output / "selectors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for name in ("probe", "sum"):
        print(name, "pooled | gains, losses, net:",
              *(sum(r[f"{name}_{key}"] for r in summary) for key in ("gain", "loss", "net")))

    # The switching comparison uses confirmation alone, unlike the two plots.
    with (args.archive / "checks/switch.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["pool"]) == 37]
    for rule in ("sum", "probe", "mix", "switch"):
        totals = [sum(int(r[k]) for r in rows if r["rule"] == rule) for k in ("gains", "losses", "net")]
        print(rule, "confirmation | gains, losses, net:", *totals)


if __name__ == "__main__":
    main()
