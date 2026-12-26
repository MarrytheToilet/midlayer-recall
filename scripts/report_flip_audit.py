"""Write the exploratory foil, joint-event, boundary and switching tables."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path("outputs/flip_camera_revision")
AUDIT = ROOT / "robustness"
DEST = Path("paper/acl/tables")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def fmt(value, digits=1, signed=False):
    text = format(float(value), ("+" if signed else "") + "." + str(digits) + "f")
    return text.replace("-", "$-$")


def interval(lo, hi):
    return "[" + fmt(lo) + ", " + fmt(hi) + "]"


def row(lines, cells):
    lines.append(" & ".join(map(str, cells)) + r" \\")


def save(name, lines):
    (DEST / ("flip_" + name + ".tex")).write_text(
        "\n".join(lines + [r"\lastline", r"\end{tabular*}"]) + "\n"
    )


def foil_table():
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll|rrrrrr|rrrrrr@{}}",
        r"\firstline",
        r"\headcell{Readout} & \headcell{Foil} & \multicolumn{6}{c}{TriviaQA (337 flips, 572 controls)} & \multicolumn{6}{c}{PopQA (175 flips, 205 controls)} \\",
        r"\cmidrule(lr){3-8}\cmidrule(l){9-14}",
        r"& & $C$ & $F$ & \rosehead{$c$} & \bluehead{$f$} & $E$ & Interval & $C$ & $F$ & \rosehead{$c$} & \bluehead{$f$} & $E$ & Interval \\",
        r"\midrule",
    ]
    results = {
        (r["readout"], r["foil"], r["dataset"]): r
        for r in read(AUDIT / "full_foils.csv")
    }
    assert len(results) == 16
    for view in ("shared", "raw"):
        if view == "raw":
            lines.append(r"\groupline")
        for key, desc in (
            ("top", "First"),
            ("second", "Second"),
            ("nearest", "Closest"),
            ("uniform", "Uniform"),
        ):
            heading = r"\multirow{4}{*}{" + view.title() + "}" if key == "top" else ""
            cells = [heading, desc]
            for ds in ("TriviaQA", "PopQA"):
                r = results[view, key, ds]
                cells.extend(
                    [
                        fmt(r["control_margin"], 2)
                        + (r"$^{\dagger}$" if float(r["control_lower"]) <= 0 else ""),
                        fmt(r["flip_margin"], 2),
                        fmt(r["correct_pct"]),
                        fmt(r["foil_pct"]),
                        fmt(r["excess_pp"], 1, float(r["excess_pp"]) != 0),
                        interval(r["low_pp"], r["high_pp"]),
                    ]
                )
            row(lines, cells)
    save("foils", lines)


def short(name):
    return name.removesuffix("-Instruct")


def joint_table():
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llr|rrrr|rr|rrr@{}}",
        r"\firstline",
        r"\headcell{Dataset} & \headcell{Model} & \headcell{Flips} & \multicolumn{4}{c}{Counts by event} & \multicolumn{2}{c}{Both (\%)} & \multicolumn{3}{c}{Final deficit if both} \\",
        r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(l){10-12}",
        r"& & & $A$ only & $B$ only & Both & Neither & Rate & Interval & Q1 & Median & Q3 \\",
        r"\midrule",
    ]
    items = read(ROOT / "paired_overlap.csv")
    for ds in ("TriviaQA", "PopQA"):
        group = [x for x in items if x["dataset"] == ds]
        if ds == "PopQA":
            lines.append(r"\groupline")
        for j, r in enumerate(group):
            n, a, b, both = map(
                int,
                (r["flips"], r["margin_above_delta"], r["correct_leads"], r["overlap"]),
            )
            label = (
                r"\multirow{" + str(len(group)) + "}{*}{" + ds + "}" if j == 0 else ""
            )
            cells = [
                label,
                short(r["model"]),
                n,
                a - both,
                b - both,
                both,
                n - a - b + both,
                fmt(r["overlap_pct"]),
                interval(r["overlap_low_pct"], r["overlap_high_pct"]),
            ]
            row(
                lines,
                cells + [fmt(r["overlap_deficit_p" + str(q)], 2) for q in (25, 50, 75)],
            )
    save("joint", lines)


def boundary_table():
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l|rrrr|rrrr|rrrr@{}}",
        r"\firstline",
        r"\headcell{Model} & \multicolumn{4}{c}{Prefix} & \multicolumn{4}{c}{Including stop} & \multicolumn{4}{c}{Shortest answer} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}",
        r"& Gain & Loss & Net & $\Delta$F1 & Gain & Loss & Net & $\Delta$F1 & Gain & Loss & Net & $\Delta$F1 \\",
        r"\midrule",
    ]
    data = read(AUDIT / "selectors.csv")
    for j, name in enumerate(dict.fromkeys(r["model"] for r in data)):
        if j in (1, 3):
            lines.append(r"\groupline")
        cells = [short(name)]
        for r in data:
            if r["model"] == name:
                assert int(r["no_stop_pool"]) == 0
                cells.extend(
                    [
                        r["gains"],
                        r["losses"],
                        fmt(r["net"], 0, True),
                        fmt(r["f1_change_points"], 2, True),
                    ]
                )
        row(lines, cells)
    save("boundary", lines)


def switch_table():
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lr|rrr|rrr|rrr|rrr|rr@{}}",
        r"\firstline",
        r"\headcell{Model} & \headcell{Pool} & \multicolumn{3}{c}{Probe} & \multicolumn{3}{c}{Prefix} & \multicolumn{3}{c}{Mixed} & \multicolumn{3}{c}{Switch} & \multicolumn{2}{c}{Settings} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}\cmidrule(l){15-16}",
        r"& & Gain & Loss & Net & Gain & Loss & Net & Gain & Loss & Net & Gain & Loss & \bluehead{Net} & $\lambda$ & $\tau$ \\",
        r"\midrule",
    ]
    data = read(AUDIT / "switch.csv")
    settings = {
        r["model"]: r
        for r in json.loads((AUDIT / "switch_settings.json").read_text())
        if r["pool"] == 37
    }
    for name in list(settings) + [None]:
        if name is None:
            lines.append(r"\groupline")
        for size in [37] if name else [2, 5, 10, 37]:
            label = (
                short(name)
                if name
                else (r"\multirow{4}{*}{All models}" if size == 2 else "")
            )
            cells = [label, "Full" if size == 37 else size]
            for rule in ("probe", "sum", "mix", "switch"):
                rows = [
                    r
                    for r in data
                    if int(r["pool"]) == size
                    and r["rule"] == rule
                    and (not name or name == r["model"])
                ]
                assert len(rows) == (1 if name else 5)
                gain, loss = (sum(int(r[k]) for r in rows) for k in ("gains", "losses"))
                cells.extend([gain, loss, fmt(gain - loss, 0, True)])
            if name:
                cells.extend(
                    [
                        fmt(settings[name]["weight"], 2),
                        fmt(settings[name]["threshold"], 3),
                    ]
                )
            else:
                cells.extend(["--", "--"])
            row(lines, cells)
    save("switch", lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    DEST = parser.parse_args().out
    DEST.mkdir(parents=True, exist_ok=True)
    joint_table()
    boundary_table()
    switch_table()
    foil_table()
