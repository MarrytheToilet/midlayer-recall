"""Compact paper tables for first-token interventions and held-out answer scores."""

import json
from pathlib import Path

import numpy as np


def edit_label(key, rows):
    """A shared row label for each group of three subtraction strengths."""
    if key == "mean_center_late_mlp":
        return "Center", "--"
    method, scale = key.rsplit("_", 1)
    label = {"layer_contrast": "Contrast", "prior": "Prior"}[method]
    if float(scale) == .25:
        rows.append(r"\groupline")
        return rf"\multirow{{3}}{{*}}{{{label}}}", scale
    return "", f"{float(scale):g}"


def score_contest(scores, correct, rival):
    """Compare the best correct candidate with one rival and all wrong candidates."""
    if not correct.any() or correct[rival]:
        raise ValueError("A contest needs a correct answer and an incorrect rival")
    best = np.max(scores[correct])
    wrong = np.max(scores[~correct])
    if best == wrong or not np.isfinite(scores).all():
        raise ValueError("Review tied or missing top scores before reporting strict wins")
    return int(best > scores[rival]), int(best > wrong)


def probe_contests(result, archive):
    """Match probe candidate indices to question IDs and verify full-pool wins."""
    path = Path(result["run"])
    with np.load(archive) as z:
        meta, scores = z["s1_meta"], z["s1"]
    if len(meta) != len(scores) or np.any(np.diff(meta[:, 0]) < 0):
        raise ValueError("Unexpected probe archive order")
    groups = {"flip": [], "control": []}
    qi = 0
    for split in result["split"].split(","):
        with (path / f"trace_{split}.jsonl").open() as fh:
            traces = {q["question_id"]: q for q in map(json.loads, fh)}
        with (path / f"pools_{split}.jsonl").open() as fh:
            for record in map(json.loads, fh):
                start, stop = np.searchsorted(meta[:, 0], [qi, qi + 1])
                qi += 1
                row = traces.get(record["question_id"])
                if row is None:
                    continue
                group = row["group"]
                ids = meta[start:stop, 1]
                labels = meta[start:stop, 2].astype(bool)
                pool = record["candidates"]
                expected = [i for i, c in enumerate(pool) if c["scorable"] and c["answer_token_ids"]]
                if ids.tolist() != expected or labels.tolist() != [bool(pool[i]["em"]) for i in ids]:
                    raise ValueError(f"Pool and stored probe scores differ on {row['question_id']}")
                token = row["winner" if group == "flip" else "foil"]
                rival, = [j for j, i in enumerate(ids) if pool[i]["answer_token_ids"][0] == token]
                groups[group].append(score_contest(scores[start:stop], labels, rival))
    with (Path(archive).parent / "probe_results.json").open() as src:
        reference = json.load(src)["S1"]
    counts = {}
    for group, wins in groups.items():
        n = len(wins)
        pair, all_wrong = np.sum(wins, axis=0)
        recorded = (reference["flip_gained"] if group == "flip" else n - reference["control_lost"])
        if all_wrong != recorded or n != result[f"n_{group}"]:
            raise ValueError("Full-pool accuracy disagrees with the held-out probe report")
        counts[group] = [int(pair), int(all_wrong), int(n)]
    return counts


def write_table(destination, rows):
    Path(destination).write_text("\n".join(rows + [r"\lastline", r"\end{tabular*}"]) + "\n")


def supplemental_tables(results, supp, out):
    files = {name: Path(data["dir"]) / "probe_test_scores.npz" for name, data in supp.items()}
    if not results or not all(r["model"] in files and files[r["model"]].exists() for r in results):
        return
    contest = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l|rrr|rrr@{}}",
        r"\firstline",
        r"\headcell{Model} & \multicolumn{3}{c}{Flips} & \multicolumn{3}{c}{Controls} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"& Base & All & Lost & Foil & All & Lost \\",
        r"\midrule",
    ]
    names = [r["model"].removesuffix("-Instruct") for r in results]
    groups = ("flip", "control")
    data = [probe_contests(r, files[r["model"]]) for r in results]
    totals = {g: np.sum([row[g] for row in data], axis=0) for g in groups}
    for name, rates in zip([*names, "All"], [*data, totals]):
        row = [name]
        if name == "All":
            contest.append(r"\midrule")
        elif name in ("Llama-3.2-3B", "Qwen3-4B") and len(contest) > 6:
            contest.append(r"\groupline")
        for group in groups:
            one, all_wrong, n = rates[group]
            row.extend(f"{100 * number / n:.1f}" for number in (one, all_wrong))
            row.append(str(one - all_wrong))
        contest.append(" & ".join(row) + r" \\")
    write_table(out / "flip_contest.tex", contest)
