"""Build dataset-independent evidence cohorts so the same premise format can be run on both datasets.

The relation-based premise of ``prepare_rag_evidence.py`` only exists for PopQA, where the subject
and relation are known. To compare a *suppressed* cohort with a *weak* cohort on the same model with
the same manipulation, the premise has to be expressible without a relation triple, so this script
emits a single surface form for both datasets:

    Q: {question}
    A: {answer}

    {question}

``other_answer`` is a different question's gold answer matched on surface shape (year / number /
capitalised-span length) so the contrast condition is not separable from the true condition by
answer type alone.

Cohorts are restricted to the questions the frozen pools select, so every run is paired with a
``none`` condition that reproduces the frozen prompt bit for bit.
"""

import argparse
import collections
import json
import re
from pathlib import Path

from trace_qa.flip import select_item
from trace_qa.protocol import normalize_trivia_answer


def read(path):
    return [json.loads(line) for line in open(path)]


def shape(answer):
    """Coarse surface type of an answer, used to match the contrast answer."""
    tokens = answer.split()
    if not tokens:
        return ("empty", 0)
    if all(re.fullmatch(r"\d{3,4}", t) for t in tokens):
        return ("year", len(tokens))
    if all(re.fullmatch(r"[\d.,%+-]+", t) for t in tokens):
        return ("number", len(tokens))
    return ("word", min(len(tokens), 4))


def paired_other(rows, key="canonical_answer"):
    """Give every row another row's answer of the same shape, never its own."""
    by_shape = collections.defaultdict(list)
    for row in rows:
        by_shape[shape(row[key])].append(row)
    out = {}
    for group in by_shape.values():
        for index, row in enumerate(group):
            own = {normalize_trivia_answer(a) for a in row["possible_answers"]}
            for step in range(1, len(group)):
                other = group[(index + step) % len(group)][key]
                if normalize_trivia_answer(other) not in own:
                    out[row["question_id"]] = other
                    break
            else:
                out[row["question_id"]] = None
    return out


def popqa(items_path):
    rows = []
    for r in read(items_path):
        rows.append({
            "question_id": r["question_id"],
            "question": r["question"],
            "canonical_answer": r["canonical_answer"],
            "possible_answers": r["possible_answers"],
        })
    return rows


def triviaqa(pool_dir):
    seen, rows = set(), []
    for split in ("validation", "confirmation"):
        path = Path(pool_dir) / f"pools_{split}.jsonl"
        if not path.exists():
            continue
        for record in read(path):
            if record["question_id"] in seen:
                continue
            item, _ = select_item(record)
            if item is None:
                continue
            seen.add(record["question_id"])
            rows.append({
                "question_id": record["question_id"],
                "question": record["question"],
                "canonical_answer": record["accepted_answers"][0],
                "possible_answers": record["accepted_answers"],
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--popqa-items", default="data/popqa/rag_items.jsonl")
    parser.add_argument("--triviaqa-pool", action="append", default=None)
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    jobs = [("popqa", popqa(args.popqa_items))]
    for pool in args.triviaqa_pool or []:
        jobs.append((f"triviaqa_{Path(pool).name}", triviaqa(pool)))

    for name, rows in jobs:
        others = paired_other(rows)
        for row in rows:
            row["other_answer"] = others[row["question_id"]]
        kept = [r for r in rows if r["other_answer"]]
        target = Path(args.out_dir) / name / "generic_items.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w") as f:
            for row in kept:
                f.write(json.dumps(row) + "\n")
        print(f"{name}: {len(kept)}/{len(rows)} items -> {target}")
        spread = collections.Counter(shape(r["canonical_answer"])[0] for r in kept)
        print(f"  answer shapes {dict(spread)}")


if __name__ == "__main__":
    main()
