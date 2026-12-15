"""Freeze question sets for the supplementary flip studies (configs/flip_supp_protocol_20261203.json).

TriviaQA probe-training questions: discovery_all rows 500..2499 (never used by the flip study;
the frozen split rule already removed answer-alias overlap with validation/confirmation).
PopQA replication: seeded uniform samples of 500/500/1000 rows of the frozen_v2 subject-hash splits, with Wikipedia
page views (s_pop, o_pop) joined from the source TSV. Selection uses no model outputs.
"""

import csv
import json
import random
from pathlib import Path

from trace_qa.io import file_sha256

OUT = Path("data/flip_supp")
SEED = 20261203


def read(path):
    return [json.loads(line) for line in open(path)]


def write(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trivia = read("data/triviaqa/discovery_all.jsonl")[500:2500]
    write(OUT / "triviaqa_probe_train.jsonl", trivia)
    pops = {}
    with open("data/popqa/test.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pops[row["id"]] = (int(row["s_pop"]), int(row["o_pop"]))
    counts = {}
    for split, n in (("discovery", 500), ("validation", 500), ("confirmation", 1000)):
        rows = read(f"data/popqa/frozen_v2/{split}_questions.jsonl")
        # Source files are grouped by relation, so take a seeded uniform sample instead of a prefix.
        random.Random(SEED).shuffle(rows)
        rows = rows[:n]
        keep = []
        for row in rows:
            ids = row["source_row_ids"]
            row = {k: row[k] for k in ("question_id", "question", "relation", "canonical_answer", "accepted_answers")}
            # Merged duplicate rows share the subject; take the maximum page view over source rows.
            row["s_pop"] = max(pops[i][0] for i in ids)
            row["o_pop"] = max(pops[i][1] for i in ids)
            keep.append(row)
        write(OUT / f"popqa_{split}.jsonl", keep)
        counts[f"popqa_{split}"] = len(keep)
    counts["triviaqa_probe_train"] = len(trivia)
    manifest = {"counts": counts, "selection_uses_model_outputs": False,
                "sources": {"triviaqa_probe_train": "data/triviaqa/discovery_all.jsonl[500:2500]",
                            "popqa": f"data/popqa/frozen_v2/<split>_questions.jsonl, Random({SEED}).shuffle, first n; test.tsv page views"},
                "files_sha256": {p.name: file_sha256(p) for p in sorted(OUT.glob("*.jsonl"))}}
    json.dump(manifest, open(OUT / "manifest.json", "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
