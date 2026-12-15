"""Freeze the retrieval-augmentation cohort: one row per question in the decoder-probe subsample.

The evidence source is the Wikipedia lead of the question's *subject* page, which is the page a
retrieval system would return for these questions and is fixed before any generation is run.
"""

import argparse
import csv
import json
from pathlib import Path

from trace_qa.io import write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", required=True)
    parser.add_argument("--table", default="data/popqa/test.tsv")
    parser.add_argument("--items", default="data/popqa/rag_items.jsonl")
    parser.add_argument("--titles", default="data/popqa/rag_titles.jsonl")
    args = parser.parse_args()
    ids = Path(args.ids).read_text().split()
    with open(args.table) as stream:
        rows = {row["id"]: row for row in csv.DictReader(stream, delimiter="\t")}
    items, seen = [], set()
    for question_id in ids:
        row = rows[question_id]
        title = row["s_wiki_title"].strip()
        items.append({"question_id": question_id, "question": row["question"], "relation": row["prop"],
                      "subject": row["subj"], "subject_title": title,
                      "answer_title": row["o_wiki_title"].strip(),
                      "canonical_answer": row["obj"], "possible_answers": row["possible_answers"],
                      "s_pop": int(row["s_pop"]), "o_pop": int(row["o_pop"])})
        if title:
            seen.add(title)
    # Matched contrast answer: the next question's object within the same relation, cyclically. It is a
    # real entity for the relation, so the premise stays grammatical and equally specific.
    by_relation = {}
    for item in sorted(items, key=lambda r: r["question_id"]):
        by_relation.setdefault(item["relation"], []).append(item)
    for group in by_relation.values():
        for index, item in enumerate(group):
            item["other_answer"] = next(
                candidate["canonical_answer"] for offset in range(1, len(group))
                for candidate in [group[(index + offset) % len(group)]]
                if candidate["canonical_answer"] != item["canonical_answer"]
                and candidate["subject"] != item["subject"])
    write_jsonl(Path(args.items), items)
    write_jsonl(Path(args.titles), [{"title": title} for title in sorted(seen)])
    missing = sum(1 for item in items if not item["subject_title"])
    print(json.dumps({"items": len(items), "titles": len(seen), "missing_subject_title": missing}, indent=2))


if __name__ == "__main__":
    main()
