"""Freeze official PopQA subject splits and inspect strict same-cue natural pairs (CPU only)."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transformers import AutoTokenizer
from trace_qa.io import file_sha256, write_json, write_jsonl
from trace_qa.popqa import contains_own_answer, natural_pairs
from trace_qa.protocol import SYSTEM_PROMPT, SPLITS, normalize_trivia_answer, split_for_group

REVISION = "098765c79ea10a2cb19c828324e33281b8336ec0"
SOURCE_SHA256 = "9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(Path.home() / "models" / "Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--output", type=Path, default=Path("data/popqa/frozen_v2"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Frozen output exists; do not overwrite it")
    source = Path("data/popqa/test.tsv")
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        url = f"https://huggingface.co/datasets/akariasai/PopQA/resolve/{REVISION}/test.tsv"
        with urllib.request.urlopen(url, timeout=60) as response, source.open("wb") as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
    if file_sha256(source) != SOURCE_SHA256:
        parser.error("PopQA TSV does not match the pinned upstream source content")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows, removed = [], []
    with source.open() as stream:
        raw_rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len({r["id"] for r in raw_rows}) == len(raw_rows), "Duplicate raw IDs need an explicit resolution"
    groups = defaultdict(list)
    for raw in raw_rows:
        groups[" ".join(raw["question"].casefold().split())].append(raw)
    merged_sources = []
    ambiguous_groups = 0
    for key, members in sorted(groups.items()):
        if len({(r["subj_id"], r["prop_id"]) for r in members}) > 1:
            ambiguous_groups += 1
            removed.extend({"question_id": r["id"], "reason": "ambiguous_subject_or_relation_surface_question"} for r in members)
            continue
        ordered = sorted(members, key=lambda r: r["id"])
        raw = {**ordered[0], "source_row_ids": [r["id"] for r in ordered],
               "all_obj_ids": sorted({r["obj_id"] for r in ordered}),
               "merged_answers": list(dict.fromkeys(a for r in ordered for a in [r["obj"], *json.loads(r["possible_answers"])]))}
        merged_sources.append(raw)
    for raw in merged_sources:
        qid, question = raw["id"], raw["question"]
        answers = raw["merged_answers"]
        normalized = sorted({normalize_trivia_answer(a) for a in answers} - {""})
        text = tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                              {"role": "user", "content": question}],
                                             tokenize=False, add_generation_prompt=True)
        prompt = tokenizer.encode(text, add_special_tokens=False)
        combined = tokenizer.encode(text + raw["obj"], add_special_tokens=False)
        stable = combined[:len(prompt)] == prompt
        answer = combined[len(prompt):] if stable else []
        reasons = []
        if not stable: reasons.append("unstable_token_prefix")
        if len(answer) < 2: reasons.append("canonical_under_two_tokens")
        if len(prompt) > 1024: reasons.append("prompt_over_budget")
        if contains_own_answer(question, normalized): reasons.append("question_contains_own_answer")
        row = {"question_id": qid, "question": question, "subj_id": raw["subj_id"],
               "prop_id": raw["prop_id"], "obj_id": raw["obj_id"], "relation": raw["prop"],
               "all_obj_ids": raw["all_obj_ids"], "source_row_ids": raw["source_row_ids"],
               "canonical_answer": raw["obj"], "accepted_answers": answers, "normalized_answers": normalized,
               "split": split_for_group("popqa_subject:" + raw["subj_id"]),
               "prompt_token_ids": prompt, "answer_token_ids": answer, "cue_token_id": answer[0] if answer else None,
               "pair_eligible": not reasons, "ineligibility_reasons": reasons}
        rows.append(row)
    args.output.mkdir(parents=True)
    subjects = {s: {r["subj_id"] for r in rows if r["split"] == s} for s in SPLITS}
    assert all(not subjects[a] & subjects[b] for index, a in enumerate(SPLITS) for b in SPLITS[index+1:])
    summary = {}
    known_objects = {r["obj_id"] for r in rows if r["split"] != "confirmation"}
    lookup = {r["question_id"]: r for r in rows}
    for split in SPLITS:
        members = [r for r in rows if r["split"] == split]
        eligible = [r for r in members if r["pair_eligible"]]
        pairs = natural_pairs(eligible)
        write_jsonl(args.output / f"{split}_questions.jsonl", members)
        write_jsonl(args.output / f"{split}_all_pairs.jsonl", pairs["all_pairs"])
        write_jsonl(args.output / f"{split}_pairs.jsonl", pairs["selected"])
        summary[split] = {**pairs["summary"], "questions": len(members), "subjects": len(subjects[split]),
                          "eligible_questions": len(eligible),
                          "ineligibility_counts": dict(Counter(reason for r in members for reason in r["ineligibility_reasons"]))}
        if split == "confirmation":
            summary[split]["selected_both_objects_unseen_in_earlier_splits"] = sum(
                lookup[p["left_id"]]["obj_id"] not in known_objects and lookup[p["right_id"]]["obj_id"] not in known_objects
                for p in pairs["selected"])
    write_jsonl(args.output / "removed.jsonl", removed)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "dataset": "akariasai/PopQA",
                "revision": REVISION, "source_sha256": file_sha256(source), "source_rows": len(raw_rows),
                "retained_rows": len(rows), "removed_rows": len(removed), "seed": 20261030,
                "data_version": 2, "ambiguous_question_groups_removed": ambiguous_groups,
                "merged_duplicate_rows": sum(len(r["source_row_ids"]) - 1 for r in rows),
                "duplicate_policy": "Remove every row of surface questions with multiple subject/relation keys; merge all answers and object IDs for repeated questions with the same subject/relation. Canonical from lexically smallest raw ID.",
                "model_outputs_used": False, "split_rule": "60/20/20 fixed hash on popqa_subject:<subj_id>",
                "tokenizer": args.model, "tokenizer_sha256": {p.name: file_sha256(p) for p in Path(args.model).iterdir()
                    if p.name in ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")},
                "code_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in
                    (Path(__file__), ROOT / "src/trace_qa/popqa.py", ROOT / "src/trace_qa/protocol.py")},
                "summary": summary,
                "files_sha256": {p.name: file_sha256(p) for p in args.output.glob("*.jsonl")}}
    write_json(args.output / "manifest.json", manifest)
    for name in manifest["code_sha256"]:
        target = args.output / "source_snapshot" / name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
