"""Token-independent scoring and deterministic research splits."""

from collections import Counter
import hashlib
import json
import re
import string


SYSTEM_PROMPT = (
    "You answer factual questions. Return only the shortest answer.\n"
    "Do not provide explanations or a list of alternatives."
)
SPLITS = ("discovery", "validation", "confirmation")


def normalize_answer(text):
    """Frozen project grouping rule; preserve existing research split assignments."""
    text = text.lower().replace("_", " ")
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def normalize_trivia_answer(text):
    """Official TriviaQA evaluation normalization: punctuation becomes spaces.

    Source: mandarjoshi90/triviaqa/evaluation/triviaqa_evaluation.py.
    Separate from the already-frozen grouping rule above.
    """
    punctuation = set(string.punctuation + "‘’´`")
    text = "".join(" " if char in punctuation else char for char in text.lower().replace("_", " "))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_metrics(prediction, accepted_answers):
    pred = normalize_trivia_answer(prediction).split()
    em, best_f1 = False, 0.0
    for answer in accepted_answers:
        gold = normalize_trivia_answer(answer).split()
        em |= pred == gold
        common = sum((Counter(pred) & Counter(gold)).values())
        f1 = 2 * common / (len(pred) + len(gold)) if pred or gold else 1.0
        best_f1 = max(best_f1, f1)
    return {"em": int(em), "f1": best_f1}


def stable_hash(namespace, value, seed=20261030):
    payload = json.dumps([seed, namespace, value], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def split_for_group(group, seed=20261030):
    bucket = int(stable_hash("split", group, seed)[:16], 16) % 10000
    return "discovery" if bucket < 6000 else "validation" if bucket < 8000 else "confirmation"


def freeze_trivia_rows(rows, seed=20261030):
    """Deduplicate, group by canonical string, then remove earlier alias conflicts.

    Operates on the complete source validation set before taking sample limits.
    Nothing in this function depends on model outputs.
    """
    grouped = {split: [] for split in SPLITS}
    removed, seen_ids, seen_questions = [], set(), set()
    for row in sorted(rows, key=lambda row: (row["question_id"], row["question"])):
        qid = row["question_id"]
        question = " ".join(row["question"].lower().split())
        canonical = row["answer"]["value"]
        group = normalize_answer(canonical)
        reason = (
            "duplicate_id" if qid in seen_ids else
            "duplicate_question" if question in seen_questions else
            "empty_canonical" if not group else None
        )
        if reason:
            removed.append({"question_id": qid, "reason": reason})
            continue
        seen_ids.add(qid)
        seen_questions.add(question)
        aliases = list(dict.fromkeys([canonical, *row["answer"].get("aliases", [])]))
        aliases += [a for a in row["answer"].get("normalized_aliases", []) if a not in aliases]
        split = split_for_group(group, seed)
        grouped[split].append({
            "question_id": qid, "question": row["question"], "canonical_answer": canonical,
            "accepted_answers": aliases, "group_id": group, "split": split,
            "dataset": "mandarjoshi/trivia_qa", "fixture_only": False,
        })
    blocked = set()
    retained = {}
    for split in reversed(SPLITS):
        kept, split_aliases = [], set()
        for row in grouped[split]:
            aliases = {normalize_answer(a) for a in row["accepted_answers"]} - {""}
            if aliases & blocked:
                removed.append({"question_id": row["question_id"], "reason": "higher_split_alias_overlap", "split": split})
            else:
                kept.append(row)
                split_aliases |= aliases
        blocked |= split_aliases
        retained[split] = sorted(kept, key=lambda row: stable_hash("order", row["question_id"], seed))
    return retained, removed


def likelihood_summary(logprobs):
    if not logprobs:
        return {"scorable": False, "ll_sum": None, "ll_mean": None,
                "suffix_ll_mean": None, "suffix_length": 0}
    return {"scorable": True, "ll_sum": sum(logprobs), "ll_mean": sum(logprobs) / len(logprobs),
            "suffix_ll_mean": sum(logprobs[1:]) / (len(logprobs) - 1) if len(logprobs) > 1 else None,
            "suffix_length": max(0, len(logprobs) - 1)}


def select_d0_indices(audit, limit=24):
    """Choose token boundaries, repeated answers, and diverse cues before inference."""
    eligible = [i for i, row in enumerate(audit) if row["prefix_stable"]
                and row["canonical_token_ids"] and row["prompt_length"] <= 1024]
    if not eligible:
        return []
    selected = []

    def add(index):
        if index not in selected and len(selected) < limit:
            selected.append(index)

    add(min(eligible, key=lambda i: len(audit[i]["canonical_token_ids"])))
    add(max(eligible, key=lambda i: len(audit[i]["canonical_token_ids"])))
    groups = {}
    for index in eligible:
        groups.setdefault(audit[index]["group_id"], []).append(index)
    duplicate = next((indices for indices in groups.values() if len(indices) > 1), [])
    for index in duplicate[:2]:
        add(index)
    seen_cues = {audit[i]["canonical_token_ids"][0] for i in selected}
    for index in eligible:
        cue = audit[index]["canonical_token_ids"][0]
        if cue not in seen_cues:
            add(index)
            seen_cues.add(cue)
    for index in eligible:
        add(index)
    return selected


def select_candidate(candidates, metric="ll_mean"):
    """Exclude empty answers; the entire suffix selector falls back if necessary."""
    scorable = [c for c in candidates if c["scorable"]]
    if not scorable:
        return 0, False
    fallback = metric == "suffix_ll_mean" and any(c["suffix_length"] == 0 for c in scorable)
    field = "ll_mean" if fallback else metric
    winner = max(scorable, key=lambda c: c[field])
    return next(i for i, c in enumerate(candidates) if c is winner), fallback
