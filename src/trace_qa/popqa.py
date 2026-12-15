"""Output-independent natural-pair construction for the E2 feasibility inventory."""

from collections import Counter, defaultdict
from trace_qa.protocol import normalize_trivia_answer, stable_hash


def compatible(left, right):
    return (left["subj_id"] != right["subj_id"] and left["prop_id"] == right["prop_id"]
            and left["obj_id"] != right["obj_id"]
            and not set(left.get("all_obj_ids", [left["obj_id"]])) & set(right.get("all_obj_ids", [right["obj_id"]]))
            and not set(left["normalized_answers"]) & set(right["normalized_answers"])
            and left["cue_token_id"] == right["cue_token_id"]
            and len(left["prompt_token_ids"]) == len(right["prompt_token_ids"]))


def contains_own_answer(question, answers):
    text = " " + normalize_trivia_answer(question) + " "
    return any(" " + answer + " " in text for answer in answers if answer)


def natural_pairs(rows, seed=20261030, target=64):
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["prop_id"], row["cue_token_id"], len(row["prompt_token_ids"]))].append(row)
    pairs = []
    for key, members in sorted(buckets.items()):
        members = sorted(members, key=lambda r: stable_hash("popqa_member", r["question_id"], seed))
        edges = [(stable_hash("popqa_pair", sorted([a["question_id"], b["question_id"]]), seed), a, b)
                 for index, a in enumerate(members) for b in members[index+1:] if compatible(a, b)]
        used = set()
        for digest, left, right in sorted(edges, key=lambda item: item[0]):
            ids = {left["question_id"], right["question_id"]}
            if used & ids:
                continue
            used |= ids
            pairs.append({"pair_id": digest[:20], "left_id": left["question_id"], "right_id": right["question_id"],
                          "cue_token_id": left["cue_token_id"], "prop_id": left["prop_id"],
                          "prompt_length": len(left["prompt_token_ids"])})
    pairs.sort(key=lambda p: stable_hash("popqa_pair_order", p["pair_id"], seed))
    by_cue = defaultdict(list)
    for pair in pairs:
        by_cue[pair["cue_token_id"]].append(pair)
    # Prefer relation variety within each cue without consulting model results.
    for cue, items in by_cue.items():
        relations = defaultdict(list)
        for pair in items:
            relations[pair["prop_id"]].append(pair)
        mixed = []
        while any(relations.values()):
            for prop in sorted(relations):
                if relations[prop]:
                    mixed.append(relations[prop].pop(0))
        by_cue[cue] = mixed
    cap = max(1, int(target * .2))
    chosen, counts = [], Counter()
    while len(chosen) < target:
        before = len(chosen)
        for cue in sorted(by_cue, key=lambda c: stable_hash("popqa_cue_order", c, seed)):
            if by_cue[cue] and counts[cue] < cap:
                chosen.append(by_cue[cue].pop(0))
                counts[cue] += 1
                if len(chosen) == target:
                    break
        if len(chosen) == before:
            break
    concentration = max(counts.values()) / len(chosen) if chosen else None
    return {"all_pairs": pairs, "selected": chosen,
            "summary": {"strict_disjoint_pairs": len(pairs), "selected_pairs": len(chosen),
                        "selected_cue_counts": dict(counts), "max_cue_fraction": concentration,
                        "twenty_percent_cap_satisfied": concentration is not None and concentration <= .2,
                        "per_cue_target_cap": cap, "target": target,
                        "selected_relation_counts": dict(Counter(p["prop_id"] for p in chosen)),
                        "matching": "Deterministic hash-order greedy disjoint matching; counts are feasible counts, not maximum-matching guarantees"}}
