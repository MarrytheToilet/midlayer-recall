"""Paired PopQA hard-decoy evaluation. All layer numbers are one-based."""

import csv
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf8") as f:
        yield from map(json.loads, f)


def raw_records(cfg):
    path = Path("data/popqa/test.tsv")
    if sha(path) != cfg["source_sha256"]:
        raise ValueError("Unexpected PopQA data revision")
    with path.open(encoding="utf8") as f:
        rows = []
        for row in csv.DictReader(f, delimiter="\t"):
            answers = [a for a in json.loads(row["possible_answers"]) if a.strip()]
            if answers:
                rows.append(dict(question_id=row["id"], question=row["question"],
                                 accepted_answers=answers, relation=row["prop"]))
    random.Random(cfg["raw_split_seed"]).shuffle(rows)
    if len({x["question_id"] for x in rows}) != len(rows):
        raise ValueError("Row IDs must be unique")
    return rows


def three_shot(rows, cfg):
    examples, seen = [], set()
    for r in rows[cfg["n_eval"] + cfg["n_fit"]:]:
        answer = r["accepted_answers"][0]
        if len(answer) <= 30 and len(answer.split()) <= 3 and r["relation"] not in seen:
            examples.append(r)
            seen.add(r["relation"])
            if len(examples) == 3:
                break
    assert len(examples) == 3
    prefix = cfg["raw_prompt"] + "\n" + "".join(
        f"Question: {q['question']}\nAnswer: {q['accepted_answers'][0]}\n\n" for q in examples)
    return prefix, [q["question_id"] for q in examples]


def norm(s):
    s = "".join(ch if ch.isalnum() else " " for ch in s.lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def matches(text, answers):
    text = " " + norm(text) + " "
    return any(len(a) >= 2 and (" " + a + " ") in text for a in map(norm, answers))


def layers(depth, band):
    return [i for i in range(1, depth) if band[0] <= i / depth <= band[1]]


def relation_bank(rows, first_id):
    bank = defaultdict(set)
    for row in rows:
        canonical = row.get("canonical_answer") or row["accepted_answers"][0]
        bank[row["relation"]].add(first_id(canonical))
    return bank


def uniform_pass(wins, total, k):
    """Exact pass probability for a draw of k distinct IDs, without replacement."""
    if k < 1 or total < k or not 0 <= wins <= total:
        raise ValueError((wins, total, k))
    return math.comb(wins, k) / math.comb(total, k)


def draw_indices(size, seed, qid, arm):
    # Sampling does not use a rank, the correct score or a model-dependent RNG state.
    rng = random.Random(f"{seed}:{qid}:{arm}")
    return rng.sample(range(size), min(8, size))


def contrast(x, y):
    """Pass rates, discordance under independent draws, and two within-bank baselines."""
    x, y = np.asarray(x), np.asarray(y)
    return np.stack([x, y, x - y, x * (1 - y), (1 - x) * y,
                     x * (1 - y) + (1 - x) * y, 2 * x * (1 - x), 2 * y * (1 - y)], axis=-1)
