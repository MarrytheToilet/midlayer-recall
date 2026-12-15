"""Information-addition probe: does supplying the supporting premise rescue first-divergence flips?

Complements the DoLa probe. DoLa changes the decision rule over a fixed distribution; this changes
the evidence available to the model and leaves decoding untouched (plain greedy). Every item is run
under three prompts built from the same question so the comparisons are paired:

  none           the original question (must reproduce the frozen pool prompts bit for bit)
  premise_true   the question's own relation stated with its correct object
  premise_other  the same relation stated with another question's object

The premise is an oracle upper bound: it stands in for a retriever that returned the supporting fact.
It is not a retrieval system, and the manuscript labels it as such.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from trace_qa.flip import Model, select_item
from trace_qa.protocol import SYSTEM_PROMPT, answer_metrics

TEMPLATE = "The {relation} of {subject} is {answer}."
SPECIAL = {"capital of": "{subject} is the capital of {answer}."}
# Dataset-independent form (Q/A exemplar). Used to compare a suppressed cohort with a weak cohort on
# the same model, since a relation triple only exists for PopQA.
QA = "Q: {question}\nA: {answer}"
# The Llama 3.x template writes the wall-clock date into the system turn, so a prompt rebuilt on a
# later day is not the frozen prompt. Pin it to the value the pools were built with.
DATE = re.compile(r"(Today Date:\s*)(\d{1,2} \w{3} \d{4})")


def read(path):
    return [json.loads(line) for line in open(path)]


def build(model, question, frozen_text):
    text = model.tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    now, then = DATE.search(text), DATE.search(frozen_text)
    if now and then:
        text = text[:now.start(2)] + then.group(2) + text[now.end(2):]
    return model.tokenizer.encode(text, add_special_tokens=False)


def premise(item, answer, question, style):
    if style == "qa":
        return QA.format(question=question, answer=answer)
    relation = item["relation"]
    text = SPECIAL.get(relation) or TEMPLATE
    return text.format(relation=relation, subject=item["subject"], answer=answer)


def margin(model, ids, correct, foil):
    """Log-probability the correct first token holds over the foil first token, at the answer slot."""
    logits = model.model(torch.tensor([ids], device=model.device)).logits[0, -1].float()
    logprobs = logits.log_softmax(-1)
    return float(logprobs[correct] - logprobs[foil])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test", required=True, help="decoder-probe run dir with the pool files")
    parser.add_argument("--items", default="data/popqa/rag_items.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--template", choices=("relation", "qa"), default="relation")
    args = parser.parse_args()
    items = {r["question_id"]: r for r in read(args.items)}
    records = []
    for split in ("validation", "confirmation"):
        path = Path(args.test) / f"pools_{split}.jsonl"
        if path.exists():
            records += read(path)
    records = [r for r in records if r["question_id"] in items]
    records.sort(key=lambda r: r["question_id"])
    if args.limit:
        records = records[:args.limit]
    model = Model(args.model, torch.float32)
    eos = sorted(model.eos)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "evidence_generations.jsonl"
    done = {(r["question_id"], r["setting"]) for r in read(target)} if target.exists() else set()
    mismatch = 0
    with open(target, "a") as f:
        for index, record in enumerate(records, 1):
            item, _ = select_item(record)
            if item is None:
                continue
            meta = items[record["question_id"]]
            frozen_text = model.tokenizer.decode(record["prompt_token_ids"])
            prompts = {"none": record["question"]}
            for name, answer in (("premise_true", meta["canonical_answer"]),
                                 ("premise_other", meta["other_answer"])):
                prompts[name] = f"{premise(meta, answer, record['question'], args.template)}\n\n{record['question']}"
            for setting, question in prompts.items():
                ids = build(model, question, frozen_text)
                if setting == "none" and ids != record["prompt_token_ids"]:
                    mismatch += 1
                    continue
                if (record["question_id"], setting) in done:
                    continue
                ids_t = torch.tensor([ids], device=model.device)
                with torch.inference_mode():
                    seq = model.model.generate(
                        ids_t, attention_mask=torch.ones_like(ids_t), max_new_tokens=args.max_new_tokens,
                        do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                        repetition_penalty=1.0, pad_token_id=eos[0], eos_token_id=eos)
                    score = margin(model, ids, item["correct"], item["foil"])
                tokens = [int(t) for t in seq[0, ids_t.shape[1]:]]
                tokens = tokens[:next((i for i, t in enumerate(tokens) if t in model.eos), len(tokens))]
                text = model.tokenizer.decode(tokens, skip_special_tokens=True)
                f.write(json.dumps({"question_id": record["question_id"], "setting": setting,
                                    "group": item["group"], "margin": score, "tokens": tokens, "text": text,
                                    **answer_metrics(text, record["accepted_answers"])}) + "\n")
                f.flush()
            if index % 50 == 0:
                print(f"evidence {index}/{len(records)} prompt_mismatch={mismatch}", flush=True)
    print(f"done prompt_mismatch={mismatch}", flush=True)


if __name__ == "__main__":
    main()
