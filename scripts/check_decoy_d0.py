"""Validate the frozen PopQA prompts on 24 discovery questions before readout runs."""

import argparse
import json
from pathlib import Path

import torch

from trace_qa.d0 import check_batch, check_case
from trace_qa.protocol import SYSTEM_PROMPT
from trace_qa.runtime import LocalRunner


class ChatRunner(LocalRunner):
    def prompt(self, question):
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        return text, self.tokenizer.encode(text, add_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with open("data/flip_supp/popqa_discovery.jsonl") as f:
        rows = [json.loads(next(f)) for _ in range(24)]
    runner = ChatRunner.load(args.model, device="cuda:0", dtype=torch.float32)
    # Transformers 4.57 may reapply sampling defaults from the checkpoint.
    runner.model.generation_config.do_sample = False
    results = [check_case(runner, r, budget=3, logprob_tolerance=0.01, logit_tolerance=0.01)
               for r in rows]
    batch = check_batch(runner, rows, tolerance=0.01)
    failed = [r["question_id"] for r in results if not r["passed"]]
    passed = batch["passed"] and not failed
    args.out.mkdir(exist_ok=True, parents=True)
    summary = dict(model=args.model.name, dtype="float32", passed=passed, n=len(rows),
                   failed=failed, batch=batch, checks=[dict(id=x["question_id"], checks=x["checks"])
                                                       for x in results])
    (args.out / "d0.json").write_text(json.dumps(summary, indent=2))
    print(args.model.name, "D0", passed, "failed", failed, "batch", batch["passed"], flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
