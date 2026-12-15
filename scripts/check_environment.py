"""Read-only environment/model/tokenizer inventory; never load model weights."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformers import AutoTokenizer

from trace_qa.io import read_jsonl, write_json
from trace_qa.protocol import SYSTEM_PROMPT
from trace_qa.safety import environment, model_inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(Path.home() / "models" / "Qwen2.5-7B-Instruct"))
    parser.add_argument("--data", default="tests/fixtures/d0_questions.jsonl")
    parser.add_argument("--output", default="outputs/preflight.json")
    args = parser.parse_args()
    result = {"environment": environment(), "model": model_inventory(args.model)}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    audit = []
    for row in read_jsonl(args.data):
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        joint = tokenizer.encode(prompt + row["canonical_answer"], add_special_tokens=False)
        stable = joint[:len(ids)] == ids
        suffix = joint[len(ids):] if stable else []
        audit.append({"question_id": row["question_id"], "fixture_only": row.get("fixture_only", False),
                      "prompt_length": len(ids), "prefix_stable": stable,
                      "canonical_token_ids": suffix, "cue_token_id": suffix[0] if suffix else None,
                      "single_token_answer": len(suffix) == 1, "over_prompt_limit": len(ids) > 1024})
    result["tokenizer_audit"] = audit
    result["cuda_run_ready"] = result["environment"]["cuda_available"]
    write_json(args.output, result)
    print(json.dumps({"output": args.output, "cuda_run_ready": result["cuda_run_ready"],
                      "model": args.model, "weight_gib": result["model"]["weight_bytes"] / 1024**3,
                      "questions": len(audit), "prefix_mismatches": sum(not r["prefix_stable"] for r in audit)}, indent=2))


if __name__ == "__main__":
    main()
