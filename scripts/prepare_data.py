"""Freeze TriviaQA research splits before any model-output inspection."""

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trace_qa.io import file_sha256, read_jsonl, write_json, write_jsonl
from trace_qa.protocol import SYSTEM_PROMPT, freeze_trivia_rows, select_d0_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Complete original validation set in Hugging Face row JSONL format")
    source.add_argument("--download", action="store_true")
    parser.add_argument("--revision", help="Known upstream revision, or resolve the current revision before downloading")
    parser.add_argument("--output", default="data/triviaqa")
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--model", default=str(Path.home() / "models" / "Qwen2.5-7B-Instruct"),
                        help="Local tokenizer used to select D0 token-boundary strata")
    args = parser.parse_args()
    out = Path(args.output)
    if (out / "manifest.json").exists():
        parser.error("A frozen manifest already exists; use a new output directory")
    try:
        if args.download:
            from huggingface_hub import HfApi
            from datasets import load_dataset
            sha = HfApi().dataset_info("mandarjoshi/trivia_qa", revision=args.revision).sha
            rows = list(load_dataset(
                "mandarjoshi/trivia_qa", "rc.wikipedia.nocontext", split="validation", revision=sha,
                cache_dir=str(out / "cache"),
            ))
            provenance = {"dataset_revision": sha, "source": "huggingface_hub"}
        else:
            rows = read_jsonl(args.input)
            provenance = {"dataset_revision": args.revision, "source": str(Path(args.input).resolve()),
                          "input_sha256": file_sha256(args.input), "upstream_revision_verified": False}
        if not rows:
            raise ValueError("The source dataset is empty")
        retained, removed = freeze_trivia_rows(rows, args.seed)
        targets = {"discovery": 500, "validation": 500, "confirmation": 1000}
        hashes = {}
        for split, records in retained.items():
            for record in records:
                record["dataset_revision"] = provenance["dataset_revision"]
            for name, selection in ((f"{split}_all.jsonl", records), (f"{split}.jsonl", records[:targets[split]])):
                write_jsonl(out / name, selection)
                hashes[name] = file_sha256(out / name)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        pool = retained["discovery"][:500]
        audit = []
        for row in pool:
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["question"]}],
                tokenize=False, add_generation_prompt=True,
            )
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            joint = tokenizer.encode(prompt + row["canonical_answer"], add_special_tokens=False)
            stable = joint[:len(ids)] == ids
            audit.append({"question_id": row["question_id"], "group_id": row["group_id"],
                          "prompt_length": len(ids), "prefix_stable": stable,
                          "canonical_token_ids": joint[len(ids):] if stable else []})
        selected = select_d0_indices(audit)
        write_jsonl(out / "d0.jsonl", [pool[index] for index in selected])
        write_jsonl(out / "d0_tokenizer_audit.jsonl", audit)
        hashes["d0.jsonl"] = file_sha256(out / "d0.jsonl")
        write_jsonl(out / "removed.jsonl", removed)
        manifest = {**provenance, "dataset": "mandarjoshi/trivia_qa", "config": "rc.wikipedia.nocontext",
                    "source_split": "validation", "seed": args.seed,
                    "hash_scheme": "sha256(JSON([seed, namespace, value])), first 64 bits mod 10000",
                    "source_count": len(rows), "retained_counts": {k: len(v) for k, v in retained.items()},
                    "selected_counts": {k: min(len(v), targets[k]) for k, v in retained.items()},
                    "removed_counts": dict(Counter(r["reason"] for r in removed)),
                    "files_sha256": hashes, "selection_uses_model_outputs": False,
                    "d0_selection": {"pool": "first 500 discovery rows", "count": len(selected),
                                     "method": "shortest/longest answers, duplicate canonical group, diverse cues, frozen order",
                                     "tokenizer": str(Path(args.model).resolve()),
                                     "tokenizer_config_sha256": file_sha256(Path(args.model) / "tokenizer_config.json"),
                                     "single_token_count": sum(len(audit[i]["canonical_token_ids"]) == 1 for i in selected),
                                     "unique_cues": len({audit[i]["canonical_token_ids"][0] for i in selected})},
                    "grouping": "normalized canonical answer string; not guaranteed entity-disjoint"}
        write_json(out / "manifest.json", manifest)
        print(f"Frozen source={len(rows)}, retained={manifest['retained_counts']}; manifest={out / 'manifest.json'}")
    except Exception as exc:
        write_json(out / "preparation_error.json", {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        raise SystemExit(f"Data preparation failed ({type(exc).__name__}); details: {out / 'preparation_error.json'}") from exc


if __name__ == "__main__":
    main()
