"""Run implementation checks on local Qwen weights with guarded memory usage."""

import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from trace_qa.d0 import check_batch, check_case
from trace_qa.io import file_sha256, read_jsonl, write_json
from trace_qa.runtime import LocalRunner
from trace_qa.safety import environment, guard_model_load, model_inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/d0_qwen25_05b.json")
    parser.add_argument("--model")
    parser.add_argument("--device")
    parser.add_argument("--data", default="data/triviaqa/d0.jsonl")
    parser.add_argument("--data-manifest")
    parser.add_argument("--allow-fixtures", action="store_true")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--max-answer-tokens", type=int)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--require-batch-equivalence", action="store_true",
                        help="Fail the run if the optional batch=2 precision check fails")
    parser.add_argument("--check-batch", action="store_true", help="Opt in to the separate batch=2 check")
    parser.add_argument("--diagnose-fp32", action="store_true", help="Small-model precision diagnosis after BF16 checks")
    parser.add_argument("--output", default="outputs/d0_qwen25_05b")
    args = parser.parse_args()
    if args.limit < 2:
        parser.error("Use at least two questions to exercise batch indexing")
    config = json.loads(Path(args.config).read_text())
    config["model"] = str(Path(config["model"]).expanduser())
    for key, value in (("model", args.model), ("device", args.device), ("max_answer_tokens", args.max_answer_tokens)):
        if value is not None:
            config[key] = value
    if config["dtype"] not in ("bfloat16", "float32") or config["attention_backend"] != "eager":
        parser.error("D0 supports BF16/FP32 and requires eager attention")
    output = Path(args.output)
    if output.exists():
        parser.error("Output already exists; use a fresh run directory")
    output.mkdir(parents=True)
    started = time.monotonic()
    manifest = {"status": "initializing", "config": config, "environment": environment(),
                "auxiliary_diagnostics": {"fp32": args.diagnose_fp32,
                                          "batch2": args.check_batch or args.require_batch_equivalence}}
    root = Path(__file__).resolve().parents[1]
    manifest["code_sha256"] = {str(path.relative_to(root)): file_sha256(path)
                               for directory in ("src", "scripts", "configs")
                               for path in sorted((root / directory).rglob("*"))
                               if path.is_file() and path.suffix in (".py", ".json")}
    write_json(output / "manifest.json", manifest)
    try:
        inventory = model_inventory(config["model"])
        if args.diagnose_fp32 and inventory["weight_bytes"] > 1.1 * 1024**3:
            raise ValueError("FP32 diagnosis is restricted to the 0.5B weight size")
        manifest["model_inventory"] = inventory
        staging = {**inventory, "weight_bytes": inventory["weight_bytes"] * (2 if config["dtype"] == "float32" else 1)}
        manifest["memory_guard"] = guard_model_load(
            staging, config["device"], config["max_gpu_gib"], config["reserve_gpu_gib"], config["max_gpu_fraction"],
            config.get("reserve_host_gib", 6),
        )
        if args.preflight_only:
            manifest["status"] = "preflight_passed"
            write_json(output / "manifest.json", manifest)
            print(json.dumps({"status": manifest["status"], "output": str(output)}))
            return
        rows = read_jsonl(args.data)[:args.limit]
        if len(rows) < args.limit:
            raise ValueError(f"Requested {args.limit} rows but found only {len(rows)}")
        fixture = any(row.get("fixture_only", False) for row in rows)
        if fixture and not args.allow_fixtures:
            raise ValueError("Software fixtures need explicit --allow-fixtures; they are not research data")
        if not fixture:
            if not args.data_manifest:
                raise ValueError("Research data requires --data-manifest from prepare_data.py")
            data_manifest = json.loads(Path(args.data_manifest).read_text())
            if data_manifest["files_sha256"].get(Path(args.data).name) != file_sha256(args.data):
                raise ValueError("Dataset does not match the frozen manifest")
            if any(row.get("split") != "discovery" for row in rows):
                raise ValueError("D0 must use discovery questions only")
            manifest["data_manifest"] = data_manifest
            manifest["data_manifest_sha256"] = file_sha256(args.data_manifest)
        manifest["data_sha256"] = file_sha256(args.data)
        manifest["fixture_only"] = fixture
        deviations = []
        if fixture:
            deviations.append("handwritten software fixtures instead of TriviaQA")
        if Path(config["model"]).name != "Qwen2.5-7B-Instruct":
            deviations.append("model differs from Qwen2.5-7B-Instruct")
        if not config["device"].startswith("cuda"):
            deviations.append("CPU execution instead of GPU")
        if config["max_answer_tokens"] != 50:
            deviations.append("answer budget differs from 50 tokens")
        if len(rows) != 24:
            deviations.append("question count differs from 24")
        if config["dtype"] != "bfloat16":
            deviations.append("FP32 implementation check instead of the BF16 research protocol")
        manifest["protocol_deviations"] = deviations
        manifest["formal_d0_eligible"] = not deviations
        torch.set_num_threads(config["cpu_threads"])
        torch.manual_seed(config["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        is_cuda = config["device"].startswith("cuda")
        if is_cuda:
            torch.cuda.set_device(config["device"])
            torch.cuda.reset_peak_memory_stats()
        print(f"Loading local weights: {config['model']} ({config['device']}, {config['dtype']}, eager)", flush=True)
        runner = LocalRunner.load(config["model"], config["device"], config["max_prompt_tokens"], getattr(torch, config["dtype"]))
        manifest["actual_parameter_dtype"] = str(next(runner.model.parameters()).dtype)
        manifest["status"] = "running"
        write_json(output / "manifest.json", manifest)
        results = []
        with (output / "cases.jsonl").open("w") as stream:
            for index, row in enumerate(rows):
                if is_cuda:
                    torch.cuda.synchronize()
                case_started = time.monotonic()
                record = check_case(runner, row, config["max_answer_tokens"],
                                    logprob_tolerance=1e-4 if config["dtype"] == "float32" else 0.125,
                                    logit_tolerance=1e-3 if config["dtype"] == "float32" else 0.25)
                if is_cuda:
                    torch.cuda.synchronize()
                record["wall_seconds"] = time.monotonic() - case_started
                results.append(record)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                failed = [name for name, check in record["checks"].items() if not check["passed"]]
                print(f"[{index + 1}/{len(rows)}] {row['question_id']}: {'PASS' if record['passed'] else 'FAIL'} "
                      f"tokens={len(record['baseline']['answer_token_ids'])} seconds={record['wall_seconds']:.2f} failed={failed}", flush=True)
                if failed:
                    raise RuntimeError(f"Implementation check failed on {row['question_id']}: {failed}; stopping before more inference")
        # Prefer different suffix lengths so cue indices cannot be confused with the last token.
        batch = {"passed": None, "skipped": "Generation stays at batch=1; batch=2 requires --check-batch"}
        if args.check_batch or args.require_batch_equivalence:
            batch_rows = sorted(rows, key=lambda r: len(runner.prompt(r["question"])[1]))
            batch = check_batch(runner, [batch_rows[0], batch_rows[-1]])
        write_json(output / "batch_check.json", batch)
        if args.diagnose_fp32:
            runner.model.float()
            diagnosis = []
            for record in results:
                prompt, answer = record["prompt_token_ids"], record["baseline"]["answer_token_ids"]
                incremental = runner.teacher_logprobs(prompt, answer)
                full = runner.full_teacher_logprobs(prompt, answer)
                delta = max((abs(a - b) for a, b in zip(incremental, full)), default=0.0)
                diagnosis.append({"question_id": record["question_id"], "max_abs_logprob_delta": delta,
                                  "tolerance": 1e-4, "passed": delta <= 1e-4})
            write_json(output / "fp32_diagnostic.json", {"dtype": "float32", "cases": diagnosis,
                                                        "passed": all(row["passed"] for row in diagnosis),
                                                        "purpose": "Diagnosis only; BF16 result records are unchanged"})
            if not all(row["passed"] for row in diagnosis):
                raise RuntimeError("FP32 full/cached teacher-forcing diagnosis failed")
        singles_passed = all(record["passed"] for record in results)
        passed = singles_passed and (batch["passed"] or not args.require_batch_equivalence)
        status = "passed" if passed and batch["passed"] else "passed_single_example_only" if passed else "failed"
        summary = {"status": status, "questions": len(results),
                   "passed_questions": sum(record["passed"] for record in results), "batch_passed": batch["passed"],
                   "generation_batch_size": 1, "validated_batch_size": 2 if batch["passed"] else 1,
                   "batch_equivalence_required": args.require_batch_equivalence,
                   "fp32_diagnostic_performed": args.diagnose_fp32,
                   "fixture_only": fixture, "formal_d0_eligible": manifest["formal_d0_eligible"],
                   "protocol_deviations": deviations, "wall_seconds": time.monotonic() - started,
                   "peak_host_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
                   "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3 if is_cuda else None,
                   "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3 if is_cuda else None,
                   "max_teacher_logprob_delta": max(r["checks"]["teacher_forcing"]["max_abs_logprob_delta"] for r in results),
                   "max_full_teacher_logprob_delta": max(r["numerical_diagnostics"]["full_forward_teacher_max_abs_logprob_delta"] for r in results),
                   "max_cache_logit_delta": max(r["checks"]["cache"].get("max_abs_logit_delta", 0.0) for r in results),
                   "all_single_token_canonical_cases": [r["question_id"] for r in results if len(r["canonical"]["answer_token_ids"]) == 1],
                   "boundary_tests": "Empty EOS tested on every row; single-token suffix fallback tested by CPU unit tests."}
        write_json(output / "summary.json", summary)
        manifest["status"] = summary["status"]
        write_json(output / "manifest.json", manifest)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if not passed:
            raise SystemExit(1)
    except Exception as exc:
        manifest.update(status="blocked" if isinstance(exc, (FileNotFoundError,)) or not manifest["environment"]["cuda_available"] and config["device"].startswith("cuda") else "failed",
                        error_type=type(exc).__name__, error=str(exc), wall_seconds=time.monotonic() - started)
        write_json(output / "manifest.json", manifest)
        print(f"{manifest['status'].upper()}: {exc}; details: {output / 'manifest.json'}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
