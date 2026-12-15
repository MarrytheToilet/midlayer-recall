"""Run the 0.5B pilot with a separate RAM/VRAM watchdog and persistent logs."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trace_qa.io import write_json
from trace_qa.resources import snapshot, stop_process_group, violation


def main(stage="d0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--config", default="configs/d0_qwen25_05b.json" if stage == "d0" else "configs/e1_triviaqa_qwen25_05b_instruct_fp32.json")
    parser.add_argument("--limit", type=int, default=24 if stage == "d0" else 64)
    parser.add_argument("--max-answer-tokens", type=int, default=50)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--diagnose-fp32", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if stage == "e1" and args.diagnose_fp32:
        parser.error("The FP32 diagnostic flag applies to D0 only")
    os.chdir(ROOT)
    config = json.loads(Path(args.config).read_text())
    config["model"] = str(Path(config["model"]).expanduser())
    weight_bytes = sum(p.stat().st_size for p in Path(config["model"]).glob("*.safetensors"))
    hidden_stage = stage in ("hidden", "hidden_refinement", "hidden_subspaces", "mechanism_mediation", "mechanism_branches", "mechanism_contexts", "mechanism_d0", "mechanism_feedback", "mechanism_heads", "mechanism_trajectories", "mechanism_review")
    allocator_limit = 12 if hidden_stage else 4
    weight_limit = 4.1 if stage in ("mechanism_contexts", "mechanism_d0", "mechanism_feedback", "mechanism_heads", "mechanism_trajectories", "mechanism_review") and config.get("stream_weights") else 2
    if not weight_bytes or weight_bytes > weight_limit * 1024**3 or config["max_gpu_gib"] > allocator_limit:
        parser.error(f"This guarded {stage} run accepts weights <={weight_limit} GiB and allocator cap <={allocator_limit} GiB")
    output = Path(args.output).resolve()
    if args.resume and stage != "e1":
        parser.error("Resume is currently supported for E1 only")
    output.mkdir(parents=True, exist_ok=args.resume)
    if args.resume:
        history = output / "monitor_history" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        history.mkdir(parents=True)
        for filename in ("resource_guard.json", "resources.jsonl", "stdout.log"):
            previous = output / filename
            if previous.exists():
                previous.replace(history / filename)
    min_gpu_free = config.get("min_gpu_free_gib",6) if hidden_stage else 10
    if min_gpu_free < 6:
        parser.error("Keep at least6 GiB of GPU memory free")
    initial = snapshot(windows=True)
    initial_violation = violation(initial,min_gpu_gib=min_gpu_free)
    # WSL host backing can outlast Linux pages; device-side conversion alone
    # did not make a 10 GiB Windows baseline safe in the measured probe.
    admission=9.5 if config.get("stream_direct_io") else 12
    if config.get("stream_weights") and initial.get("windows_available_gib") is not None and initial["windows_available_gib"]<admission:
        initial_violation=f"Streamed model admission needs{admission} GiB Windows available before staging"
    windows_interval=2 if config.get("stream_weights") else 10
    report = {"status": "preflight", "stage": stage, "initial": initial, "model": config["model"],
              "fp32_diagnostic_requested": args.diagnose_fp32,
              "limits": {"max_process_rss_gib": 4, "min_linux_available_gib": 6,
                         "min_gpu_free_gib": min_gpu_free, "min_windows_available_gib": 6,
                         "max_gpu_allocator_gib": config["max_gpu_gib"], "max_seconds": args.max_seconds},
              "sampling_seconds": 0.5, "windows_sampling_seconds": windows_interval,
              "streamed_admission_windows_gib":admission if config.get("stream_weights") else None,
              "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
    write_json(output / "resource_guard.json", report)
    if initial_violation or initial.get("gpu_free_gib") is None:
        report.update(status="blocked", reason=initial_violation or "Cannot read GPU memory")
        write_json(output / "resource_guard.json", report)
        raise SystemExit(f"Resource guard blocked startup: {report['reason']}")
    data_path = f"{config['pair_directory']}/discovery_pairs.jsonl" if stage == "pairs" else f"data/triviaqa/{'d0' if stage == 'd0' else 'discovery'}.jsonl"
    data_manifest = f"{config['pair_directory']}/manifest.json" if stage == "pairs" else "data/triviaqa/manifest.json"
    command = [args.python, "-u", f"scripts/run_{stage}.py", "--config", args.config,
               "--data", data_path, "--data-manifest", data_manifest,
               "--limit", str(args.limit), "--max-answer-tokens", str(args.max_answer_tokens),
               "--output", str(output / stage)]
    if args.diagnose_fp32:
        command.append("--diagnose-fp32")
    if args.resume:
        command.append("--resume")
    env = {**os.environ, "HF_DEACTIVATE_ASYNC_LOAD": "1", "TOKENIZERS_PARALLELISM": "false",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2"}
    started = time.monotonic()
    peak_rss, minimum_available, maximum_gpu_used = 0, initial["linux_available_gib"], initial.get("gpu_used_gib", 0)
    process = None
    reason = None
    print(f"Starting guarded local {stage.upper()} run; log: {output / 'stdout.log'}", flush=True)
    try:
        with (output / "stdout.log").open("w") as log, (output / "resources.jsonl").open("w") as metrics:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            next_windows, next_progress = started + windows_interval, started + 10
            while process.poll() is None:
                now = time.monotonic()
                sample = snapshot(process.pid, windows=now >= next_windows)
                if now >= next_windows:
                    next_windows = now + windows_interval
                sample.update(utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=now - started)
                peak_rss = max(peak_rss, sample.get("process_rss_gib", 0))
                minimum_available = min(minimum_available, sample["linux_available_gib"])
                maximum_gpu_used = max(maximum_gpu_used, sample.get("gpu_used_gib", 0))
                metrics.write(json.dumps(sample) + "\n")
                metrics.flush()
                reason = violation(sample,min_gpu_gib=min_gpu_free)
                if not reason and now - started > args.max_seconds:
                    reason = "Experiment exceeded its wall-time limit"
                if reason:
                    stop_process_group(process)
                    break
                if now >= next_progress:
                    print(f"{now-started:.0f}s: process RAM={sample.get('process_rss_gib', 0):.2f} GiB, "
                          f"system available={sample['linux_available_gib']:.2f} GiB, "
                          f"GPU used={sample.get('gpu_used_gib', 0):.2f} GiB", flush=True)
                    next_progress = now + 10
                time.sleep(0.5)
        code = process.wait()
        report.update(status="stopped_by_guard" if reason else "finished" if code == 0 else "experiment_failed",
                      returncode=code, reason=reason, wall_seconds=time.monotonic() - started,
                      peak_process_rss_gib=peak_rss, min_linux_available_gib=minimum_available,
                      max_total_gpu_used_gib=maximum_gpu_used, final=snapshot(windows=True))
        write_json(output / "resource_guard.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print("Last experiment log lines:\n" + "\n".join((output / "stdout.log").read_text().splitlines()[-24:]), flush=True)
        raise SystemExit(code if not reason else 3)
    finally:
        if process is not None and process.poll() is None:
            stop_process_group(process)


if __name__ == "__main__":
    main()
