"""Refuse oversized model loads before allocating weights or KV cache."""

from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess

import torch

from trace_qa.io import file_sha256

GIB = 1024 ** 3


def model_inventory(model_path):
    root = Path(model_path).expanduser().resolve()
    if not (root / "config.json").is_file():
        raise FileNotFoundError(f"No local model config: {root}")
    files = []
    for path in sorted(root.glob("*.safetensors")):
        files.append({"file": path.name, "bytes": path.stat().st_size})
    if not files:
        raise FileNotFoundError(f"No safetensors weights: {root}")
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        expected = set(json.loads(index_path.read_text())["weight_map"].values())
        missing = expected - {file["file"] for file in files}
        if missing:
            raise FileNotFoundError(f"Missing weight shards in {root}: {sorted(missing)}")
    hashes = {}
    for name in ("config.json", "generation_config.json", "model.safetensors.index.json",
                 "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
        if (root / name).is_file():
            hashes[name] = file_sha256(root / name)
    revisions = set()
    for path in (root / ".cache/huggingface/download").glob("*.metadata"):
        lines = path.read_text().splitlines()
        if lines and len(lines[0]) == 40 and all(c in "0123456789abcdef" for c in lines[0]):
            revisions.add(lines[0])
    return {"path": str(root), "config": json.loads((root / "config.json").read_text()),
            "weight_files": files, "weight_bytes": sum(f["bytes"] for f in files),
            "metadata_sha256": hashes, "cached_download_revisions": sorted(revisions),
            "weight_content_hashed": False,
            "revision_note": "Local weights: size inventory only; metadata and tokenizer files are SHA256 hashed."}


def environment():
    versions = {}
    for package in ("torch", "transformers", "datasets", "accelerate", "safetensors", "pytest"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return {"python": platform.python_version(), "packages": versions,
            "code_commit": proc.stdout.strip() if proc.returncode == 0 else None,
            "cuda_available": torch.cuda.is_available(), "cuda_device_count": torch.cuda.device_count(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def gpu_budget(free_bytes, total_bytes, max_gib=20, reserve_gib=4, fraction=0.8):
    if max_gib <= 0 or reserve_gib < 0 or not 0 < fraction <= 1:
        raise ValueError("Invalid GPU memory limits")
    return max(0, min(int(max_gib * GIB), int(total_bytes * fraction), free_bytes - int(reserve_gib * GIB)))


def driver_memory(index):
    """WSL CUDA and NVML can disagree; also account for desktop GPU usage."""
    device = torch.cuda.get_device_properties(index)
    identifier = str(getattr(device, "uuid", ""))
    if not identifier.startswith("GPU-"):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        identifier = visible[index] if index < len(visible) and visible[index] else str(index)
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--id={identifier}", "--query-gpu=memory.free,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True,
        )
        free, total = (int(part.strip()) * 1024**2 for part in result.stdout.strip().split(","))
        return {"free_bytes": free, "total_bytes": total}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def host_available_bytes():
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(meminfo["MemAvailable"].split()[0]) * 1024
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        used = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        if limit != "max":
            available = min(available, int(limit) - used)
    except (OSError, ValueError):
        pass
    return available


def guard_model_load(inventory, device, max_gpu_gib=20, reserve_gpu_gib=4,
                     max_gpu_fraction=0.8, reserve_host_gib=6, host_staging_bytes=None):
    # File bytes conservatively approximate BF16 weights, plus allocator/workspace/logits allowance.
    required = inventory["weight_bytes"] + 2 * GIB
    # Streamed loaders stage one tensor at a time, so callers may pass a smaller host bound.
    staging = required if host_staging_bytes is None else host_staging_bytes
    available = host_available_bytes()
    if staging + reserve_host_gib * GIB > available:
        raise RuntimeError(f"Insufficient safe host RAM for weight staging: need {staging/GIB:.2f} GiB "
                           f"plus {reserve_host_gib} GiB reserve; available {available/GIB:.2f} GiB")
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; refusing to load the model. No CPU fallback is performed.")
        index = torch.device(device).index or 0
        with torch.cuda.device(index):
            free, total = torch.cuda.mem_get_info()
            bf16_supported = torch.cuda.is_bf16_supported()
        cuda_free = free
        driver = driver_memory(index)
        if driver is not None:
            free, total = min(free, driver["free_bytes"]), min(total, driver["total_bytes"])
        budget = gpu_budget(free, total, max_gpu_gib, reserve_gpu_gib, max_gpu_fraction)
        if required > budget:
            raise RuntimeError(f"Insufficient safe GPU budget: need approximately {required/GIB:.2f} GiB, budget {budget/GIB:.2f} GiB")
        if not bf16_supported:
            raise RuntimeError("BF16 is unsupported on the selected GPU")
        torch.cuda.set_per_process_memory_fraction(budget / total, index)
        return {"required_gib": required / GIB, "budget_gib": budget / GIB,
                "free_before_gib": free / GIB, "total_gib": total / GIB,
                "cuda_reported_free_gib": cuda_free / GIB,
                "driver_reported_free_gib": driver["free_bytes"] / GIB if driver else None,
                "host_available_gib": available / GIB, "host_staging_gib": staging / GIB, "host_reserve_gib": reserve_host_gib,
                "reserve_gib": reserve_gpu_gib, "device_name": torch.cuda.get_device_name(index)}
    if device != "cpu":
        raise ValueError("Only cpu or cuda:N devices are supported")
    return {"required_gib": required / GIB, "host_available_gib": available / GIB, "host_reserve_gib": reserve_host_gib}
