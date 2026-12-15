"""Lightweight out-of-process monitoring; importing this module never imports Torch."""

import os
from pathlib import Path
import signal
import subprocess

GIB = 1024 ** 3


def snapshot(pid=None, windows=False):
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    result = {"linux_available_gib": int(mem["MemAvailable"].split()[0]) * 1024 / GIB}
    if pid:
        try:
            status = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines())
            result["process_rss_gib"] = int(status.get("VmRSS", "0 kB").split()[0]) * 1024 / GIB
        except (OSError, ValueError):
            pass
    try:
        gpu = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.free,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True)
        free, used = (int(x.strip()) / 1024 for x in gpu.stdout.strip().split(","))
        result.update(gpu_free_gib=free, gpu_used_gib=used)
    except (OSError, ValueError, subprocess.SubprocessError):
        result["gpu_free_gib"] = None
    powershell = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
    if windows and powershell.exists():
        try:
            host = subprocess.run([str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
                                   "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                                  capture_output=True, text=True, timeout=4, check=True)
            result["windows_available_gib"] = int(host.stdout.strip()) * 1024 / GIB
        except (OSError, ValueError, subprocess.SubprocessError):
            result["windows_available_gib"] = None
    return result


def violation(sample, max_rss_gib=4, min_linux_gib=6, min_gpu_gib=10, min_windows_gib=6):
    for name, boundary, too_high in (
        ("process_rss_gib", max_rss_gib, True),
        ("linux_available_gib", min_linux_gib, False),
        ("gpu_free_gib", min_gpu_gib, False),
        ("windows_available_gib", min_windows_gib, False),
    ):
        value = sample.get(name)
        if value is not None and (value > boundary if too_high else value < boundary):
            return f"{name}={value:.2f}, {'maximum' if too_high else 'minimum'}={boundary:.2f} GiB"
    return None


def stop_process_group(process):
    """Stop only the experiment's new process group, never the agent or other jobs."""
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=5)
