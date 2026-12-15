import subprocess
import sys

from trace_qa.resources import stop_process_group, violation


def test_guard_stops_for_either_host_or_device_pressure():
    healthy = {"process_rss_gib": 2, "linux_available_gib": 12, "gpu_free_gib": 20, "windows_available_gib": 9}
    assert violation(healthy) is None
    for field, value in (("process_rss_gib", 4.1), ("linux_available_gib", 5),
                         ("gpu_free_gib", 9), ("windows_available_gib", 5)):
        assert field in violation({**healthy, field: value})


def test_guard_terminates_only_the_experiment_group():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        stop_process_group(child)
        assert child.returncode < 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
