"""Run the API and background worker as supervised child processes."""

from __future__ import annotations

import signal
import subprocess
import sys
import time


processes: list[subprocess.Popen[bytes]] = []
stopping = False
failure_code = 0


def stop_processes(_signum: int, _frame: object) -> None:
    global stopping
    stopping = True
    for process in processes:
        if process.poll() is None:
            process.terminate()


signal.signal(signal.SIGTERM, stop_processes)
signal.signal(signal.SIGINT, stop_processes)

processes = [
    subprocess.Popen(
        [sys.executable, "-m", "app.run"],
        start_new_session=True,
    ),
    subprocess.Popen(
        [sys.executable, "-m", "app.worker"],
        start_new_session=True,
    ),
]

try:
    while not stopping:
        for process in processes:
            exit_code = process.poll()
            if exit_code is not None:
                failure_code = exit_code or 0
                stop_processes(signal.SIGTERM, None)
                break
        time.sleep(0.25)
finally:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

sys.exit(failure_code)
