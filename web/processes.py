"""Worker processes: what runs for a long time is done in one of its own (worker.py).

So the page stays responsive, "Cancel" really stops the work, time limits on generated code
are kept, and the agent's packages are not needed for looking at experiments. A process
is known by the folder it works on; there is at most one for each.
"""
from __future__ import annotations

import atexit
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, NamedTuple

from . import config


class Running(NamedTuple):
    process: subprocess.Popen
    started: float


lock = threading.Lock()  # hold it while deciding whether to launch
_running: Dict[Path, Running] = {}


def command(arguments: List[str]) -> List[str]:
    return [sys.executable, "-m", "web.worker", *arguments]


def launch(folder: Path, arguments: List[str], log: Path, settings: Path) -> None:
    """Start a worker for ``folder``. ``settings``: the settings folder the agent uses, if it exists."""
    environment = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    if settings.is_dir():
        environment["SYSTEM_SETTINGS_DIR"] = str(settings.resolve())
    with open(log, "w", encoding="utf-8") as output:
        process = subprocess.Popen(
            command(arguments), cwd=config.PROJECT_DIR, stdout=output, stderr=output, env=environment,
            stdin=subprocess.PIPE,  # never written to: see stop_with_the_server in worker.py
        )
    if folder in _running:  # an earlier one, which has ended
        _running[folder].process.stdin.close()
    _running[folder] = Running(process, time.monotonic())


def is_running(folder: Path) -> bool:
    return folder in _running and _running[folder].process.poll() is None


def seconds(folder: Path) -> int:
    return round(time.monotonic() - _running[folder].started)


def stop(folder: Path) -> None:
    with lock:
        running = _running.pop(folder, None)
    if running is not None:
        running.process.kill()  # nothing happens if it has ended already
        running.process.wait()
        running.process.stdin.close()


def read_log(path: Path) -> str:
    """The end of a log. A progress bar redraws its line after "\\r"; only its last version is kept."""
    try:
        with open(path, encoding="utf-8", errors="replace", newline="") as file:  # newline: keep "\\r"
            return re.sub(r"[^\n]*\r(?=[^\n])", "", file.read())[-6000:]
    except OSError:
        return ""


@atexit.register
def _stop_all() -> None:
    for folder in list(_running):
        stop(folder)
