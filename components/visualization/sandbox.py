"""Running the generated plotting code: ``make_figures(data, output_dir)``.

The code runs in a child process (keeps matplotlib's global state and any crash
out of the agent), with the Agg backend and a wall-clock timeout. The harness
provides ``color_for(label)`` (see palette.py) and saves the colour assignments.
THIS IS NOT A SECURITY SANDBOX: the child has the agent's file-system access.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from .palette import OTHER_COLOR, PALETTE

ENTRYPOINT = "make_figures"

# argv: [harness.py, payload.json, code.py]
# payload.json = {"data": {...}, "output_dir": "...", "palette_path": "...",
#                 "palette": [...], "other_color": "..."}
HARNESS = r'''
import json, os, sys, traceback
os.environ["MPLBACKEND"] = "Agg"
payload_path, code_path = sys.argv[1], sys.argv[2]
with open(payload_path, "r", encoding="utf-8") as fh:
    payload = json.load(fh)
with open(code_path, "r", encoding="utf-8") as fh:
    source = fh.read()

palette_path = payload.get("palette_path")
palette = payload.get("palette") or ["#4C72B0"]
assigned = {}
if palette_path and os.path.isfile(palette_path):
    try:
        with open(palette_path, "r", encoding="utf-8") as fh:
            assigned = json.load(fh)
    except Exception:
        assigned = {}

def color_for(label):
    key = " ".join(str(label).strip().lower().split())
    if key in ("other", "others", "rest"):
        return payload.get("other_color", "#B8B8B8")
    if key not in assigned:
        used = set(assigned.values())
        free = [c for c in palette if c not in used]
        assigned[key] = free[0] if free else palette[len(assigned) % len(palette)]
    return assigned[key]

out = {"figures": None, "error": None}
try:
    import matplotlib
    matplotlib.use("Agg")
    ns = {"__name__": "generated_visualization", "color_for": color_for}
    exec(compile(source, "<generated>", "exec"), ns)
    fn = ns.get("make_figures")
    if not callable(fn):
        raise RuntimeError("the code defines no function `make_figures(data, output_dir)`")
    out["figures"] = fn(payload["data"], payload["output_dir"])
    if palette_path:
        with open(palette_path, "w", encoding="utf-8") as fh:
            json.dump(assigned, fh, indent=2, ensure_ascii=False)
except Exception:
    out["error"] = traceback.format_exc()
finally:
    try:
        import matplotlib.pyplot as plt
        plt.close("all")
    except Exception:
        pass
sys.stdout.write("\n<<<VIZ_HARNESS_JSON>>>")
sys.stdout.write(json.dumps(out, default=str))
'''
MARKER = "<<<VIZ_HARNESS_JSON>>>"


def trim_generated_traceback(tb: str, source: str, limit: int = 3000) -> str:
    """Keep only the generated code's frames of a formatted traceback, and add the
    offending source lines (exec'd code has no source for the traceback module)."""
    lines = tb.rstrip().splitlines()
    start = next((i for i, ln in enumerate(lines) if '"<generated>"' in ln), None)
    kept = lines[start:] if start is not None else lines[-12:]
    src = source.splitlines()
    out: List[str] = []
    for ln in kept:
        out.append(ln)
        m = re.search(r'File "<generated>", line (\d+)', ln)
        if m and 0 < int(m.group(1)) <= len(src):
            out.append("    " + src[int(m.group(1)) - 1].strip())
    text = "\n".join(out)
    return text[-limit:]


def run_plotting_code(
    source: str,
    data: Dict[str, Any],
    output_dir: str,
    *,
    timeout_seconds: int,
    python_executable: Optional[str] = None,
    palette_path: Optional[str] = None,
) -> Tuple[Any, Optional[str]]:
    """Run ``make_figures(data, output_dir)`` in a child process.
    Returns (returned value, error text or None)."""
    with tempfile.TemporaryDirectory() as tmp:
        payload_path = os.path.join(tmp, "payload.json")
        code_path = os.path.join(tmp, "plot.py")
        harness_path = os.path.join(tmp, "harness.py")
        payload = {
            "data": data,
            "output_dir": os.path.abspath(output_dir),
            "palette_path": os.path.abspath(palette_path) if palette_path else None,
            "palette": PALETTE,
            "other_color": OTHER_COLOR,
        }
        with open(payload_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=str)
        with open(code_path, "w", encoding="utf-8") as fh:
            fh.write(source)
        with open(harness_path, "w", encoding="utf-8") as fh:
            fh.write(HARNESS)
        env = {**os.environ, "MPLBACKEND": "Agg"}
        try:
            proc = subprocess.run(
                [python_executable or sys.executable, harness_path, payload_path, code_path],
                stdin=subprocess.DEVNULL,  # an inherited pipe can make Python hang at startup on Windows
                capture_output=True, text=True, timeout=timeout_seconds, cwd=output_dir, env=env,
            )
        except subprocess.TimeoutExpired:
            return None, f"make_figures() did not finish within {timeout_seconds} s."
    if MARKER not in proc.stdout:
        return None, (
            f"The plotting process crashed (exit code {proc.returncode}).\n" + proc.stderr[-2000:]
        )
    out = json.loads(proc.stdout.rsplit(MARKER, 1)[1])
    err = out.get("error")
    return out.get("figures"), (trim_generated_traceback(err, source) if err else None)


def clear_figure_dir(output_dir: str) -> None:
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if os.path.isfile(path):
            os.remove(path)
