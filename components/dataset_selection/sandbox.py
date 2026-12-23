"""Running the generated ``select_treebank`` code.

The code runs in a child Python process (isolated mode, wall-clock timeout), so
a crash, an infinite loop or stray global state cannot take the agent down.
It only ever sees the metadata dict. THIS IS NOT A SECURITY SANDBOX: the child
has the same file-system and network access as the agent.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional, Tuple

ENTRYPOINT = "select_treebank"
_MARKER = "<<<SELECTION_HARNESS_JSON>>>"

# argv: [harness.py, metadata.json, code.py]
_HARNESS = r'''
import json, sys, traceback
meta_path, code_path = sys.argv[1], sys.argv[2]
out = {"output": None, "error": None}
try:
    with open(meta_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    with open(code_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    ns = {"__name__": "generated_selection"}
    exec(compile(source, "<generated>", "exec"), ns)
    fn = ns.get("%(entry)s")
    if not callable(fn):
        raise RuntimeError("the code defines no function `%(entry)s(treebank_metadata)`")
    out["output"] = fn(metadata)
    json.dumps(out)  # the result must be JSON-serialisable
except Exception:
    out = {"output": None, "error": traceback.format_exc()}
sys.stdout.write("\n%(marker)s")
sys.stdout.write(json.dumps(out))
''' % {"entry": ENTRYPOINT, "marker": _MARKER}


def _trim_traceback(tb: str, source: str, limit: int = 2500) -> str:
    """Keep the generated code's frames and show their source lines."""
    lines = tb.rstrip().splitlines()
    start = next((i for i, ln in enumerate(lines) if '"<generated>"' in ln), None)
    kept = lines[start:] if start is not None else lines[-8:]
    src = source.splitlines()
    out = []
    for ln in kept:
        out.append(ln)
        if 'File "<generated>", line ' in ln:
            try:
                n = int(ln.split('line ', 1)[1].split(",", 1)[0])
            except ValueError:
                continue
            if 0 < n <= len(src):
                out.append("    " + src[n - 1].strip())
    return "\n".join(out)[-limit:]


def run_selection_code(
    source: str,
    metadata: Dict[str, Any],
    *,
    timeout_seconds: int = 30,
    python_executable: Optional[str] = None,
) -> Tuple[Any, Optional[str]]:
    """Run ``select_treebank(metadata)`` in a child process.

    Returns ``(output, None)`` on success, ``(None, error text)`` otherwise.
    """
    with tempfile.TemporaryDirectory(prefix="dataset_selection_") as tmp:
        paths = {name: os.path.join(tmp, name) for name in ("metadata.json", "code.py", "harness.py")}
        with open(paths["metadata.json"], "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, ensure_ascii=False)
        with open(paths["code.py"], "w", encoding="utf-8") as fh:
            fh.write(source)
        with open(paths["harness.py"], "w", encoding="utf-8") as fh:
            fh.write(_HARNESS)
        try:
            proc = subprocess.run(
                [python_executable or sys.executable, "-I", paths["harness.py"], paths["metadata.json"], paths["code.py"]],
                stdin=subprocess.DEVNULL,  # an inherited pipe can make Python hang at startup on Windows
                capture_output=True, text=True, timeout=timeout_seconds, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return None, f"{ENTRYPOINT}() did not finish within {timeout_seconds} s."
    if _MARKER not in proc.stdout:
        return None, f"The selection process crashed (exit code {proc.returncode}).\n{proc.stderr[-2000:]}"
    result = json.loads(proc.stdout.rsplit(_MARKER, 1)[1])
    if result.get("error"):
        return None, _trim_traceback(result["error"], source)
    return result.get("output"), None
