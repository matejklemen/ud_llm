#!/usr/bin/env python3
"""
Visualize a grammatical-analysis experiment as a single, self-contained HTML page.

Given an experiment directory containing:
    - user_query.txt          raw user query
    - experiment_plan.json     the plan (with a "steps" list)
    - input_<id>.json          per-step input data
    - result_<id>.json         per-step output data
    - intermediate_<id>.*      (optional) per-step intermediate artifact

this script produces one HTML file with the query, the final answer (rendered
from Markdown), and an interactive view of the plan's step DAG (wired via each
step's "depends_on").

Usage:
    python visualize_experiment.py <experiment_dir> [-o output.html]
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import mimetypes
import os
import re
import sys
from pathlib import Path
from typing import Any

import markdown  # pip install markdown


# ---------------------------------------------------------------------------
# File reading helpers
# ---------------------------------------------------------------------------

# How much of a text/binary artifact to embed before truncating (keeps the
# single page from ballooning when an intermediate file is large).
MAX_EMBED_BYTES = 400_000

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".log",
    ".conllu", ".conll", ".py", ".yaml", ".yml", ".xml", ".html", ".css",
    ".js", ".ini", ".cfg", ".toml", ".sql", ".tex", ".r",
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"}


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def describe_file(path: Path) -> dict[str, Any] | None:
    """Return a JSON-serializable description of a file for embedding, or None."""
    if not path.exists() or not path.is_file():
        return None

    name = path.name
    ext = path.suffix.lower()
    size = path.stat().st_size

    # JSON: parse so the page can pretty-print / collapse it.
    if ext == ".json":
        try:
            return {"name": name, "kind": "json", "size": size,
                    "data": _read_json(path)}
        except Exception as exc:  # fall back to raw text on malformed JSON
            return _describe_text(path, name, size, note=f"(invalid JSON: {exc})")

    if ext in IMAGE_EXTS and ext != ".svg":
        raw = path.read_bytes()
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        b64 = base64.b64encode(raw).decode("ascii")
        return {"name": name, "kind": "image", "size": size,
                "data_uri": f"data:{mime};base64,{b64}"}

    if ext in TEXT_EXTS or ext == ".svg":
        return _describe_text(path, name, size)

    # Unknown / binary: don't embed bytes, just record that it exists.
    return {"name": name, "kind": "binary", "size": size}


def _describe_text(path: Path, name: str, size: int, note: str = "") -> dict:
    raw = path.read_bytes()[:MAX_EMBED_BYTES]
    text = raw.decode("utf-8", errors="replace")
    truncated = size > MAX_EMBED_BYTES
    return {"name": name, "kind": "text", "size": size,
            "text": text, "truncated": truncated, "note": note}


# ---------------------------------------------------------------------------
# Plan / graph helpers
# ---------------------------------------------------------------------------

def compute_layers(steps: list[dict]) -> dict[str, int]:
    """Assign each step to a layer = longest dependency chain length.

    Robust to missing deps and to accidental cycles (cycles are broken).
    """
    id_to_step = {s.get("id"): s for s in steps}
    layer: dict[str, int] = {}

    def resolve(sid: str, seen: frozenset[str]) -> int:
        if sid in layer:
            return layer[sid]
        if sid in seen:  # cycle guard
            return 0
        step = id_to_step.get(sid, {})
        deps = [d for d in (step.get("depends_on") or []) if d in id_to_step]
        value = 0 if not deps else 1 + max(
            resolve(d, seen | {sid}) for d in deps
        )
        layer[sid] = value
        return value

    for s in steps:
        if s.get("id") is not None:
            resolve(s["id"], frozenset())
    return layer


def _normalise_markdown(text: str) -> str:
    """Undo double-escaped newlines (a common LLM/JSON artefact)."""
    if "\n" not in text and "\\n" in text:
        text = text.replace("\\n", "\n").replace("\\t", "\t")
    return text.strip()


def _sections_to_markdown(obj: dict) -> str | None:
    """{"short_answer": "...", "explanation": "..."} -> Markdown with headings."""
    if not obj or not all(isinstance(v, str) for v in obj.values()):
        return None
    parts = []
    for i, (key, val) in enumerate(obj.items(), 1):
        title = str(key).replace("_", " ").strip().capitalize()
        parts.append(f"### {i}. {title}\n\n{val.strip()}")
    return "\n\n".join(parts)


def extract_answer(result: Any, output_name: str | None) -> str | None:
    """Pull the Markdown answer out of the final step's result."""
    answer = _extract_answer_raw(result, output_name)
    return _normalise_markdown(answer) if answer is not None else None


def _extract_answer_raw(result: Any, output_name: str | None) -> str | None:
    if result is None:
        return None
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        candidates = [output_name, "final_answer", "answer", "summary",
                      "text", "result", "output", "response"]
        for key in candidates:
            if key and isinstance(result.get(key), str) and result[key].strip():
                return result[key]
        # Nested one-level: e.g. {"final_answer": {"text": "..."}}
        for key in candidates:
            val = result.get(key) if key else None
            if isinstance(val, dict):
                for inner in ("text", "answer", "content", "value"):
                    if isinstance(val.get(inner), str) and val[inner].strip():
                        return val[inner]
                if (md := _sections_to_markdown(val)) is not None:
                    return md
        if len(result) == 1 and isinstance(next(iter(result.values())), dict):
            if (md := _sections_to_markdown(next(iter(result.values())))) is not None:
                return md
    return "```json\n" + json.dumps(result, indent=2, ensure_ascii=False) + "\n```"


# ---------------------------------------------------------------------------
# Markdown -> HTML (for the final answer), via Python-Markdown
# ---------------------------------------------------------------------------
_MD = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists"])
_LIST_ITEM_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+")

_HEADING_LINE_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_SECTION_NUM_RE = re.compile(r"^(\d{1,2})[.)]\s+")
_LEAD_RE = re.compile(r"short answer|in short|tl;?dr|^answer$", re.I)
_ASIDE_RE = re.compile(r"method|further reading|references|sources", re.I)


def _fix_lists(text: str) -> str:
    """Python-Markdown needs a blank line before a list and 4-space nesting;
    LLM output usually has neither, so normalise list lines first."""
    out, stack, in_fence = [], [], False
    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        m = None if in_fence else _LIST_ITEM_RE.match(line)
        if m:
            indent = len(m.group(1).expandtabs(4))
            while stack and indent < stack[-1]:
                stack.pop()
            if not stack or indent > stack[-1]:
                stack.append(indent)
            prev = out[-1] if out else ""
            if len(stack) == 1 and prev.strip() and not prev.startswith(" ") and not _LIST_ITEM_RE.match(prev):
                out.append("")
            line = "    " * (len(stack) - 1) + line.lstrip()
        elif line.strip() and not line.startswith((" ", "\t")):
            stack = []
        out.append(line)
    return "\n".join(out)


def render_markdown(text: str) -> str:
    html_out = _MD.reset().convert(_fix_lists(text))
    html_out = html_out.replace("<a href=", '<a target="_blank" rel="noopener" href=')
    return html_out.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")


def render_answer_markdown(text: str) -> str:
    """Render the final answer, grouped into sections at its main heading level.

    The main level is the highest heading level used at least twice (e.g. the
    "### 1. Short answer" ... "### 5. Further reading" structure). A "Short
    answer" section is styled as the lead; "Method" / "Further reading" become
    quieter asides at the end.
    """
    lines = text.split("\n")
    in_fence, headings = False, []  # (line index, level, title), outside code fences
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        elif not in_fence and (m := _HEADING_LINE_RE.match(line)):
            headings.append((i, len(m.group(1)), m.group(2)))
    if not headings:
        return f'<section class="md-sec">{render_markdown(text)}</section>'

    levels = [lv for _, lv, _ in headings]
    repeated = [lv for lv in sorted(set(levels)) if levels.count(lv) > 1]
    main = repeated[0] if repeated else min(levels)
    cuts = [(i, title) for i, lv, title in headings if lv == main]

    # (title, body) chunks; a lone higher-level title above the sections is dropped
    # because the page already shows the query as its title.
    chunks = [(None, "\n".join(l for l in lines[: cuts[0][0]] if not _HEADING_LINE_RE.match(l)))]
    for n, (i, title) in enumerate(cuts):
        stop = cuts[n + 1][0] if n + 1 < len(cuts) else len(lines)
        chunks.append((title, "\n".join(lines[i + 1 : stop])))

    sections, asides = [], []
    for title, body in chunks:
        if title is None and not body.strip():
            continue
        classes, head = ["md-sec"], ""
        if title is not None:
            clean = re.sub(r"\s*\(optional\)\s*$", "", title, flags=re.I).strip()
            num = ""
            if m := _SECTION_NUM_RE.match(clean):
                num, clean = f'<span class="sec-num">{m.group(1)}</span>', clean[m.end():]
            if _LEAD_RE.search(clean) and not sections:
                classes.append("lead")
            elif _ASIDE_RE.search(clean):
                classes.append("aside")
            inline = re.sub(r"^<p>|</p>$", "", _MD.reset().convert(clean))
            head = f'<h2 class="sec-h">{num}<span>{inline}</span></h2>'
        sec = f'<section class="{" ".join(classes)}">{head}{render_markdown(body)}</section>'
        (asides if "aside" in classes else sections).append(sec)
    if asides:
        sections.append(f'<div class="md-asides">{"".join(asides)}</div>')
    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------

def collect(experiment_dir: str | os.PathLike) -> dict[str, Any]:
    root = Path(experiment_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")

    query_path = root / "user_query.txt"
    plan_path = root / "experiment_plan.json"
    if not plan_path.exists():
        raise FileNotFoundError(f"Missing experiment_plan.json in {root}")

    query = query_path.read_text(encoding="utf-8").strip() if query_path.exists() else ""
    plan = _read_json(plan_path)
    steps = plan.get("steps", []) or []
    layers = compute_layers(steps)

    packed_steps: list[dict[str, Any]] = []
    edges: list[list[str]] = []
    id_set = {s.get("id") for s in steps}

    for step in steps:
        sid = step.get("id")
        # Per-step data files.
        input_file = describe_file(root / f"input_{sid}.json")
        result_file = describe_file(root / f"result_{sid}.json")
        intermediates = [
            desc for p in sorted(root.glob(f"intermediate_{sid}.*"))
            if (desc := describe_file(p)) is not None
        ]

        depends_on = [d for d in (step.get("depends_on") or []) if d in id_set]
        for dep in depends_on:
            edges.append([dep, sid])

        packed_steps.append({
            "id": sid,
            "title": step.get("title") or "",
            "component": step.get("component") or "",
            "description": step.get("description") or "",
            "inputs": [i.get("param") for i in (step.get("inputs") or [])
                       if i.get("param")],
            "outputs": [o.get("name") for o in (step.get("outputs") or [])
                        if o.get("name")],
            "depends_on": depends_on,
            "layer": layers.get(sid, 0),
            "files": {
                "input": input_file,
                "result": result_file,
                "intermediate": intermediates,
            },
        })

    # Final answer = result of the (last) answer_summarization step, else the last step.
    answer = None
    if steps:
        summarizers = [s for s in steps if s.get("component") == "answer_summarization"]
        last = summarizers[-1] if summarizers else steps[-1]
        last_result = describe_file(root / f"result_{last.get('id')}.json")
        result_data = last_result.get("data") if last_result and last_result.get("kind") == "json" else None
        out_name = None
        if last.get("outputs"):
            out_name = last["outputs"][0].get("name")
        answer = extract_answer(result_data, out_name)

    return {
        "query": query,
        "answer": answer,
        "answer_html": render_answer_markdown(answer) if answer else "",
        "interpretation": plan.get("interpretation", ""),
        "assumptions": plan.get("assumptions", []) or [],
        "steps": packed_steps,
        "edges": edges,
    }


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

def render_html(data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    # Guard against an accidental </script> inside embedded content.
    payload = payload.replace("</", "<\\/")
    title = html.escape((data.get("query") or "Experiment").strip()[:80] or "Experiment")
    return _TEMPLATE.replace("__TITLE__", title).replace("__DATA__", payload)


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>__TITLE__</title>
<style>
  :root {
    --paper: #f5f4f0;
    --surface: #ffffff;
    --surface-2: #fbfaf7;
    --ink: #191a1c;
    --muted: #71757c;
    --faint: #9a9ea4;
    --hairline: #e4e2db;
    --hairline-2: #edece6;
    --accent: #1f6f6b;
    --accent-ink: #145350;
    --accent-soft: #e6f0ef;
    --answer-bg: #f0f6f5;
    --edge: #c8cdc9;
    --edge-active: #1f6f6b;
    --shadow: 0 1px 2px rgba(20,23,26,.04), 0 8px 24px -12px rgba(20,23,26,.14);
    --mono: ui-monospace, "SF Mono", "JetBrains Mono", "Cascadia Code", Menlo, Consolas, monospace;
    --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --paper: #131416;
      --surface: #1b1d20;
      --surface-2: #202327;
      --ink: #e9e9e7;
      --muted: #9aa0a6;
      --faint: #6f757b;
      --hairline: #2b2e33;
      --hairline-2: #24272b;
      --accent: #4fb3ac;
      --accent-ink: #7fcfc8;
      --accent-soft: #17302e;
      --answer-bg: #16211f;
      --edge: #3a3f44;
      --edge-active: #4fb3ac;
      --shadow: 0 1px 2px rgba(0,0,0,.3), 0 10px 28px -14px rgba(0,0,0,.6);
    }
  }
  * { box-sizing: border-box; }
  html { scroll-padding-top: env(safe-area-inset-top, 0px); }
  body {
    margin: 0;
    font-family: var(--sans);
    color: var(--ink);
    background: var(--paper);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    padding: env(safe-area-inset-top, 0px) env(safe-area-inset-right, 0px)
             env(safe-area-inset-bottom, 0px) env(safe-area-inset-left, 0px);
  }
  .wrap { max-width: 940px; margin: 0 auto; padding: clamp(20px, 4vw, 56px) clamp(16px, 4vw, 32px) 96px; }

  /* ---- header / hero ---- */
  .eyebrow { font-size: 12px; letter-spacing: .04em; color: var(--muted); margin: 0 0 10px; }
  .eyebrow .dot { display:inline-block; width:7px; height:7px; border-radius:50%;
                  background: var(--accent); margin-right:8px; vertical-align: middle; }
  .query {
    font-size: clamp(24px, 3.6vw, 34px);
    font-weight: 620; letter-spacing: -0.02em; line-height: 1.18;
    margin: 0 0 26px; max-width: 22ch;
  }
  /* ---- answer (rendered from Markdown) ---- */
  .answer-head { display: flex; align-items: center; gap: 6px; margin: 0 0 8px; }
  .answer-label { font-size: 12px; color: var(--accent-ink); font-weight: 600;
                  margin: 0 auto 0 0; }
  .tool-btn {
    font: 500 12px/1 var(--sans); color: var(--muted); background: transparent;
    border: 1px solid var(--hairline); border-radius: 7px; padding: 6px 9px; cursor: pointer;
  }
  .tool-btn:hover { color: var(--accent-ink); border-color: var(--accent); }
  .tool-btn:focus-visible, .md a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .tool-btn[aria-pressed="true"] { color: var(--accent-ink); background: var(--accent-soft); border-color: transparent; }

  .answer {
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 14px;
    box-shadow: var(--shadow);
    padding: 6px clamp(18px, 3vw, 30px) 10px;
    font-size: 15.5px; line-height: 1.65;
  }
  .answer.pending { color: var(--muted); font-style: italic; padding: 18px 20px;
                    background: var(--surface-2); box-shadow: none; }
  .answer-src { display: none; max-height: none !important; white-space: pre-wrap !important; }
  .answer-wrap.show-src .answer { display: none; }
  .answer-wrap.show-src .answer-src { display: block; }

  .md-sec { padding: 22px 0; }
  .md-sec + .md-sec, .md-asides { border-top: 1px solid var(--hairline-2); }
  .md-sec > :last-child { margin-bottom: 0; }
  .sec-h {
    display: flex; align-items: center; gap: 10px;
    font-size: 15px; font-weight: 620; letter-spacing: -.005em; line-height: 1.3;
    margin: 0 0 10px; color: var(--ink);
  }
  .sec-num {
    flex: 0 0 auto; width: 22px; height: 22px; border-radius: 50%;
    display: inline-grid; place-items: center;
    font-size: 12px; font-weight: 650; font-variant-numeric: tabular-nums;
    color: var(--accent-ink); background: var(--accent-soft);
  }

  /* the short answer is the one loud element */
  .md-sec.lead {
    background: var(--answer-bg); border-left: 3px solid var(--accent);
    border-radius: 10px; margin: 18px 0 6px; padding: 16px 20px 18px;
    font-size: 18px; line-height: 1.5; letter-spacing: -.01em;
  }
  .md-sec.lead .sec-h { font-size: 13px; color: var(--accent-ink); margin-bottom: 8px; letter-spacing: 0; }
  .md-sec.lead .sec-num { background: var(--surface); }
  .md-sec.lead + .md-sec { border-top: 0; }

  /* method / further reading: quieter, side by side when there is room */
  .md-asides { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 0 34px; }
  .md-asides .md-sec { border-top: 0; padding: 18px 0; }
  .md-sec.aside { font-size: 13.5px; line-height: 1.6; color: var(--muted); }
  .md-sec.aside .sec-h { font-size: 13.5px; }
  .md-sec.aside .sec-num { width: 20px; height: 20px; font-size: 11px; color: var(--muted);
                           background: var(--surface-2); border: 1px solid var(--hairline); }

  .md p { margin: 0 0 12px; }
  .md p, .md li { max-width: 72ch; }
  .md h3, .md h4, .md h5, .md h6 { font-size: 14px; font-weight: 620; margin: 18px 0 6px; }
  .md ul, .md ol { margin: 0 0 12px; padding-left: 22px; }
  .md li { margin: 4px 0; }
  .md li::marker { color: var(--faint); }
  .md li > ul, .md li > ol, .md li > p { margin-top: 4px; margin-bottom: 4px; }
  .md strong { font-weight: 640; }
  .md a { color: var(--accent-ink); text-decoration: underline; text-decoration-thickness: 1px;
          text-underline-offset: 2px; }
  .md code {
    font-family: var(--mono); font-size: .86em; background: var(--surface-2);
    border: 1px solid var(--hairline-2); border-radius: 5px; padding: 1px 5px;
  }
  .md pre {
    margin: 0 0 12px; background: var(--surface-2); border: 1px solid var(--hairline-2);
    border-radius: 9px; padding: 12px 14px; overflow: auto; font-size: 12.5px; line-height: 1.55;
  }
  .md pre code { background: none; border: 0; padding: 0; font-size: inherit; }
  .md blockquote {
    margin: 0 0 12px; padding: 10px 14px; background: var(--surface-2);
    border-left: 2px solid var(--accent); border-radius: 0 8px 8px 0;
  }
  .md blockquote p { margin: 0 0 6px; }
  .md blockquote > :last-child { margin-bottom: 0; }
  .md blockquote strong { color: var(--accent-ink); }
  .md hr { border: 0; height: 1px; background: var(--hairline-2); margin: 18px 0; }
  .md img { max-width: 100%; border-radius: 8px; border: 1px solid var(--hairline-2); }

  .table-wrap { overflow-x: auto; margin: 4px 0 14px; border: 1px solid var(--hairline); border-radius: 10px; }
  .md table { border-collapse: collapse; width: 100%; font-size: 14px; line-height: 1.45;
              font-variant-numeric: tabular-nums; }
  .md th, .md td { padding: 8px 12px; text-align: left; vertical-align: top;
                   border-bottom: 1px solid var(--hairline-2); }
  .md th { font-size: 12.5px; font-weight: 600; color: var(--muted); background: var(--surface-2);
           white-space: nowrap; }
  .md tbody tr:last-child td { border-bottom: 0; }
  .md tbody tr:hover td { background: var(--surface-2); }
  .md td[style*="right"] { white-space: nowrap; }
  .interp { color: var(--muted); font-size: 13.5px; margin: 18px 2px 0; max-width: 74ch; }
  .interp summary { cursor: pointer; color: var(--accent-ink); font-weight: 500; }
  .interp ul { margin: 8px 0 0; padding-left: 18px; }
  .interp li { margin: 3px 0; }

  .rule { height: 1px; background: var(--hairline); border: 0; margin: 40px 0 8px; }
  .section-title { font-size: 13px; color: var(--muted); font-weight: 600; margin: 0 0 4px; }

  /* ---- graph ---- */
  .graph { position: relative; margin-top: 20px; }
  .edges { position: absolute; inset: 0; width: 100%; height: 100%;
           pointer-events: none; overflow: visible; z-index: 0; }
  .layers { position: relative; z-index: 1; display: flex; flex-direction: column; gap: 30px; }
  .layer { display: flex; gap: 22px; justify-content: center; flex-wrap: wrap; }

  .node {
    position: relative;
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 13px;
    box-shadow: var(--shadow);
    width: min(560px, 100%);
    overflow: hidden;
    transition: border-color .15s ease, transform .15s ease;
  }
  .node.dim { opacity: .38; }
  .node.lit { border-color: var(--accent); }
  .node-head { padding: 15px 17px 13px; }
  .node-top { display: flex; align-items: center; gap: 9px; margin-bottom: 9px; }
  .comp {
    font-family: var(--mono); font-size: 11.5px; font-weight: 600;
    color: var(--accent-ink); background: var(--accent-soft);
    padding: 3px 8px; border-radius: 6px; letter-spacing: -.01em;
  }
  .idchip {
    font-family: var(--mono); font-size: 11px; color: var(--faint);
    margin-left: auto; border: 1px solid var(--hairline);
    padding: 2px 7px; border-radius: 20px;
  }
  .node-title { font-size: 15.5px; font-weight: 580; letter-spacing: -.01em; margin: 0; }

  .wires { display: flex; flex-direction: column; gap: 7px; margin-top: 12px; }
  .wire-row { display: flex; align-items: baseline; gap: 8px; font-size: 12px; }
  .wire-key { color: var(--faint); min-width: 62px; flex: 0 0 auto; }
  .chips { display: flex; flex-wrap: wrap; gap: 5px; }
  .chip {
    font-family: var(--mono); font-size: 11px; color: var(--muted);
    background: var(--surface-2); border: 1px solid var(--hairline-2);
    padding: 2px 7px; border-radius: 6px; white-space: nowrap;
  }
  .chip.none { border-style: dashed; color: var(--faint); }

  /* ---- data panels ---- */
  .panels { border-top: 1px solid var(--hairline-2); background: var(--surface-2); }
  .panel + .panel { border-top: 1px solid var(--hairline-2); }
  .panel-btn {
    width: 100%; text-align: left; cursor: pointer; background: none; border: 0;
    font-family: var(--sans); color: var(--ink); font-size: 12.5px;
    padding: 11px 17px; display: flex; align-items: center; gap: 10px;
  }
  .panel-btn:hover { background: rgba(31,111,107,.05); }
  .panel-btn .caret { color: var(--faint); transition: transform .18s ease; font-size: 10px; }
  .panel[open-state="1"] .caret { transform: rotate(90deg); }
  .panel-btn .lbl { font-weight: 600; }
  .panel-btn .cnt { color: var(--faint); font-weight: 400; }
  .panel-btn .more { margin-left: auto; color: var(--accent-ink); font-weight: 500; }
  .panel-body { display: none; padding: 2px 17px 15px; }
  .panel[open-state="1"] .panel-body { display: block; }
  .panel[open-state="1"] .panel-btn .more { visibility: hidden; }

  .file { margin-top: 10px; }
  .file:first-child { margin-top: 4px; }
  .file-name { font-family: var(--mono); font-size: 11px; color: var(--muted); margin-bottom: 5px; }
  pre.code {
    margin: 0; font-family: var(--mono); font-size: 11.5px; line-height: 1.55;
    background: var(--surface); border: 1px solid var(--hairline-2);
    border-radius: 8px; padding: 11px 12px; overflow: auto; max-height: 340px;
    color: var(--ink); white-space: pre;
  }
  .file img { max-width: 100%; border-radius: 8px; border: 1px solid var(--hairline-2); }
  .binary { font-size: 12px; color: var(--muted); font-style: italic; }
  .trunc { font-size: 11px; color: var(--faint); margin-top: 4px; }

  .empty { color: var(--muted); font-size: 13px; }

  @media (max-width: 560px) {
    .md-sec.lead { font-size: 16.5px; padding: 14px 16px 16px; }
    .node { width: 100%; }
    .idchip { display: none; }
  }
</style>
</head>
<body>
<main class="wrap">
  <p class="eyebrow"><span class="dot"></span>Grammatical analysis experiment</p>
  <h1 class="query" id="query"></h1>

  <div id="answer-slot"></div>
  <div id="interp-slot"></div>

  <hr class="rule">
  <p class="section-title">Experiment plan</p>
  <div class="graph">
    <svg class="edges" id="edges" aria-hidden="true">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7"
                markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="var(--edge)"></path>
        </marker>
        <marker id="arrow-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7"
                markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="var(--edge-active)"></path>
        </marker>
      </defs>
    </svg>
    <div class="layers" id="layers"></div>
  </div>
</main>

<script>
const DATA = __DATA__;

const esc = (s) => String(s).replace(/[&<>"']/g, c => (
  {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

function fmtBytes(n){
  if (n == null) return "";
  if (n < 1024) return n + " B";
  if (n < 1048576) return (n/1024).toFixed(1) + " KB";
  return (n/1048576).toFixed(1) + " MB";
}

/* ---- header ---- */
document.getElementById("query").textContent = DATA.query || "(no query provided)";

const answerSlot = document.getElementById("answer-slot");
if (DATA.answer && DATA.answer.trim()){
  // answer_html is produced server-side from Markdown, with all text escaped.
  answerSlot.innerHTML =
    '<div class="answer-head">' +
      '<p class="answer-label">Answer</p>' +
      '<button class="tool-btn" id="src-btn" aria-pressed="false">Show Markdown</button>' +
      '<button class="tool-btn" id="copy-btn">Copy Markdown</button>' +
    '</div>' +
    '<div class="answer-wrap" id="answer-wrap">' +
      '<div class="answer md">' + (DATA.answer_html || esc(DATA.answer)) + '</div>' +
      '<pre class="code answer-src">' + esc(DATA.answer) + '</pre>' +
    '</div>';

  const srcBtn = document.getElementById("src-btn");
  srcBtn.addEventListener("click", () => {
    const on = document.getElementById("answer-wrap").classList.toggle("show-src");
    srcBtn.setAttribute("aria-pressed", on ? "true" : "false");
    srcBtn.textContent = on ? "Show formatted" : "Show Markdown";
    requestAnimationFrame(layoutEdges);
  });
  const copyBtn = document.getElementById("copy-btn");
  copyBtn.addEventListener("click", () => {
    const done = (msg) => { copyBtn.textContent = msg;
                            setTimeout(() => { copyBtn.textContent = "Copy Markdown"; }, 1600); };
    if (navigator.clipboard) navigator.clipboard.writeText(DATA.answer).then(() => done("Copied"), () => done("Copy failed"));
    else done("Copy failed");
  });
} else {
  answerSlot.innerHTML =
    '<p class="answer-label">Answer</p>' +
    '<div class="answer pending">No final answer recorded yet — the last step has not produced a result.</div>';
}

if ((DATA.interpretation && DATA.interpretation.trim()) || (DATA.assumptions||[]).length){
  let h = '<details class="interp"><summary>Interpretation & assumptions</summary>';
  if (DATA.interpretation) h += '<p style="margin:8px 0 0">' + esc(DATA.interpretation) + '</p>';
  if ((DATA.assumptions||[]).length){
    h += '<ul>' + DATA.assumptions.map(a => '<li>' + esc(a) + '</li>').join('') + '</ul>';
  }
  h += '</details>';
  document.getElementById("interp-slot").innerHTML = h;
}

/* ---- render one embedded file ---- */
function renderFile(f){
  if (!f) return "";
  let inner = "";
  if (f.kind === "json"){
    inner = '<pre class="code">' + esc(JSON.stringify(f.data, null, 2)) + '</pre>';
  } else if (f.kind === "text"){
    inner = '<pre class="code">' + esc(f.text) + '</pre>';
    if (f.note) inner += '<div class="trunc">' + esc(f.note) + '</div>';
    if (f.truncated) inner += '<div class="trunc">Truncated — file is ' + fmtBytes(f.size) + '.</div>';
  } else if (f.kind === "image"){
    inner = '<img src="' + f.data_uri + '" alt="' + esc(f.name) + '">';
  } else {
    inner = '<div class="binary">Binary file (' + fmtBytes(f.size) + ') — not embedded.</div>';
  }
  return '<div class="file"><div class="file-name">' + esc(f.name) + '</div>' + inner + '</div>';
}

/* ---- collapsible data panel ---- */
function panel(label, files){
  const list = files.filter(Boolean);
  const count = list.length;
  const body = count ? list.map(renderFile).join("")
                     : '<div class="empty">No ' + label.toLowerCase() + ' recorded.</div>';
  return (
    '<div class="panel" open-state="0">' +
      '<button class="panel-btn" ' + (count ? '' : 'disabled ') + 'onclick="togglePanel(this)">' +
        '<span class="caret">▶</span>' +
        '<span class="lbl">' + label + '</span>' +
        '<span class="cnt">' + (count ? count + (count>1?" files":" file") : "none") + '</span>' +
        (count ? '<span class="more">Show more</span>' : '') +
      '</button>' +
      '<div class="panel-body">' + body + '</div>' +
    '</div>'
  );
}

function togglePanel(btn){
  const p = btn.closest(".panel");
  p.setAttribute("open-state", p.getAttribute("open-state") === "1" ? "0" : "1");
  requestAnimationFrame(layoutEdges);
}

/* ---- chips for plan-level wiring ---- */
function chipRow(key, items){
  const chips = items.length
    ? items.map(x => '<span class="chip">' + esc(x) + '</span>').join("")
    : '<span class="chip none">—</span>';
  return '<div class="wire-row"><span class="wire-key">' + key + '</span>' +
         '<span class="chips">' + chips + '</span></div>';
}

/* ---- build a node ---- */
function nodeHTML(s){
  const f = s.files || {};
  return (
    '<article class="node" id="node-' + esc(s.id) + '" data-id="' + esc(s.id) + '">' +
      '<div class="node-head">' +
        '<div class="node-top">' +
          '<span class="comp">' + esc(s.component || "—") + '</span>' +
          '<span class="idchip">' + esc(s.id) + '</span>' +
        '</div>' +
        '<h3 class="node-title">' + esc(s.title) + '</h3>' +
        '<div class="wires">' +
          chipRow("consumes", s.inputs || []) +
          chipRow("produces", s.outputs || []) +
        '</div>' +
      '</div>' +
      '<div class="panels">' +
        panel("Inputs", [f.input]) +
        panel("Outputs", [f.result].concat(f.intermediate || [])) +
      '</div>' +
    '</article>'
  );
}

/* ---- lay out nodes by layer ---- */
const layersEl = document.getElementById("layers");
const byLayer = {};
DATA.steps.forEach(s => { (byLayer[s.layer] = byLayer[s.layer] || []).push(s); });
Object.keys(byLayer).map(Number).sort((a,b)=>a-b).forEach(L => {
  const row = document.createElement("div");
  row.className = "layer";
  row.innerHTML = byLayer[L].map(nodeHTML).join("");
  layersEl.appendChild(row);
});

/* ---- draw dependency edges ---- */
const svg = document.getElementById("edges");
const graphEl = document.querySelector(".graph");
const edgePaths = [];

DATA.edges.forEach(([from, to]) => {
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("fill", "none");
  p.setAttribute("stroke", "var(--edge)");
  p.setAttribute("stroke-width", "1.5");
  p.setAttribute("marker-end", "url(#arrow)");
  p.dataset.from = from; p.dataset.to = to;
  svg.appendChild(p);
  edgePaths.push(p);
});

function centerBottom(el, base){
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width/2 - base.left, y: r.bottom - base.top };
}
function centerTop(el, base){
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width/2 - base.left, y: r.top - base.top };
}

function layoutEdges(){
  const base = graphEl.getBoundingClientRect();
  svg.setAttribute("width", base.width);
  svg.setAttribute("height", base.height);
  svg.setAttribute("viewBox", "0 0 " + base.width + " " + base.height);

  // spread parallel edges arriving at / leaving a node so they don't overlap
  const outCount = {}, inCount = {}, outIdx = {}, inIdx = {};
  DATA.edges.forEach(([f,t]) => { outCount[f]=(outCount[f]||0)+1; inCount[t]=(inCount[t]||0)+1; });

  edgePaths.forEach(p => {
    const a = document.getElementById("node-" + p.dataset.from);
    const b = document.getElementById("node-" + p.dataset.to);
    if (!a || !b) { p.setAttribute("d",""); return; }

    const oi = (outIdx[p.dataset.from] = (outIdx[p.dataset.from]||0)) ; outIdx[p.dataset.from]++;
    const ii = (inIdx[p.dataset.to] = (inIdx[p.dataset.to]||0)); inIdx[p.dataset.to]++;
    const oSpread = (outCount[p.dataset.from]-1);
    const iSpread = (inCount[p.dataset.to]-1);
    const oOff = (oi - oSpread/2) * 26;
    const iOff = (ii - iSpread/2) * 26;

    const s = centerBottom(a, base); s.x += oOff;
    const e = centerTop(b, base);    e.x += iOff;
    const dy = Math.max(28, (e.y - s.y));
    // bow multi-layer skip edges outward a touch
    const span = Math.abs((b.getBoundingClientRect().top) - (a.getBoundingClientRect().bottom));
    const bow = span > dy * 1.4 ? Math.min(60, span*0.12) : 0;
    const c1 = { x: s.x + bow, y: s.y + dy*0.42 };
    const c2 = { x: e.x + bow, y: e.y - dy*0.42 };
    p.setAttribute("d",
      "M " + s.x + " " + (s.y+2) +
      " C " + c1.x + " " + c1.y + " " + c2.x + " " + c2.y + " " + e.x + " " + (e.y-8));
  });
}

/* ---- hover: light up a node's dependency edges & neighbours ---- */
function setHighlight(id, on){
  const related = new Set();
  edgePaths.forEach(p => {
    const hit = p.dataset.from === id || p.dataset.to === id;
    if (hit){
      p.setAttribute("stroke", on ? "var(--edge-active)" : "var(--edge)");
      p.setAttribute("stroke-width", on ? "2" : "1.5");
      p.setAttribute("marker-end", on ? "url(#arrow-active)" : "url(#arrow)");
      related.add(p.dataset.from); related.add(p.dataset.to);
    }
  });
  if (on){
    related.add(id);
    document.querySelectorAll(".node").forEach(n =>
      n.classList.toggle("dim", !related.has(n.dataset.id)));
    const self = document.getElementById("node-" + id);
    if (self) self.classList.add("lit");
  } else {
    document.querySelectorAll(".node").forEach(n => { n.classList.remove("dim","lit"); });
  }
}
document.querySelectorAll(".node").forEach(n => {
  n.addEventListener("mouseenter", () => setHighlight(n.dataset.id, true));
  n.addEventListener("mouseleave", () => setHighlight(n.dataset.id, false));
});

/* ---- keep edges aligned ---- */
window.addEventListener("load", layoutEdges);
window.addEventListener("resize", layoutEdges);
if (window.ResizeObserver){
  new ResizeObserver(layoutEdges).observe(layersEl);
}
layoutEdges();
setTimeout(layoutEdges, 60);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def write_visualization(experiment_dir: str | os.PathLike,
                        output_path: str | os.PathLike | None = None) -> Path:
    data = collect(experiment_dir)
    out = Path(output_path) if output_path else Path(experiment_dir) / "experiment_visualization.html"
    out.write_text(render_html(data), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", help="Path to the experiment directory", default="debug_new")
    parser.add_argument("-o", "--output", default=None,
                        help="Output HTML path (default: <experiment_dir>/experiment_visualization.html)")
    args = parser.parse_args(argv)
    try:
        out = write_visualization(args.experiment_dir, args.output)
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
