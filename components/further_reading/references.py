"""The reference database: what a reference is and what of it is searched.

The database is a JSON list of {"author", "title", "summary", ...} objects (or a
dict holding such a list); entries without a title are ignored. Extra fields are
kept and returned as they are.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

DEFAULT_REFERENCES_PATH = "references.json"


def load_references(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    return [r for r in data if isinstance(r, dict) and r.get("title")]


def reference_text(ref: Dict[str, Any]) -> str:
    """What is embedded for a reference (change this to search other fields)."""
    return f"{ref.get('title', '')}\n{ref.get('author', '')}\n{ref.get('summary', '')}"
