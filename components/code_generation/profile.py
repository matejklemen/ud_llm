"""The DATA PROFILE: what the treebanks actually contain, as shown to the model.

Value inventories (with counts) and one token-level sentence, so the model
writes conditions against real values. This summary is all of the data that is
sent to the model; the treebanks themselves never leave the machine.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

NO_DATA = "(no treebank data available for a test run)"


def data_profile(treebanks: List[Dict[str, Any]], top: int = 25) -> str:
    if not treebanks:
        return NO_DATA
    lines: List[str] = []
    for tb in treebanks:
        sents = tb["treebank_data"]
        upos, deprel, feats = Counter(), Counter(), Counter()
        n_words = n_mwt = 0
        for sent in sents:
            for tok in sent:
                if not isinstance(tok["id"], int):
                    n_mwt += 1
                    continue
                n_words += 1
                upos[tok.get("upos")] += 1
                deprel[tok.get("deprel")] += 1
                for k, v in (tok.get("feats") or {}).items():
                    feats[f"{k}={v}"] += 1

        def fmt(c: Counter) -> str:
            return ", ".join(f"{k} ({n})" for k, n in c.most_common(top))

        lines.append(
            f"## Treebank {tb['id']} (language '{tb['language']}'): {len(sents)} sentences, "
            f"{n_words} words, {n_mwt} multiword-token/empty-node rows"
        )
        lines.append(f"UPOS: {fmt(upos)}")
        lines.append(f"DEPREL: {fmt(deprel)}")
        lines.append(f"FEATS (top {top} of {len(feats)}): {fmt(feats)}")
        demo = next((s for s in sents if 6 <= len(s) <= 14 and any(not isinstance(t["id"], int) for t in s)), None)
        demo = demo or next((s for s in sents if 6 <= len(s) <= 14), sents[0] if sents else None)
        if demo is not None:
            meta = getattr(demo, "metadata", {}) or {}
            lines.append(f"Example sentence, exactly as solve() receives it (metadata={dict(meta)!r}):")
            lines += [f"  {dict(tok)!r}" for tok in demo]
    return "\n".join(lines)
