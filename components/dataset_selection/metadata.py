"""The UD treebank catalogue: what treebanks exist, and where they are on disk.

Everything that reads ``ud_treebank_metadata.json`` or looks for a treebank's
CoNLL-U files goes through here, so a change of metadata format or data layout
is a change to this file only.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional

from ..treebanks import DEFAULT_UD_ROOT, treebank_file  # noqa: F401  (re-exported)

DEFAULT_METADATA_PATH = "ud_treebank_metadata.json"


@dataclass(frozen=True)
class TreebankInfo:
    """One treebank, as listed in the UD metadata."""

    language: str
    name_long: str  # the treebank id used everywhere, e.g. "UD_Slovenian-SSJ"
    name_short: str
    num_sentences: int
    num_tokens: int
    genres: tuple
    annotations: tuple

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["genres"], d["annotations"] = list(self.genres), list(self.annotations)
        return d


def load_metadata(path: str = DEFAULT_METADATA_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


class TreebankCatalog:
    """Read-only view of the UD metadata plus the local data directory.

    ``raw`` is the metadata dict exactly as the generated ``select_treebank``
    function receives it: {language name: {"language_family", "treebanks", ...}}.
    """

    def __init__(self, metadata: Dict[str, Any], data_root: Optional[str] = DEFAULT_UD_ROOT) -> None:
        self.raw = metadata
        self.data_root = data_root
        self._by_language: Dict[str, List[TreebankInfo]] = {}
        self._by_name: Dict[str, TreebankInfo] = {}
        for lang, lang_meta in metadata.items():
            infos = [self._info(lang, tb) for tb in (lang_meta or {}).get("treebanks", []) or []]
            infos = [i for i in infos if i is not None]
            self._by_language[lang] = infos
            for info in infos:
                self._by_name[info.name_long.lower()] = info
        self._lang_lookup = {lang.lower(): lang for lang in metadata}

    @classmethod
    def from_file(
        cls, path: str = DEFAULT_METADATA_PATH, data_root: Optional[str] = DEFAULT_UD_ROOT
    ) -> "TreebankCatalog":
        return cls(_cached_metadata(os.path.abspath(path)), data_root=data_root)

    @staticmethod
    def _info(language: str, tb: Dict[str, Any]) -> Optional[TreebankInfo]:
        if not isinstance(tb, dict) or not tb.get("name_long"):
            return None
        stats = tb.get("statistics") or {}
        return TreebankInfo(
            language=language,
            name_long=str(tb["name_long"]),
            name_short=str(tb.get("name_short") or ""),
            num_sentences=int(stats.get("num_sentences") or 0),
            num_tokens=int(stats.get("num_tokens") or 0),
            genres=tuple(tb.get("genres") or ()),
            annotations=tuple(tb.get("annotations") or ()),
        )

    # ---- languages ---------------------------------------------------------
    def languages(self) -> List[str]:
        return list(self.raw)

    def language_families(self) -> List[str]:
        return sorted({str(m.get("language_family")) for m in self.raw.values() if m and m.get("language_family")})

    def canonical_language(self, name: str) -> Optional[str]:
        """The metadata's spelling of a language name (case-insensitive), or None."""
        return self._lang_lookup.get(str(name).strip().lower())

    # ---- treebanks ---------------------------------------------------------
    def treebanks(self, language: str) -> List[TreebankInfo]:
        lang = self.canonical_language(language)
        return list(self._by_language.get(lang, [])) if lang else []

    def find(self, name: str, language: Optional[str] = None) -> Optional[TreebankInfo]:
        """A treebank by its long name ("UD_Slovenian-SSJ"); within ``language``
        the short name ("SSJ") is accepted too. Case-insensitive."""
        key = str(name).strip().lower()
        info = self._by_name.get(key)
        if info is None and language:
            info = next((t for t in self.treebanks(language) if t.name_short.lower() == key), None)
        if info is not None and language and info.language != self.canonical_language(language):
            return None
        return info

    def default_choice(self, language: str) -> Optional[TreebankInfo]:
        """The treebank the selection constraints prefer: most sentences, then most genres."""
        ranked = sorted(self.treebanks(language), key=lambda t: (-t.num_sentences, -len(t.genres)))
        return ranked[0] if ranked else None

    # ---- local data --------------------------------------------------------
    def local_path(self, name_long: str) -> Optional[str]:
        """The CoNLL-U file code_generation/code_execution will read, if present."""
        return treebank_file(self.data_root, name_long) if self.data_root else None

    def language_code(self, name_long: str) -> Optional[str]:
        """The UD language code, read from the file name ("sl_ssj-ud-train.conllu" -> "sl").
        Only known when the treebank is available locally."""
        path = self.local_path(name_long)
        if not path:
            return None
        stem = os.path.basename(path).split("-", 1)[0]  # "sl_ssj"
        return stem.split("_", 1)[0] or None


@lru_cache(maxsize=4)
def _cached_metadata(abs_path: str) -> Dict[str, Any]:
    return load_metadata(abs_path)
