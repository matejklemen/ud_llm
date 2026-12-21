"""On-disk cache of the reference embeddings: a readable index + raw vectors.

Default location: a directory next to the reference database, e.g.
``references.json`` -> ``references.embeddings/``::

    references.embeddings/
      index.json                          readable: what is cached, and where
      <model>-<hash>.f64                  the vectors of one model: raw numbers

``index.json``::

    {
      "format": 2,
      "dtype": "float64",            8-byte IEEE 754 floats ...
      "byte_order": "little",        ... least significant byte first
      "models": {
        "<embedding model id>": {
          "file": "<model>-<hash>.f64",
          "dim": 1536,                       numbers per vector
          "rows": [                          row i = bytes [i*dim*8, (i+1)*dim*8) of the file
            {"key": "<sha256 of the embedded text>", "title": "Null subjects in Italian syntax"},
            ...
          ]
        }
      }
    }

* Vectors are stored bit for bit as the embedder returned them (64-bit floats,
  what Python uses), so cached and freshly computed scores are identical. A
  vector file is about 8 bytes per number, a third of the same data as JSON text,
  and is read in one go. With numpy: ``numpy.fromfile(path, "<f8").reshape(-1, dim)``.
* Keys are fingerprints of the embedded text (see references.reference_text), so
  editing a reference's title/author/summary re-embeds just that reference, and
  vectors of references that were removed are dropped when the cache is saved.
  Titles in the index are only there for people reading it.
* Each embedding model has its own vector file: vectors of different models are
  never mixed. The model id comes from embeddings.embedder_id (or is given).
* Files are replaced atomically. A model whose vector file does not match its
  index (missing, wrong size) or an unreadable index is ignored and rebuilt; if
  the cache cannot be written the vectors are simply not cached.

Delete the directory to force all references to be embedded again.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from array import array
from typing import Any, Dict, Iterable, List, Optional

FORMAT = 2
DTYPE = "float64"
_TYPECODE = "d"  # array typecode of float64
_ITEMSIZE = 8
INDEX_FILE = "index.json"
SUFFIX = ".embeddings"


def default_cache_path(references_path: str) -> str:
    """``references.json`` -> ``references.embeddings`` (a directory next to it)."""
    root, ext = os.path.splitext(references_path)
    return (root if ext.lower() == ".json" else references_path) + SUFFIX


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def vector_file_name(model_id: str) -> str:
    """A file-system-safe, unique file name for a model's vectors."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_")[:60] or "model"
    return f"{slug}-{hashlib.sha256(model_id.encode('utf-8')).hexdigest()[:8]}.f64"


def _to_little_endian(values: array) -> array:
    if sys.byteorder != "little":
        values = array(_TYPECODE, values)
        values.byteswap()
    return values


def read_vectors(path: str, dim: int, rows: int) -> List[List[float]]:
    """Read ``rows`` vectors of ``dim`` float64 numbers (little-endian)."""
    values = array(_TYPECODE)
    with open(path, "rb") as fh:
        values.fromfile(fh, rows * dim)
    if sys.byteorder != "little":
        values.byteswap()
    return [values[i * dim:(i + 1) * dim].tolist() for i in range(rows)]


def _write_atomic(path: str, write: Any, mode: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp.", suffix=os.path.basename(path))
    try:
        with os.fdopen(fd, mode, **({"encoding": "utf-8"} if "b" not in mode else {})) as fh:
            write(fh)
        os.replace(tmp, path)  # readers never see a half-written file
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


class VectorCache:
    """The vectors of one embedding model in a cache directory."""

    def __init__(self, path: str, model_id: str) -> None:
        self.path = path  # the directory
        self.model_id = model_id
        self._index: Dict[str, Any] = {}  # models in index.json (as read), for writing back
        self.vectors: Dict[str, List[float]] = {}  # this model's vectors, by text key
        self.labels: Dict[str, str] = {}
        self._read()

    @property
    def index_path(self) -> str:
        return os.path.join(self.path, INDEX_FILE)

    def _read(self) -> None:
        if not os.path.isfile(self.index_path):
            return
        try:
            with open(self.index_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("format") != FORMAT or data.get("dtype") != DTYPE or not isinstance(data.get("models"), dict):
                raise ValueError(f"unsupported cache format {data.get('format')!r}/{data.get('dtype')!r}")
        except (OSError, ValueError, AttributeError) as e:
            print(f"\tfurther_reading: ignoring the unreadable vector cache '{self.path}' ({e}); it will be rebuilt.")
            return
        self._index = data["models"]
        entry = self._index.get(self.model_id)
        if not entry:
            return
        try:
            dim, rows = int(entry["dim"]), entry["rows"]
            file = os.path.join(self.path, entry["file"])
            if os.path.getsize(file) != dim * len(rows) * _ITEMSIZE:
                raise ValueError(f"'{entry['file']}' does not hold {len(rows)} vectors of {dim} numbers")
            for row, vector in zip(rows, read_vectors(file, dim, len(rows))):
                self.vectors[row["key"]] = vector
                if row.get("title"):
                    self.labels[row["key"]] = row["title"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"\tfurther_reading: ignoring cached vectors of '{self.model_id}' ({e}); they will be rebuilt.")
            self.vectors, self.labels = {}, {}

    def get(self, key: str) -> Optional[List[float]]:
        return self.vectors.get(key)

    def put(self, key: str, vector: List[float], label: Optional[str] = None) -> None:
        self.vectors[key] = [float(x) for x in vector]
        if label:
            self.labels[key] = str(label)

    def save(self, keep: Iterable[str]) -> bool:
        """Write this model's vectors for ``keep`` (the current references, in that
        order) and update the index. Returns False (with a message) if the cache
        cannot be written."""
        keys = [k for k in dict.fromkeys(keep) if k in self.vectors]
        dims = {len(self.vectors[k]) for k in keys}
        if len(dims) > 1:
            print(f"\tfurther_reading: vectors of '{self.model_id}' have different lengths {sorted(dims)}; not cached.")
            return False
        dim = dims.pop() if dims else 0
        file = vector_file_name(self.model_id)
        values = array(_TYPECODE)
        for k in keys:
            values.extend(self.vectors[k])
        entry = {"file": file, "dim": dim, "rows": [{"key": k, "title": self.labels.get(k, "")} for k in keys]}
        index = {"format": FORMAT, "dtype": DTYPE, "byte_order": "little", "models": {**self._index, self.model_id: entry}}
        try:
            os.makedirs(self.path, exist_ok=True)
            _write_atomic(os.path.join(self.path, file), lambda fh: _to_little_endian(values).tofile(fh), "wb")
            _write_atomic(self.index_path, lambda fh: json.dump(index, fh, indent=1, ensure_ascii=False), "w")
        except OSError as e:
            print(f"\tfurther_reading: could not write the vector cache '{self.path}' ({e}); vectors are not cached.")
            return False
        self._index = index["models"]
        self.vectors = {k: self.vectors[k] for k in keys}
        return True
