"""further_reading: retrieve verified references relevant to the analysis.

Only database entries are returned (semantic search with an embedding model); no
language model writes or edits anything.

Where to change what:
    spec.py         how the planner describes the component
    references.py   the database format and what of a reference is searched
    retrieval.py    ranking (cosine similarity, top_k, min_score), the search text
    vector_cache.py the on-disk cache of reference vectors (<database>.embeddings/:
                    a readable index.json + raw float64 vector files)
    schemas.py      result models (API / UI shape)
    runner.py       wiring into the plan executor

The embedder (OpenAIEmbedder, or any object with .embed / callable) is shared:
components/embeddings.py.

Typical use outside the executor::

    from components.further_reading import find_references

    result = find_references("subject omission in Slovenian", references_path="references.json")
    result.references   # [{"author", "title", "summary", "score"}, ...]
"""
from .references import DEFAULT_REFERENCES_PATH, load_references, reference_text
from .retrieval import ReferenceIndex, find_references, query_text, search_references
from .runner import make_further_reading_runner
from .schemas import ReadingReport, ReadingRequest, ReadingResult
from .spec import NAME, SPEC
from .vector_cache import VectorCache, default_cache_path

__all__ = [
    "NAME",
    "SPEC",
    "DEFAULT_REFERENCES_PATH",
    "load_references",
    "reference_text",
    "ReferenceIndex",
    "find_references",
    "query_text",
    "search_references",
    "ReadingReport",
    "ReadingRequest",
    "ReadingResult",
    "make_further_reading_runner",
    "VectorCache",
    "default_cache_path",
]
