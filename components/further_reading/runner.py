"""Adapter between the plan executor and the reference search.

The only file of this component that knows about PlanStep / ExecutionContext.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from ..common import ComponentRunner, route_outputs, write_json
from ..embeddings import Embedder, OpenAIEmbedder
from .references import DEFAULT_REFERENCES_PATH
from .retrieval import AUTO, CacheSetting, ReferenceIndex, query_text, search_references

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep


def make_further_reading_runner(
    *,
    references_path: Optional[str] = DEFAULT_REFERENCES_PATH,
    embedder: Optional[Embedder] = None,
    top_k: int = 5,
    min_score: Optional[float] = None,
    max_query_chars: int = 8000,
    embedding_cache: CacheSetting = AUTO,
    embedding_model_id: Optional[str] = None,
    experiment_dir: Optional[str] = None,
) -> ComponentRunner:
    """further_reading: retrieve verified references relevant to the analysis.

    The database is loaded on the first run and reused by every later step. Its
    vectors are cached on disk (``embedding_cache``: "auto" = the directory
    ``<database>.embeddings/`` next to the database, another directory, or None
    to disable; see vector_cache.py), so only new or changed references are embedded.
    ``embedding_model_id`` names the model in the cache when the embedder has
    no ``model`` / ``cache_id`` attribute. The search text is all of the step's inputs (typically the
    query and the operationalized spec). ``top_k`` / ``min_score`` can be
    overridden per step via ``step.parameters``. Outputs: report-typed outputs
    get the report, all others the list of references. Writes
    ``further_reading_<step>.json`` (report and the titles found).
    """
    emb = embedder or OpenAIEmbedder()
    cache: Dict[str, ReferenceIndex] = {}

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        if "index" not in cache:
            cache["index"] = ReferenceIndex.from_file(
                references_path, emb, cache_path=embedding_cache, model_id=embedding_model_id
            )
        params = getattr(step, "parameters", None) or {}
        result = search_references(
            cache["index"], query_text(inputs, max_query_chars),
            top_k=int(params.get("top_k", top_k)), min_score=params.get("min_score", min_score),
        )
        write_json(experiment_dir, f"further_reading_{step.id}.json", {
            **result.report.model_dump(),
            "found": [{"title": r.get("title"), "score": r.get("score")} for r in result.references],
        })
        return route_outputs(step, result=result.references, report=result.report.model_dump())

    return run
