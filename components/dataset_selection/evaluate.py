"""Offline evaluation of dataset_selection (was the __main__ of dataset_selection_component.py).

For every query template x language, run the selection and compare it with the
constraint ranking (most sentences, then most genres). Writes one JSON line per
query and prints the accuracy.

    python -m components.dataset_selection.evaluate --model openai/gpt-5-nano --limit 10
    python -m components.dataset_selection.evaluate --prompt my_prompts/task.txt my_prompts/constraints.txt
"""
from __future__ import annotations

import argparse
import json
from typing import List, Optional

from ..prompting import PromptSource

from llm_backends import LLMClient, MirascopeLLM

from .metadata import DEFAULT_METADATA_PATH, TreebankCatalog
from .selection import DatasetSelectionError, select_treebanks

DEFAULT_TEMPLATES = [
    "What is the dominant word order in the {language_name} language?",
    "What is the most common lemma in the {language_name} language?",
]


def evaluate(
    llm: LLMClient,
    catalog: TreebankCatalog,
    *,
    templates: List[str] = DEFAULT_TEMPLATES,
    limit: Optional[int] = None,
    out_path: str = "preds_dataset_selection.jsonl",
    prompt: Optional[PromptSource] = None,
) -> float:
    languages = catalog.languages()[:limit] if limit else catalog.languages()
    n = correct = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for template in templates:
            for lang in languages:
                query = template.format(language_name=lang)
                expected = catalog.default_choice(lang)
                record = {"query_template": template, "query": query,
                          "correct_answer": {lang: [expected.name_long]} if expected else {}}
                try:
                    result = select_treebanks(query, llm, catalog, prompt=prompt)
                    pred = {}
                    for s in result.selections:
                        pred.setdefault(s.language, []).append(s.treebank)
                    record.update(generated_code=result.code, pred_answer=pred, attempts=len(result.attempts),
                                  prompts=[p.model_dump() for p in result.prompts])
                except DatasetSelectionError as e:
                    record.update(generated_code=None, pred_answer=None, error=str(e))
                ok = record["pred_answer"] == record["correct_answer"]
                n, correct = n + 1, correct + ok
                record["correct"] = ok
                print(f"[{'ok' if ok else 'XX'}] {query} -> {record['pred_answer']}")
                print(json.dumps(record, ensure_ascii=False), file=fh)
    accuracy = correct / n if n else 0.0
    print(f"Accuracy: {correct}/{n} = {accuracy:.3f} (predictions in '{out_path}')")
    return accuracy


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai/gpt-5-nano")
    ap.add_argument("--metadata", default=DEFAULT_METADATA_PATH)
    ap.add_argument("--limit", type=int, default=None, help="only the first N languages")
    ap.add_argument("--out", default="preds_dataset_selection.jsonl")
    ap.add_argument("--prompt", nargs="+", default=None,
                    help="custom main prompt: .txt file(s) or a directory of parts, joined in order")
    args = ap.parse_args()
    catalog = TreebankCatalog.from_file(args.metadata, data_root=None)
    evaluate(MirascopeLLM(args.model), catalog, limit=args.limit, out_path=args.out, prompt=args.prompt)


if __name__ == "__main__":
    main()
