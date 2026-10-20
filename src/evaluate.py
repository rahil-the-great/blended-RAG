"""Retrieval evaluation against manually labelled source paths."""
from __future__ import annotations

import json
from pathlib import Path

try:
    from .search import search
except ImportError:
    from search import search


def evaluate(database: Path, questions: Path, modes=("bm25", "dense", "hybrid"), k=5):
    cases = json.loads(questions.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("Empty evaluation set")
    output = {}
    for mode in modes:
        found, reciprocal, details = 0, 0.0, []
        for case in cases:
            hits = search(database, case["question"], mode=mode, k=k)
            position = next((i for i, hit in enumerate(hits, 1)
                             if hit["path"] in case["relevant_paths"]), None)
            found += position is not None
            reciprocal += 1 / position if position else 0
            details.append({"question": case["question"], "first_relevant_rank": position,
                            "retrieved_paths": [hit["path"] for hit in hits]})
        output[mode] = {f"recall@{k}": round(found / len(cases), 4),
                        f"mrr@{k}": round(reciprocal / len(cases), 4),
                        "questions": len(cases), "details": details}
    return output
