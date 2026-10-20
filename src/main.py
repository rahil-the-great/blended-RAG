"""One CLI for ingestion, indexing, asking and evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from . import answer as answering, corpus, evaluate as evaluation, search
except ImportError:
    import answer as answering
    import corpus
    import evaluate as evaluation
    import search


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evidence-backed Kubernetes documentation search")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="clone official docs and create chunks JSONL")
    ingest.add_argument("--checkout", type=Path, default=Path("data/kubernetes-website"))
    ingest.add_argument("--output", type=Path, default=Path("data/chunks.jsonl"))
    ingest.add_argument("--ref", default=corpus.PINNED_COMMIT, help="Kubernetes website commit or branch")
    ingest.add_argument("--limit", type=int, help="document cap for quick smoke runs; omit for full corpus")
    index = sub.add_parser("index", help="build keyword and dense indexes")
    index.add_argument("--corpus", type=Path, default=Path("data/chunks.jsonl"))
    index.add_argument("--database", type=Path, default=Path("data/kubernetes.sqlite"))
    index.add_argument("--lexical-only", action="store_true", help="fast baseline with no model download")
    index.add_argument("--model", default=search.DEFAULT_MODEL)
    ask = sub.add_parser("ask", help="search and optionally generate cited answer")
    ask.add_argument("question")
    ask.add_argument("--database", type=Path, default=Path("data/kubernetes.sqlite"))
    ask.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ask.add_argument("--k", type=int, default=5)
    ask.add_argument("--path-prefix", help="restrict to source path prefix")
    ask.add_argument("--chat-url", help="OpenAI-compatible base URL; e.g. http://localhost:11434/v1")
    ask.add_argument("--chat-model")
    test = sub.add_parser("evaluate", help="measure Recall@k and MRR@k")
    test.add_argument("--database", type=Path, default=Path("data/kubernetes.sqlite"))
    test.add_argument("--questions", type=Path, default=Path("data/eval_questions.json"))
    test.add_argument("--lexical-only", action="store_true")
    test.add_argument("--k", type=int, default=5)
    args = parser.parse_args(argv)
    if args.command == "ingest":
        commit = corpus.fetch(args.checkout, args.ref)
        result = {**corpus.write_jsonl(args.checkout, args.output, args.limit), "source_commit": commit}
        args.output.with_suffix(".manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    elif args.command == "index":
        result = search.build(args.corpus, args.database, not args.lexical_only, args.model)
    elif args.command == "ask":
        hits = search.search(args.database, args.question, args.mode, args.k, path_prefix=args.path_prefix)
        result = answering.answer(args.question, hits, endpoint=args.chat_url, model=args.chat_model)
    else:
        result = evaluation.evaluate(args.database, args.questions,
                                     modes=("bm25",) if args.lexical_only else ("bm25", "dense", "hybrid"), k=args.k)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
