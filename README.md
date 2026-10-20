# Problem 2.2: Blended RAG Pipeline

## Kubernetes documentation troubleshooting

This project searches the **official Kubernetes English documentation**. It indexes real
Markdown pages at scale and answers operational questions with traceable source excerpts.
The default retrieval pipeline combines SQLite FTS5/BM25 exact-word search and pretrained
embedding search using reciprocal rank fusion (RRF). Neither model training nor a GPU is
required. The answer writer is optional: supply an OpenAI-compatible chat endpoint to
turn retrieved excerpts into cited prose.

### Reproduce the full run

From this repository root, run the exact commands in [`run.yaml`](run.yaml):

```bash
python -m pip install -r requirements.txt
python -m src.main ingest
python -m src.main index
python -m src.main ask "Why does my pod keep restarting?" --mode hybrid
python -m src.main evaluate
python -m unittest discover -s tests -v
```

The first run clones only `content/en/docs` from `kubernetes/website` and downloads
the pretrained embedding model. Corpus files and indexes are regenerated in `data/`
and excluded from Git. `data/chunks.manifest.json` records the exact source commit
and the corpus counts. Ingestion is idempotent for an existing checkout. For a new
source snapshot, delete `data/kubernetes-website` and rerun ingestion.

### Query modes and answer generation

`--mode bm25` uses only exact-word retrieval. `--mode dense` uses only vector
retrieval. `--mode hybrid` fuses both ranked lists. The default query produces
JSON with source titles, sections, URLs, and excerpts. With no chat endpoint,
the `answer` field is null, accurately indicating that no prose was generated.

For a local OpenAI-compatible service, for example one already serving a model
at `http://localhost:11434/v1`, set `RAG_CHAT_URL` to that base URL and
`RAG_CHAT_MODEL` to the served model name, then run `ask` again. Set
`RAG_CHAT_API_KEY` only if the endpoint requires it. Source text is explicitly
treated as untrusted context in the answer prompt; generated answers still need
human review. An optional `--path-prefix` constrains output to matching source paths.

For a fast keyword-only check, run `python -m src.main index --lexical-only`, then
`python -m src.main ask "..." --mode bm25`. This is a **baseline**, not blended RAG.
Rerun `python -m src.main index` to restore dense and hybrid modes.

### Evaluation and boundaries

The 15 question/path labels in `data/eval_questions.json` were authored before
comparing retrieval modes. `evaluate` reports document-level Recall@5 and MRR@5
as well as every returned path. These metrics check whether a relevant *page*
appears, not whether the exact answer span was found or the LLM's prose is true.
The labels are small relative to the corpus; see [`docs/README.md`](docs/README.md)
for measured results and limitations. HTML templates, generated reference pages,
and issue comments are outside this corpus. Some Markdown shortcodes or embedded
tables may not be captured perfectly.

### Code map

| File | Responsibility |
| --- | --- |
| `src/corpus.py` | Clone documentation, parse Markdown, split by headings and word windows, retain source metadata |
| `src/search.py` | Build SQLite keyword index and dense vectors, search and fuse rankings |
| `src/answer.py` | Construct cited source context and request an LLM answer if configured |
| `src/evaluate.py` | Compare retrieval against manually labelled source paths |
| `src/main.py` | Noninteractive command-line interface |

The IBM Blended RAG research inspired the multiple-retriever design. This is an
independent implementation using BM25 and dense embeddings; it does **not** claim
to reproduce IBM's sparse encoder, benchmark numbers, or model weights.

## Template submission instructions

## Submission instructions

1. Install the **AIntropy Grader Bot** GitHub App (https://github.com/apps/aintropy-grader-bot) and grant it access to your private repo, if you haven't already — we can't evaluate your submission without this.
2. Put your code under `src/`.
3. Put your write-up under `docs/` — markdown, slides, a notebook, or another format of your choosing are all fine, as long as it's committed in this repo.
4. Fill in `run.yaml` with the **exact** commands needed to set up and run your code. We run these commands exactly as written to evaluate your submission — this is the one part of the submission we read literally, not loosely: if `run.yaml` doesn't work, we can't see your code run.
5. Push to your own repo's default branch any time during your test's time limit. No pull request is needed or expected.

Once you start the test you have until your test's time limit to complete the assignment — see your invitation email for the exact duration. We ignore any commits pushed to your repo after that.

Questions? careers@aintropy.ai
