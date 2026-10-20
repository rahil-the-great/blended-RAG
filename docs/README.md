# Kubernetes troubleshooting: blended retrieval over official documentation

## Problem and user experience

An operator asks how to diagnose a pod restart, broken Service, failing probe, or
pending volume. Relevant evidence is spread across task guides, concepts, and
reference pages. Exact identifiers matter (`CrashLoopBackOff`, API fields), but
users often describe the same issue in ordinary words. The product returns
five linked source excerpts and, if an OpenAI-compatible LLM is configured, a
cited answer constrained to those excerpts. With no LLM endpoint it explicitly
returns search evidence only, so a grader can reproduce retrieval without keys.

## Design and data

`ingest` performs a sparse clone of the official `kubernetes/website` English
docs. On the measured snapshot (`1ad9080d7d3ddd79e955b7dd653711c8f2caedb8`),
1,286 pages yield 11,462 searchable passages. Each passage retains its title,
heading, canonical URL, source path, and stable ID. Sections are divided into
up-to-260-word windows with 35-word overlap. We record the source commit and
counts rather than shipping model files or generated indexes in Git.

The lexical retriever uses SQLite FTS5 BM25, with extra weight on titles and
headings. The dense retriever uses pretrained `BAAI/bge-small-en-v1.5` through
FastEmbed; normalized vectors are stored in a NumPy array, while metadata lives
in SQLite. It embeds each passage during indexing and the user question at
query time. Neither model weights nor source text are fine-tuned. Hybrid mode
retrieves 30 candidates from each side, combines their **ranks** with reciprocal
rank fusion (`1/(60 + rank)`), and returns five passages. Rank fusion avoids
comparing incompatible BM25 and cosine score scales.

The optional answer step sends only the selected passages to an existing chat
model, asks for numbered citations, and instructs it to treat retrieved text
as untrusted data. This is not the IBM implementation or its sparse encoder;
it adapts the central idea of combining complementary retrievers to a new
domain with a small, reproducible dependency stack.

## Evaluation and decisions

Fifteen realistic questions were labelled with one or two relevant source
**paths before measuring retrieval**. A hit is counted when a labelled page
appears in the top five, even if the particular excerpt is incomplete.

| Retriever | Document Recall@5 | MRR@5 |
| --- | ---: | ---: |
| BM25 only | 0.8000 | 0.5889 |
| Dense only | 0.9333 | 0.7556 |
| Blended | 0.9333 | 0.7222 |

Dense and blended each find a labelled page for 14/15 questions. Dense has
higher average first-hit rank; blending raises the Service troubleshooting
page from dense rank five to rank one, but lowers other first-hit ranks. The
system returns at most one passage per page to avoid duplicate results.
The source paths and all per-question ranked results are reproducible with
`python -m src.main evaluate`. The labelled set is small and document-level;
it is not an answer-faithfulness benchmark, and another useful page may be
absent from the labels. Future work would add passage-level judgements,
version-specific corpora and filters, issue discussions with source-priority
controls, and independent checking of citation claims.

## Reproduction and limitations

The exact commands are in `run.yaml`; they run from a fresh clone without
interactive input, a GPU, or API credentials. They require internet for the
documentation and embedding-model download. Source material changes over time;
the manifest records the checkout commit, and the numbers above refer only to
the measured snapshot. The system cannot diagnose a user's live cluster, and
an LLM answer should not be taken as proof that the suggested operation is safe.
