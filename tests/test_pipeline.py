import json
import tempfile
import unittest
from pathlib import Path

from src import corpus, search


class PipelineTest(unittest.TestCase):
    def test_chunk_ids_unique_with_repeated_headings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / corpus.DOCS / "tasks/example.md"
            page.parent.mkdir(parents=True)
            page.write_text("---\ntitle: Repeated\n---\n" +
                            ("## Steps\n" + "repeat " * 30 + "\n") * 2)
            chunks = list(corpus.iter_chunks(root))
            self.assertEqual(len(chunks), 2)
            self.assertEqual(len({c["id"] for c in chunks}), 2)

    def test_keyword_search_and_query_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "chunks.jsonl"
            items = [dict(id="a", title="Pod restart", section="Debug", text="CrashLoopBackOff: inspect container logs and events.",
                          url="https://example.org/a", path="a.md", source="official_docs"),
                     dict(id="b", title="Service routing", section="Traffic", text="Match pod labels using a Service selector.",
                          url="https://example.org/b", path="b.md", source="official_docs")]
            path.write_text("\n".join(json.dumps(item) for item in items) + "\n")
            database = root / "index.sqlite"
            search.build(path, database, dense=False)
            self.assertEqual(search.search(database, 'CrashLoopBackOff OR "', mode="bm25")[0]["id"], "a")
            self.assertEqual(search.search(database, "no such term", mode="bm25"), [])


if __name__ == "__main__":
    unittest.main()
