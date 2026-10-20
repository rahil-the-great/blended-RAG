"""Reproducible ingestion of the official Kubernetes documentation."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

SOURCE = "https://github.com/kubernetes/website.git"
DOCS = Path("content/en/docs")
PINNED_COMMIT = "1ad9080d7d3ddd79e955b7dd653711c8f2caedb8"


def fetch(destination: Path, ref: str = PINNED_COMMIT) -> str:
    """Download only English docs; return the source commit for provenance."""
    destination = destination.resolve()
    if not (destination / ".git").exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        SOURCE, str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "sparse-checkout", "set", str(DOCS)], check=True)
    elif not (destination / DOCS).is_dir():
        raise ValueError(f"{destination} is not a Kubernetes website checkout")
    current = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
    if current != ref:
        subprocess.run(["git", "-C", str(destination), "fetch", "--depth", "1", "origin", ref], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", "FETCH_HEAD"], check=True)
    return subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end < 0:
        return {}, text
    metadata = {}
    for line in text[4:end].splitlines():
        match = re.match(r"^([\w-]+):\s*(.*?)\s*$", line)
        if match:
            metadata[match.group(1)] = match.group(2).strip('"\'')
    return metadata, text[end + 5:]


def _clean(text: str) -> str:
    text = re.sub(r"{{[<%].*?[%>]}}", " ", text, flags=re.S)  # Hugo shortcodes
    text = re.sub(r"!\[([^]]*)]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^]]+)]\(([^)]*)\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sections(body: str):
    heading = "Introduction"
    lines = []
    for line in body.splitlines():
        if re.match(r"^#{1,4}\s+", line):
            if lines:
                yield heading, _clean("\n".join(lines))
            heading = line.lstrip("# ").strip()
            lines = []
        else:
            lines.append(line)
    if lines:
        yield heading, _clean("\n".join(lines))


def _windows(text: str, max_words: int = 260, overlap: int = 35):
    words = text.split()
    if len(words) < 25:
        return
    step = max_words - overlap
    for start in range(0, len(words), step):
        window = words[start:start + max_words]
        if len(window) < 25:
            break
        yield " ".join(window)


def iter_chunks(root: Path, limit: int | None = None):
    """Stable IDs make retrieval runs and evaluation reproducible."""
    files = sorted((root / DOCS).rglob("*.md"))
    if limit is not None:
        files = files[:limit]
    for path in files:
        relative = path.relative_to(root).as_posix()
        metadata, body = _front_matter(path.read_text(encoding="utf-8", errors="replace"))
        title = metadata.get("title") or path.stem.replace("-", " ")
        url_path = path.relative_to(root / "content/en").with_suffix("").as_posix()
        if url_path.endswith("/_index"):
            url_path = url_path[:-7]
        elif url_path.endswith("/index"):
            url_path = url_path[:-6]
        url = f"https://kubernetes.io/{url_path.strip('/')}/"
        for section_index, (section, text) in enumerate(_sections(body)):
            for part, window in enumerate(_windows(text)):
                chunk_id = hashlib.sha256(f"{relative}|{section_index}|{part}".encode()).hexdigest()[:20]
                yield {"id": chunk_id, "title": title, "section": section, "text": window,
                       "url": url, "path": relative, "source": "official_docs"}


def write_jsonl(root: Path, output: Path, limit: int | None = None) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    count, paths = 0, set()
    with output.open("w", encoding="utf-8") as stream:
        for chunk in iter_chunks(root, limit):
            stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            count += 1
            paths.add(chunk["path"])
    if not count:
        raise ValueError("No document chunks found; check the source checkout")
    return {"documents": len(paths), "chunks": count, "output": str(output)}
