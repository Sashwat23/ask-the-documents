"""Split the markdown help-centre documents into one chunk per section."""

from dataclasses import dataclass
from pathlib import Path

# Every document repeats a "this company is fictional" line. It answers nothing.
DISCLAIMER_MARKERS = ("fictional company", "חברה בדיונית")


@dataclass(frozen=True)
class Chunk:
    document: str  # file name, e.g. "en_02_shipping_policy.md"
    text: str      # heading path + section body


def split_document(name: str, markdown: str) -> list[Chunk]:
    """Start a new chunk at every heading and keep the parent headings on it."""
    chunks: list[Chunk] = []
    headings: dict[int, str] = {}  # heading level -> heading text
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:  # a heading with no text of its own makes no chunk
            path = " > ".join(headings[level] for level in sorted(headings))
            chunks.append(Chunk(name, f"{path}\n\n{content}"))
        body.clear()

    for line in markdown.splitlines():
        if line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            # A new heading closes every heading at its level or deeper.
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = line.lstrip("#").strip()
        elif not any(marker in line for marker in DISCLAIMER_MARKERS):
            body.append(line)
    flush()
    return chunks


def load_chunks(folder: Path) -> list[Chunk]:
    """Read every .md file in the folder and return all chunks."""
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        chunks.extend(split_document(path.name, path.read_text(encoding="utf-8")))
    if not chunks:
        raise RuntimeError(f"No documents found in {folder}")
    return chunks


if __name__ == "__main__":
    # Quick look at the result: python -m app.chunking
    all_chunks = load_chunks(Path(__file__).resolve().parent.parent / "documents")
    lengths = [len(c.text) for c in all_chunks]
    print(f"{len(all_chunks)} chunks, {min(lengths)}-{max(lengths)} characters")
    for chunk in all_chunks:
        print(f"{chunk.document}: {chunk.text.splitlines()[0]}")
