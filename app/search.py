"""Embed the chunks once, then find the ones closest in meaning to a question."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from app.chunking import Chunk, load_chunks

ROOT = Path(__file__).resolve().parent.parent
CACHE_FILE = ROOT / ".cache" / "embeddings.npz"
EMBEDDING_MODEL = "gemini-embedding-001"  # multilingual: English and Hebrew
BATCH_SIZE = 50
TOP_K = 5

load_dotenv(ROOT / ".env")


def make_client() -> genai.Client:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env.")
    return genai.Client(api_key=key)


def embed(client: genai.Client, texts: list[str], task_type: str) -> np.ndarray:
    """Return one unit-length vector per text. Waits and retries on rate limits."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        for attempt in range(4):
            try:
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                break
            except errors.APIError as error:
                if error.code not in (429, 503) or attempt == 3:
                    raise
                print(f"Embedding API busy ({error.code}), retrying in 30s...")
                time.sleep(30)
        vectors.extend(item.values for item in response.embeddings)
    matrix = np.array(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class Index:
    """All chunks and their vectors, held in memory."""

    def __init__(self, client: genai.Client, chunks: list[Chunk]):
        self.client = client
        self.chunks = chunks
        self.vectors = self._load_or_embed()

    def _load_or_embed(self) -> np.ndarray:
        # The fingerprint changes if the model or any chunk changes.
        content = json.dumps([EMBEDDING_MODEL] + [c.text for c in self.chunks])
        fingerprint = hashlib.sha256(content.encode()).hexdigest()

        if CACHE_FILE.exists():
            cached = np.load(CACHE_FILE)
            if str(cached["fingerprint"]) == fingerprint:
                return cached["vectors"]

        vectors = embed(self.client, [c.text for c in self.chunks], "RETRIEVAL_DOCUMENT")
        CACHE_FILE.parent.mkdir(exist_ok=True)
        np.savez(CACHE_FILE, vectors=vectors, fingerprint=fingerprint)
        return vectors

    def search(self, question: str, top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
        """Return the top_k chunks with their cosine similarity, best first."""
        query = embed(self.client, [question], "RETRIEVAL_QUERY")[0]
        scores = self.vectors @ query  # cosine similarity: all vectors are unit length
        best = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in best]


if __name__ == "__main__":
    # Check retrieval on the sample questions: python -m app.search
    index = Index(make_client(), load_chunks(ROOT / "documents"))
    questions = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    for item in questions:
        results = index.search(item["question"])
        expected = item["source_document"]
        rank = next((n for n, (c, _) in enumerate(results, 1) if c.document == expected), None)
        note = "no answer expected" if expected is None else f"expected document at rank {rank}"
        print(f"\n{item['id']}: {note}")
        for chunk, score in results:
            print(f"  {score:.3f}  {chunk.document}  {chunk.text.splitlines()[0]}")
            