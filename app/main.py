"""FastAPI service with one endpoint: POST /ask."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from google.genai import errors
from pydantic import BaseModel, Field

from app.chunking import Chunk, load_chunks
from app.llm import LLMAnswer, generate_answer
from app.search import ROOT, Index, make_client


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    document: str
    passage: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[Source]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load and embed the documents once, before the first request.
    app.state.index = Index(make_client(), load_chunks(ROOT / "documents"))
    yield


app = FastAPI(title="Ask the Documents", lifespan=lifespan)


def select_sources(result: LLMAnswer, chunks: list[Chunk]) -> list[Source]:
    """Return the passages the model used, keeping the search order (best first)."""
    if not result.answerable:
        return []
    # Ignore numbers that do not match a passage we sent.
    used = [c for n, c in enumerate(chunks, 1) if n in result.used_passages]
    return [Source(document=c.document, passage=c.text) for c in used or chunks]


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    index: Index = request.app.state.index
    try:
        chunks = [chunk for chunk, _ in index.search(body.question)]
        result = generate_answer(index.client, body.question, chunks)
    except errors.APIError as error:
        raise HTTPException(503, f"Gemini API error {error.code}: {error.message}")
    return AskResponse(
        answer=result.answer,
        answerable=result.answerable,
        sources=select_sources(result, chunks),
    )