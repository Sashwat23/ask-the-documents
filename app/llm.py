"""Ask the LLM to answer a question using only the retrieved chunks."""

import os
import re
import time

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from app.chunking import Chunk

DEFAULT_MODEL = "gemini-3.5-flash-lite"  # free tier; override with GEMINI_MODEL

SYSTEM_PROMPT = """You answer shoppers' questions for an online outdoor store.
You get numbered passages from the store's help centre, and a question.

Rules:
- Use only facts written in the passages. Never use outside knowledge or guess.
- The passages may be in a different language from the question. Translate the facts.
- Set answerable to true only if the passages state what was actually asked.
  A related fact is not an answer: a rental price is not a purchase price.
- A condition in the passages (a minimum, a limit, an exception) does not make a question unanswerable. Answer it and mention the condition.
- If answerable is false, say briefly that the store's documents do not contain
  this information, and leave used_passages empty.
- If answerable is true, keep the answer short and list the numbers of the
  passages you took facts from.
- Write the answer in the language requested below."""


class LLMAnswer(BaseModel):
    """The JSON shape the model is forced to reply in."""

    answerable: bool
    answer: str
    used_passages: list[int]


def question_language(question: str) -> str:
    """The store serves two languages, so any Hebrew letter means Hebrew."""
    return "Hebrew" if re.search(r"[֐-׿]", question) else "English"


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    passages = "\n\n".join(f"[{n}]\n{chunk.text}" for n, chunk in enumerate(chunks, 1))
    return (
        f"Passages:\n\n{passages}\n\n"
        f"Question: {question}\n"
        f"Answer in {question_language(question)}."
    )


def generate_answer(client: genai.Client, question: str, chunks: list[Chunk]) -> LLMAnswer:
    """Call the model. Waits and retries if it is rate limited or overloaded."""
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL,
                contents=build_prompt(question, chunks),
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=LLMAnswer,
                ),
            )
            break
        except errors.APIError as error:
            if error.code not in (429, 503) or attempt == 3:
                raise
            time.sleep(15)
    if response.parsed is None:
        raise RuntimeError("The model did not return valid JSON.")
    return response.parsed