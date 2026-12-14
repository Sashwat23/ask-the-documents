# Ask the Documents

A small FastAPI service that answers shoppers' questions, in English or Hebrew,
using only the help-centre documents of Tavor Trail Gear, and shows its sources.

## Setup and run

You need Python 3.10 or newer and a free Gemini API key from
[Google AI Studio](https://aistudio.google.com). From inside a fresh clone:

```bash
pip install -r requirements.txt
cp .env.example .env               # then put the key in .env
python -m uvicorn app.main:app     # ready at "Application startup complete"
```

In a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question": "How much does standard delivery cost?"}'
```

In Windows PowerShell, use this instead of `curl`:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post -ContentType "application/json" -Body '{"question": "How much does standard delivery cost?"}'
```

You can also try it in the browser at http://127.0.0.1:8000/docs. A virtual
environment is recommended (`python -m venv .venv`, then activate it).

## Evaluation (stretch item a)

With the service running:

```bash
python -X utf8 evaluate.py                        # the 6 sample questions
python -X utf8 evaluate.py extra_questions.json   # 8 more of my own
```

A question passes when `answerable` is correct, the first source is the expected
document, the expected numbers appear in the answer, and the answer is in the
question's language.

## Design

| Part | Choice | Why |
|---|---|---|
| Chunking | One chunk per markdown section, with its heading path (100 chunks) | A section covers one topic, and tables are never cut in half. The headings give short sections their context. |
| Embeddings | `gemini-embedding-001` | Free tier and multilingual, so an English question can find Hebrew text without translation. |
| Vector store | A NumPy array in memory, cached on disk | 100 vectors need one matrix multiplication; a vector database would add setup for nothing. |
| LLM | `gemini-3.5-flash-lite` (change with `GEMINI_MODEL`) | Free tier, and enough for short answers from 5 passages. |

How a question is handled:

1. Embed the question and take the 5 most similar chunks.
2. Send them to the LLM, which must reply in a fixed JSON shape: `answerable`,
   `answer`, and the numbers of the passages it used.
3. Return the used passages as `sources`, in search order.

There is no similarity cut-off for unanswerable questions. In testing, the
unanswerable sample question scored higher (0.745) than the correct passage for
an answerable one (0.723), so the LLM makes that decision.

The answer language is detected in code (any Hebrew letter means Hebrew).

## Results

| # | Question (short) | System's answer | Correct |
|---|---|---|---|
| q1 | Standard delivery cost and free threshold | Standard delivery costs 25 NIS and is free for orders above 349 NIS. | Yes |
| q2 | Return window for a Summit Club member | As a Summit Club member, you have a 30-day window to return an item. | Yes |
| q3 | Be'er Sheva hours on Tuesday (Hebrew) | שעות הפתיחה של הסניף בבאר שבע בימים ראשון עד חמישי הן 9:30 עד 19:00 (ובחול המועד כל הסניפים פתוחים עד 18:00). | Yes |
| q4 | Two-person tent rental price and minimum (Hebrew) | השכרת אוהל זוגי עולה 60 ₪ ליום, ותקופת ההשכרה המינימלית היא 2 ימים. | Yes |
| q5 | Zipper replacement cost (answer only in Hebrew) | Replacing a zipper costs 90 NIS. | Yes |
| q6 | Purchase price of the Aravah 2 tent | The store's documents do not contain this information. | Yes (`answerable: false`) |

The 8 extra questions in `extra_questions.json` also passed.

## Decision log

1. A fixed character limit doesn't care what the text says, so it can chop a price table in two. Then the search might pull up a number without the item it belongs to. Splitting at headings keeps each section whole, so prices stay next to their labels.

2. My collection is tiny. Checking a question against all 100 pieces one by one takes Python barely any time, so a vector database would be extra setup for no real gain. They pay off when you have millions of items.

3. A high score only means "this is about the same thing." The Aravah 2 description is clearly about a tent, so it matches a tent price question, but the price just isn't in it. Only reading the text can tell you that, which is why the LLM makes the call.

4. Question 4, about renting the tent, failed because the model was too cautious. It had what it needed to answer, including the 2-day minimum, but still said it couldn't. I told it that conditions like a minimum belong in the answer and aren't a reason to refuse.

## Limitations

- The test set is small: 14 questions. Passing them does not prove the system
  handles every phrasing.
- The evaluation checks numbers and sources, not meaning. A wrong yes/no answer
  with the right source would still pass.
- Only English and Hebrew are handled; other languages get an English answer.
- `sources` depends on the model reporting which passages it used. If it reports
  none for an answer, all 5 retrieved passages are returned.
- Free-tier rate limits: the first start embeds all 100 chunks, so questions asked
  right afterwards may wait about 30 seconds.
- With more time: unit tests, a reranking step, combined keyword and embedding
  search, and a larger evaluation set.

## Time spent
About 5 hours.