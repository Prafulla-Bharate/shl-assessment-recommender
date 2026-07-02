# SHL Conversational Assessment Recommender

A stateless FastAPI agent that turns a vague hiring need ("I'm hiring a Java
developer") into a grounded shortlist of SHL Individual Test Solutions
through dialogue — clarifying, recommending, refining, and comparing, using
RAG over a scraped SHL catalog. Built for the SHL AI Intern take-home.

## Architecture

```
User
  │  POST /chat  {messages: [...]}
  ▼
FastAPI (/health, /chat)
  ▼
Agent.handle(messages)
  ├─ 1. heuristic prompt-injection guard (regex, no LLM call)
  ├─ 2. Router (Gemini, JSON mode) → intent: clarify | recommend | refine | compare | refuse
  └─ 3. Behavior handler
        ├─ clarify   → ask one question, recommendations=[]
        ├─ refuse    → canned on-brand refusal
        ├─ compare   → RAG (top-k catalog hits) → grounded LLM answer
        └─ recommend/refine → RAG (top-k catalog hits) → grounded LLM
                               summary + structured shortlist (1-10 items)
Retriever: SentenceTransformers (all-MiniLM-L6-v2) embeddings, FAISS
IndexFlatIP (cosine similarity) over the scraped catalog.
```

The service is **stateless**: every `/chat` call re-derives the current
intent from the *entire* message history it's given. Nothing is stored
server-side between calls, per the spec.

## Repo layout

```
app/
  main.py         FastAPI app: GET /health, POST /chat
  agent.py        Router + clarify/recommend/refine/compare/refuse logic
  llm.py          Gemini wrapper (JSON-mode + free-text)
  catalog.py      Catalog loader + FAISS index build/load
  retriever.py    Query → catalog context formatting for prompts
  schemas.py      Pydantic models (request/response contract)
  config.py       Env-driven configuration
  build_index.py  Standalone index-build script
scraper/
  scrape_shl.py   Playwright scraper for the SHL product catalog
data/
  catalog.json    Seed catalog (20 real, verified SHL items) — replace by
                   re-running the scraper for full coverage
tests/
  test_agent.py   Offline smoke tests (LLM calls mocked)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your GEMINI_API_KEY (free tier: https://aistudio.google.com/apikey)
```

## Run locally

```bash
uvicorn app.main:app --reload
curl localhost:8000/health
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"I need to hire a mid-level Java developer who also works with SQL"}]}'
```

## Run tests

```bash
pytest tests/ -v
```

## (Re-)build the catalog

The seed `data/catalog.json` ships with 20 real, individually-verified SHL
Individual Test Solutions so the system runs out of the box. **For a
submission-ready system, re-scrape the full catalog:**

```bash
playwright install chromium
python scraper/scrape_shl.py --out data/catalog.json
python -m app.build_index      # rebuild the FAISS index from the new catalog
```

`scraper/scrape_shl.py` paginates
`https://www.shl.com/solutions/products/product-catalog/?type=1` (Individual
Test Solutions only, per spec — Pre-packaged Job Solutions are excluded),
then visits each assessment's detail page for description/duration/job
levels. If SHL's markup has changed, update `SELECTORS` at the top of that
file — the pagination/dedup/write logic doesn't need to change.

## Deploy (Render, free tier)

1. Push this repo to GitHub.
2. New "Web Service" on Render → connect the repo.
3. Build command: `pip install -r requirements.txt && playwright install --with-deps chromium && python scraper/scrape_shl.py --out data/catalog.json && python -m app.build_index`
   (or skip the scrape step and ship the seed `data/catalog.json` if you
   want a fast/free build — see trade-off note in `APPROACH.md`.)
4. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Add env var `GEMINI_API_KEY`.
6. Confirm `GET /health` and `POST /chat` are reachable before submitting.

## Design notes

See `APPROACH.md` for the 2-page design writeup (retrieval setup, prompt
design, evaluation approach, trade-offs, what didn't work).
