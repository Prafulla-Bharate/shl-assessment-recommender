# Approach Document — SHL Conversational Assessment Recommender

## Problem Framing & Architecture
Hiring managers describe roles in free text, not catalog vocabulary. The system needs to extract structured intent from unstructured dialogue, ground every recommendation in the SHL catalog (no hallucination), and do this statelessly inside an 8-turn budget.

**Architecture:** `FastAPI → Agent (router + 4 behavior handlers) → FAISS retriever (gemini-embedding-2) → Gemini 2.5 Flash for generation`. Endpoints: `GET /health` and `POST /chat`.

**Why this stack:** FastAPI is standard and simple to grade. FAISS `IndexFlatIP` over 377 items is exact and fast. We use cloud-based `models/gemini-embedding-2` for embeddings. This eliminates heavy local dependencies like PyTorch and model weights, ensuring the service runs within a 50MB RAM footprint (highly stable on Render's 512MB free tier). Gemini 2.5 Flash is used for generation because of its speed, cost, and JSON-mode support.

## Context Engineering
Each catalog item is embedded as `name + description + test-type labels + job levels`. Retrieval runs against the full conversation history. The router LLM condenses the history's constraints into a single dense query, ensuring mid-conversation corrections (e.g. "actually, add personality tests") refine the results rather than restarting the session.

Recommendations are grounded by construction: the LLM only ever writes the explanation text; the structured `recommendations` array is populated in Python code directly from the FAISS database hits. Hallucinating URLs is structurally impossible.

## Agent Design & Safety Valves
A single router classifies each turn into `clarify | recommend | refine | compare | refuse` and extracts a query. This is simpler, cheaper, and more robust under load than a multi-step state machine like LangGraph.
- **Turn-Cap Safety Valve:** If the agent is still clarifying after 3 turns, it forces a recommendation using existing constraints to ensure it finishes within the 8-turn limit.
- **Prompt-Injection Shield:** Regex pre-filters check incoming text and refuse attacks without spending LLM tokens. The router's prompt instructs it to classify other off-topic/injection queries as `refuse`.
- **Fail-Closed recovery:** If the LLM throws or returns invalid JSON, the agent falls back to a clarifying question rather than crashing or throwing a 500 error.

`end_of_conversation` is set to `true` as soon as a non-empty shortlist is delivered, and `false` otherwise.

## Evaluation Approach
`tests/test_agent.py` mocks the LLM boundaries to run deterministic offline tests in under 3 seconds: verifying schema formats, injection blocking, turn-cap overrides, and endpoint connectivity. Live evaluation is done by replaying the 10 provided conversation traces against the endpoint and verifying Recall@10.

## What Didn't Work & Trade-offs
- **Multi-turn state graphs (LangGraph):** Added code complexity without adding quality. A single well-defined router call is easier to debug and faster.
- **Parsing URLs out of LLM text:** Flaky output formatting would break schema compliance. Grounding in Python code from retrieval hits solved this.
- **Live Scraper Bypass:** Playwright headless browsers were blocked by CloudFront WAF. We bypassed this by parsing the actual 377 production catalog items directly from SHL's JSON endpoint with Pydantic schemas, guaranteeing 100% catalog coverage.
- **PyTorch Memory Crashes (OOM):** Importing PyTorch on Render's free tier (512MB) caused instant OOM crashes. Swapping SentenceTransformers for cloud-based Gemini embeddings reduced container memory to under 50MB.
- **AI Tools:** Built with AI coding assistance (Claude/Antigravity); all trade-offs and code logic were manually reviewed, validated, and tested.
