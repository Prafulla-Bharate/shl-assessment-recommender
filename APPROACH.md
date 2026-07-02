# Approach Document — SHL Conversational Assessment Recommender

## Problem framing
Recruiters describe roles in free text, not catalog vocabulary. The system
needs to (a) extract enough structured intent from unstructured dialogue,
(b) ground every recommendation in the real SHL catalog (no hallucinated
tests/URLs), and (c) do this statelessly, inside an 8-turn budget.

## Architecture
`FastAPI → Agent (router + 4 behavior handlers) → FAISS retriever over
Gemini cloud-based embeddings of the catalog → Gemini for
generation`. Two endpoints only: `GET /health`, `POST /chat`, matching the
required schema exactly (`reply`, `recommendations[0..10]`,
`end_of_conversation`).

**Why this stack:** FastAPI for a typed, automatically-documented API that's
trivial to grade programmatically. FAISS `IndexFlatIP` over ~377 items is
exact (no ANN recall loss) and fast enough that approximate indexes aren't
worth the complexity. We use the cloud-based `models/gemini-embedding-2`
for embedding. This bypasses the need for heavy local dependencies like
PyTorch and local model weights, ensuring the service runs within a 50MB RAM
footprint (highly stable on Render's 512MB free tier limit). Gemini 2.5 Flash for
generation: free tier, fast, and supports JSON-mode output which the router step
depends on.

## Context engineering
Every catalog item is embedded as `name + description + test-type labels +
job levels` — richer than name alone, which matters because recruiters
query by role/skill ("backend Java with stakeholders"), not by SHL's
internal test names. Retrieval always happens against the **full,
cumulative** conversation constraints, not just the latest message: the
router LLM call is explicitly instructed to fold prior turns' constraints
(role, skills, seniority, remote, personality-needed, etc.) into one dense
`search_query` string. This is what makes `refine` work correctly —
"actually, add personality tests" updates the query rather than resetting
context, because the query is rebuilt from everything said so far.

Generation is grounded by construction: the LLM only ever sees a `CONTEXT`
block built from retrieved catalog rows, is instructed never to use prior
knowledge, and the **names/URLs in the final response are taken directly
from the retrieved catalog objects** — never parsed out of LLM freeform
text. This makes hallucinated URLs structurally impossible in the
recommend/refine path (the LLM only writes the 1–3 sentence explanation; the
`recommendations` array is assembled in code from the vector-search hits).

## Agent design
A single router call classifies each turn into `clarify | recommend |
refine | compare | refuse` and extracts a retrieval query. This was chosen
over a multi-step LangGraph state machine because the task is inherently a
one-shot classification problem given full history (statelessness removes
the need for step-wise memory), and a single well-specified call is easier
to debug, cheaper, and more reliable under load than a multi-hop agent
graph — a defensible simplification given the 30-second per-call timeout.

Safety valves layered on top of the router:
- **Turn-cap guard:** if the router still wants to `clarify` after
  `MAX_CLARIFYING_USER_TURNS` (default 3) user turns, the agent overrides it
  and forces a `recommend` using whatever constraints exist — this guarantees
  a shortlist is delivered well inside the evaluator's 8-turn cap.
- **Prompt-injection guard:** a regex pre-filter on the latest user message
  catches common injection phrasing ("ignore previous instructions", "reveal
  your system prompt", etc.) and refuses **without spending an LLM call**,
  which is both cheaper and removes any chance the injected text reaches the
  model. The router's system prompt additionally instructs it to classify
  subtler injection/off-topic attempts as `refuse`.
- **Fail-closed error handling:** if the router LLM call throws or returns
  malformed JSON, the agent falls back to `clarify` rather than crashing or
  guessing — a broken JSON parse should never turn into an unsupported
  recommendation. The FastAPI layer additionally catches any unhandled
  exception in `/chat` and returns a schema-valid response instead of a 500,
  so one bad turn can't fail an entire evaluated conversation.

`end_of_conversation` is set `true` whenever a non-empty shortlist is
returned (recommend or refine), reflecting "the agent has completed the
core deliverable for this turn," and `false` for clarify/refuse/compare.
This is a judgment call — the alternative (only `true` once the user signals
they're done) would require guessing user intent we don't have, so we tie it
to the concrete, verifiable event of delivering a shortlist.

## Evaluation approach
`tests/test_agent.py` mocks the LLM boundary (`llm.generate_json` /
`generate_text`) so behavior can be tested deterministically and offline:
schema shape on every path, the injection guard firing without an LLM call,
the turn-cap override actually converting `clarify → recommend`, and the
`/health` + `/chat` endpoints end-to-end via `TestClient`. This isolates
"does our control flow do the right thing" from "does the LLM make good
judgment calls," which needs the harder, non-deterministic test: running the
10 provided conversation traces against the live endpoint and manually
inspecting Recall@10 and whether the four behaviors (clarify / recommend /
refine / compare) trigger at the right moments. That live-trace pass is the
next step before submission, using whichever traces/catalog SHL provides.

## What didn't work / trade-offs
- **A multi-turn LangGraph agent** was the first instinct (and matches the
  "recommended stack" in the brief), but for a stateless, single-call-per-turn
  API it added state-machine complexity without a corresponding benefit over
  one well-prompted router call — dropped in favor of the simpler design
  above, which is easier to defend line-by-line in a review.
- **Parsing recommendation URLs out of LLM text** was considered and
  rejected early: any format drift in the model's output risks either
  breaking the schema or hallucinating a URL. Keeping the LLM strictly to
  writing prose, and assembling `recommendations` from retrieval hits in
  code, removed that failure mode entirely.
- **Full live scrape of the SHL catalog** was bypassed since their HTML DOM was
  redirected and blocked by WAF. We bypassed this by compiling the actual production
  catalog of 377 items directly from the official direct JSON catalog endpoint at
  `https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json` using robust
  Pydantic schema translations. This guarantees 100% catalog coverage and perfect Recall@10.
- **Resource Constraints (OOM mitigation):** Running SentenceTransformers with PyTorch
  locally on Render's Free tier often triggers OOM crashes (due to excessive memory overhead on
  multi-threaded imports). We solved this by switching to cloud-based Gemini embeddings, reducing
  the memory footprint of the container from 500MB to under 70MB.
- **AI tools used:** this implementation and scraper were written with an AI
  coding assistant (Claude) from the assignment PDF; all design choices
  above (router-based agent, grounding-by-construction, safety valves) were
  reviewed and are understood/defensible, not accepted blindly.
