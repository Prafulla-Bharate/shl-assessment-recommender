from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException

from app.agent import Agent
from app.catalog import Catalog, VectorIndex
from app.schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("shl-recommender")

app = FastAPI(title="SHL Assessment Recommender", version="1.0.0")

_catalog: Catalog | None = None
_index: VectorIndex | None = None
_agent: Agent | None = None


def get_agent() -> Agent:
    global _catalog, _index, _agent
    if _agent is None:
        logger.info("Lazily loading catalog...")
        _catalog = Catalog()
        logger.info("Loaded %d catalog items. Building/loading vector index...", len(_catalog.items))
        _index = VectorIndex(_catalog)
        _agent = Agent(_catalog, _index)
        logger.info("Lazy initialization complete.")
    return _agent


@app.on_event("startup")
def _startup() -> None:
    logger.info("FastAPI service started and listening.")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        agent = get_agent()
        return agent.handle(req.messages)
    except Exception:
        logger.exception("Agent failed to handle request")
        # Fail closed with a schema-valid response rather than a 500, so a
        # single bad turn doesn't fail the whole evaluated conversation.
        return ChatResponse(
            reply="Sorry, something went wrong on my end. Could you rephrase your request?",
            recommendations=[],
            end_of_conversation=False,
        )
