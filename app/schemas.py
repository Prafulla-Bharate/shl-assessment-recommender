"""
Pydantic models for the /chat API.

The response schema is NON-NEGOTIABLE per the assignment spec:
{
  "reply": str,
  "recommendations": [{"name": str, "url": str, "test_type": str}, ...]  # 0..10 items
  "end_of_conversation": bool
}
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Message] = Field(default_factory=list)


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation] = Field(default_factory=list, max_length=10)
    end_of_conversation: bool = False


class HealthResponse(BaseModel):
    status: str = "ok"


# ---- internal (not exposed on the wire) ----

class CatalogItem(BaseModel):
    """One row of the scraped SHL Individual Test Solutions catalog."""
    id: str
    name: str
    url: str
    description: str = ""
    test_type: str = ""          # e.g. "K" (Knowledge), "P" (Personality), "A" (Ability), "B" (Biodata) ...
    job_levels: List[str] = Field(default_factory=list)
    duration_minutes: Optional[int] = None
    remote_testing: Optional[bool] = None
    adaptive_irt: Optional[bool] = None

    @model_validator(mode="before")
    @classmethod
    def preprocess_raw_data(cls, data: any) -> any:
        if isinstance(data, dict):
            # Map entity_id -> id
            if "entity_id" in data and "id" not in data:
                data["id"] = data["entity_id"]
            # Map link -> url
            if "link" in data and "url" not in data:
                data["url"] = data["link"]
            # Map keys -> test_type
            if "keys" in data and "test_type" not in data:
                reverse_labels = {
                    "ability & aptitude": "A",
                    "biodata & situational judgement": "B",
                    "biodata & situational judgment": "B",
                    "competencies": "C",
                    "development & 360": "D",
                    "assessment exercises": "E",
                    "knowledge & skills": "K",
                    "personality & behaviour": "P",
                    "personality & behavior": "P",
                    "simulations": "S",
                }
                codes = []
                for k in data.get("keys", []):
                    code = reverse_labels.get(k.lower())
                    if code:
                        codes.append(code)
                data["test_type"] = "".join(sorted(set(codes)))
            # Map remote -> remote_testing
            if "remote" in data and "remote_testing" not in data:
                data["remote_testing"] = (data["remote"] == "yes")
            # Map adaptive -> adaptive_irt
            if "adaptive" in data and "adaptive_irt" not in data:
                data["adaptive_irt"] = (data["adaptive"] == "yes")
            # Map duration -> duration_minutes
            if "duration" in data and "duration_minutes" not in data:
                import re
                dur_str = str(data["duration"])
                m = re.search(r"(\d+)", dur_str)
                data["duration_minutes"] = int(m.group(1)) if m else None
        return data


class RouterDecision(BaseModel):
    """Structured output of the LLM router step inside the agent."""
    intent: Literal["clarify", "recommend", "refine", "compare", "refuse"]
    reasoning: str = ""
    clarifying_question: Optional[str] = None
    search_query: Optional[str] = None          # constraints distilled into a retrieval query
    compare_targets: List[str] = Field(default_factory=list)
    refusal_reason: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def preprocess_router_decision(cls, data: any) -> any:
        if isinstance(data, dict):
            if data.get("compare_targets") is None:
                data["compare_targets"] = []
        return data
