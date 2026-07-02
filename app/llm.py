"""
Thin wrapper around Gemini so the rest of the app never touches the SDK
directly. Two entry points:

  - generate_json(system, prompt, schema_hint) -> dict   (structured output)
  - generate_text(system, prompt) -> str                  (free text reply)

Kept provider-specific code in one file on purpose: swapping Gemini for
OpenAI/Groq/Claude later is a one-file change.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

import google.generativeai as genai

from app import config

_configured = False


def _ensure_configured():
    global _configured
    if not _configured:
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        genai.configure(api_key=config.GEMINI_API_KEY)
        _configured = True


def _extract_json(text: str) -> dict:
    text = text.strip()
    # strip ```json ... ``` fences if the model added them despite instructions
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return json.loads(text)


def generate_json(system: str, prompt: str, temperature: float = 0.1) -> dict[str, Any]:
    _ensure_configured()
    model = genai.GenerativeModel(config.GEMINI_MODEL, system_instruction=system)
    resp = model.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(
            temperature=temperature,
            response_mime_type="application/json",
        ),
    )
    try:
        return _extract_json(resp.text)
    except Exception as e:  # malformed JSON from the model -> fail closed
        raise ValueError(f"LLM did not return valid JSON: {e}\nRaw: {resp.text!r}")


def generate_text(system: str, prompt: str, temperature: float = 0.3) -> str:
    _ensure_configured()
    model = genai.GenerativeModel(config.GEMINI_MODEL, system_instruction=system)
    resp = model.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(temperature=temperature),
    )
    return (resp.text or "").strip()
