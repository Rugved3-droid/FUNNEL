"""Small Gemini wrapper used by the evaluation harness.

The wrapper centralizes model calls, timing, token accounting, and JSON parsing
so every experiment row has enough audit detail for cost and reproducibility
tables. It degrades cleanly when ``GOOGLE_API_KEY`` is absent by returning
empty responses from helpers that support deterministic fallbacks.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    from config import RERANKING_MODEL, RERANKING_MODEL_FALLBACKS, SYNTHESIS_MODEL, SYNTHESIS_MODEL_FALLBACKS
except ImportError:  # pragma: no cover
    RERANKING_MODEL = "gemini-1.5-flash"
    RERANKING_MODEL_FALLBACKS = []
    SYNTHESIS_MODEL = "gemini-1.5-pro"
    SYNTHESIS_MODEL_FALLBACKS = []

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover - exercised only before dependencies install.
    genai = None


@dataclass
class LLMResult:
    """Normalized result from a Gemini call."""

    text: str
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float
    model: str


class GeminiClient:
    """Thin client that records token counts and response latency."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.available = bool(self.api_key and genai)
        self.call_log = []
        if self.available:
            genai.configure(api_key=self.api_key)

    def generate(self, prompt: str, model: str = "gemini-1.5-flash", temperature: float = 0.0) -> LLMResult:
        """Generate text and return timing/token metadata for cost accounting."""

        started = time.perf_counter()
        if not self.available:
            result = LLMResult("", estimate_tokens(prompt), 0, time.perf_counter() - started, model)
            self._log_call(result, prompt, offline=True)
            return result

        generation_config = {"temperature": temperature}
        active_model = model
        response = None
        last_error = None
        for candidate_model in _model_candidates(model):
            try:
                llm = genai.GenerativeModel(candidate_model, generation_config=generation_config)
                response = llm.generate_content(prompt)
                active_model = candidate_model
                break
            except Exception as exc:
                last_error = exc
                continue
        if response is None:
            raise last_error
        elapsed = time.perf_counter() - started
        text = getattr(response, "text", "") or ""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or estimate_tokens(prompt))
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or estimate_tokens(text))
        result = LLMResult(text, input_tokens, output_tokens, elapsed, active_model)
        self._log_call(result, prompt, offline=False)
        return result

    def generate_json(self, prompt: str, model: str = "gemini-1.5-flash") -> Dict[str, Any]:
        """Generate and parse a JSON object, returning ``{}`` if parsing fails."""

        result = self.generate(prompt, model=model, temperature=0.0)
        text = result.text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}

    def _log_call(self, result: LLMResult, prompt: str, offline: bool) -> None:
        """Store a compact audit record for every model call."""

        self.call_log.append(
            {
                "model": result.model,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "elapsed_seconds": result.elapsed_seconds,
                "cost": estimate_cost(result.model, result.input_tokens, result.output_tokens),
                "offline_fallback": offline,
                "prompt_chars": len(prompt),
            }
        )


def estimate_tokens(text: str) -> int:
    """Estimate token count when provider metadata is unavailable."""

    return max(1, int(len(text.split()) * 1.3))


def _model_candidates(model: str) -> list:
    """Return configured model followed by current Gemini aliases."""

    if model == RERANKING_MODEL:
        return [model] + RERANKING_MODEL_FALLBACKS
    if model == SYNTHESIS_MODEL:
        return [model] + SYNTHESIS_MODEL_FALLBACKS
    return [model]


COST_PER_1K_TOKENS = {
    "gemini-1.5-flash": {"input": 0.00035, "output": 0.00105},
    "gemini-1.5-pro": {"input": 0.00350, "output": 0.01050},
    "embedding-001": {"input": 0.00010, "output": 0.0},
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int = 0) -> float:
    """Estimate dollar cost from token counts using configurable published rates."""

    rates = COST_PER_1K_TOKENS.get(model, COST_PER_1K_TOKENS["gemini-1.5-flash"])
    return (input_tokens / 1000.0) * rates["input"] + (output_tokens / 1000.0) * rates["output"]
