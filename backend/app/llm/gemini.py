"""Thin wrapper around the Gemini API (google-genai SDK).

Everything the app needs from an LLM goes through ``LLM`` so tests can swap in a fake and the
app keeps working (with deterministic fallbacks) when no key is configured or the API fails.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


class LLMUnavailable(Exception):
    pass


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class ChatResult:
    text: str
    trace: list[dict] = field(default_factory=list)
    model: str = ""
    latency_ms: int = 0
    tokens: int | None = None


class LLM:
    """Interface. ``GeminiLLM`` is the real one; tests use ``tests.fakes.FakeLLM``."""

    model: str = "none"

    def generate_json(self, system: str, prompt: str, schema: dict) -> dict:
        raise LLMUnavailable("no LLM configured")

    def run_tools(self, system: str, history: list[dict], tools: list[dict],
                  call: Callable[[str, dict], Any], max_rounds: int = 5) -> ChatResult:
        raise LLMUnavailable("no LLM configured")


def _retryable(exc: Exception) -> bool:
    """Server-side or transport failures are worth trying on the next model; 4xx are not."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code >= 500 or code == 429
    return True  # timeouts / connection errors


class GeminiLLM(LLM):
    """Gemini with a model fallback chain: e.g. gemini-3.8-flash, then gemini-3.5-flash-lite when the
    first is overloaded (503) or slow (timeout). ``self.model`` reports the model that answered last."""

    def __init__(self, api_key: str, model: str, timeout_s: float = 30.0, fallbacks: list[str] | None = None):
        from google import genai
        from google.genai import types

        self.types = types
        self.models = [model, *[m for m in (fallbacks or []) if m and m != model]]
        self.model = model
        self.cooldown: dict[str, float] = {}  # circuit breaker: model -> time it may be tried again
        self.cooldown_s = 120.0
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
            timeout=int(timeout_s * 1000), retry_options=types.HttpRetryOptions(attempts=1)))

    def _generate(self, contents, config):
        last: Exception | None = None
        now = time.monotonic()
        healthy = [m for m in self.models if self.cooldown.get(m, 0) <= now] or self.models[-1:]
        for m in healthy:
            try:
                resp = self.client.models.generate_content(model=m, contents=contents, config=config)
                self.model = m
                self.cooldown.pop(m, None)
                return resp
            except Exception as exc:  # noqa: BLE001
                last = exc
                if _retryable(exc):
                    self.cooldown[m] = time.monotonic() + self.cooldown_s
                log.warning("gemini %s failed (%s)%s", m, getattr(exc, "code", exc.__class__.__name__),
                            ", trying next model" if _retryable(exc) else "")
                if not _retryable(exc):
                    break
        raise LLMUnavailable(str(last)) from last

    def generate_json(self, system: str, prompt: str, schema: dict) -> dict:
        t = self.types
        config = t.GenerateContentConfig(system_instruction=system, temperature=0.2,
                                         response_mime_type="application/json", response_json_schema=schema)
        resp = self._generate(prompt, config)
        try:
            return json.loads(resp.text)
        except (TypeError, ValueError) as exc:  # empty or blocked response
            raise LLMUnavailable("invalid JSON from model") from exc

    def run_tools(self, system: str, history: list[dict], tools: list[dict],
                  call: Callable[[str, dict], Any], max_rounds: int = 5) -> ChatResult:
        """Manual function-calling loop: model -> tool calls -> results -> model ... -> answer."""
        t = self.types
        decls = [t.FunctionDeclaration(name=x["name"], description=x["description"],
                                       parameters_json_schema=x["parameters"]) for x in tools]
        config = t.GenerateContentConfig(
            system_instruction=system, temperature=0.3, tools=[t.Tool(function_declarations=decls)],
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
        )
        contents = [t.Content(role="user" if m["role"] == "user" else "model",
                              parts=[t.Part.from_text(text=m["text"])]) for m in history]
        trace: list[dict] = []
        start = time.perf_counter()
        tokens = 0
        try:
            for _ in range(max_rounds):
                resp = self._generate(contents, config)
                if resp.usage_metadata and resp.usage_metadata.total_token_count:
                    tokens += resp.usage_metadata.total_token_count
                calls = resp.function_calls or []
                if not calls:
                    return ChatResult(resp.text or "", trace, self.model,
                                      int((time.perf_counter() - start) * 1000), tokens)
                contents.append(resp.candidates[0].content)
                parts = []
                for fc in calls:
                    args = dict(fc.args or {})
                    try:
                        result = call(fc.name, args)
                        ok = True
                    except Exception as exc:  # noqa: BLE001 - report tool errors back to the model
                        result, ok = {"error": str(exc)}, False
                    trace.append({"tool": fc.name, "args": args, "ok": ok, "result": result})
                    parts.append(t.Part.from_function_response(name=fc.name, response={"result": result}))
                contents.append(t.Content(role="user", parts=parts))
            # out of rounds: ask for a final answer without tools
            final = self._generate(contents, t.GenerateContentConfig(system_instruction=system, temperature=0.3))
            return ChatResult(final.text or "", trace, self.model, int((time.perf_counter() - start) * 1000), tokens)
        except LLMUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("gemini run_tools failed: %s", exc.__class__.__name__)
            raise LLMUnavailable(str(exc)) from exc


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        from app.config import get_settings

        s = get_settings()
        fallbacks = [m.strip() for m in s.gemini_fallback_models.split(",")]
        _llm = GeminiLLM(s.gemini_api_key, s.gemini_model, s.gemini_timeout_s, fallbacks) if s.llm_enabled else LLM()
    return _llm


def set_llm(llm: LLM | None) -> None:  # tests
    global _llm
    _llm = llm
