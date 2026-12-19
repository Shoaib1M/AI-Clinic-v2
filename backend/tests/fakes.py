"""Test doubles."""

from __future__ import annotations

from app.llm.gemini import LLM, ChatResult, LLMUnavailable


class FakeLLM(LLM):
    """Scripted LLM. ``json_reply`` may be a dict or a callable(system, prompt, schema) -> dict.
    ``tool_script`` is a list of (tool_name, args) the fake 'model' calls before answering."""

    model = "fake-gemini"

    def __init__(self, json_reply=None, tool_script=None, final_text="ok", fail=False):
        self.json_reply, self.tool_script, self.final_text, self.fail = json_reply, tool_script or [], final_text, fail
        self.prompts: list[str] = []

    def generate_json(self, system, prompt, schema):
        self.prompts.append(prompt)
        if self.fail or self.json_reply is None:
            raise LLMUnavailable("fake failure")
        return self.json_reply(system, prompt, schema) if callable(self.json_reply) else self.json_reply

    def run_tools(self, system, history, tools, call, max_rounds=5):
        if self.fail:
            raise LLMUnavailable("fake failure")
        names = {t["name"] for t in tools}
        trace = []
        for name, args in self.tool_script[:max_rounds]:
            assert name in names, f"tool {name} not declared"
            try:
                result, ok = call(name, args), True
            except Exception as exc:  # noqa: BLE001
                result, ok = {"error": str(exc)}, False
            trace.append({"tool": name, "args": args, "ok": ok, "result": result})
        return ChatResult(self.final_text, trace, self.model, 1, 10)
