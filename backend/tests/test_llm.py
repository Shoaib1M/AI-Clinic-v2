"""LLM features: grounding guardrails, fallbacks and the copilot's tools (no network)."""

from __future__ import annotations

from app.llm import complaint, copilot, summary
from app.ml.agent import IntakeState
from tests.fakes import FakeLLM


def allowed(rt):
    return {c["group"] for c in rt.complaints}


# ------------------------------------------------------------------ complaint parsing
def test_keyword_fallback_with_negation(rt):
    p = complaint.parse(rt.kb, FakeLLM(fail=True), "Bad cough and fever since Monday, no chest pain", allowed(rt))
    assert p.source == "keywords"
    assert p.chief == "E_201"
    assert "E_91" in p.positives
    assert "E_53" in p.negatives


def test_gemini_output_is_revalidated(rt):
    fake = FakeLLM(json_reply={"chief": "E_66", "positives": ["E_91", "E_9999", "E_91"], "negatives": ["E_66"]})
    p = complaint.parse(rt.kb, fake, "I can't breathe properly and feel hot", allowed(rt))
    assert p.source == "gemini" and p.chief == "E_66"
    assert p.positives == ["E_91"]  # unknown code and duplicate dropped
    assert p.negatives == []  # cannot deny the chief complaint
    assert "<<<I can't breathe" in fake.prompts[0]  # patient text is fenced as data


def test_unknown_chief_falls_back_to_first_positive(rt):
    fake = FakeLLM(json_reply={"chief": "NONE", "positives": ["E_201"], "negatives": []})
    assert complaint.parse(rt.kb, fake, "cough", allowed(rt)).chief == "E_201"


# ------------------------------------------------------------------ summary guardrails
CASE = {
    "age": 54, "sex": "M", "complaint_text": "chest pain", "chief_text": "pain",
    "facts": [{"id": "F1", "text": "Pain", "feature": "E_53"}, {"id": "F2", "text": "Sweating", "feature": "E_50"}],
    "negatives": [{"id": "N1", "text": "Fever?"}],
    "differential": [{"condition": "Unstable angina", "probability": 0.61, "severity": 2},
                     {"condition": "GERD", "probability": 0.2, "severity": 3}],
    "triage": {"level": "urgent", "reason": "rule"},
    "knowledge": {"Unstable angina": [{"id": "K1", "text": "Chest pain at rest", "feature": "E_14"}], "GERD": []},
}


def test_summary_strips_bad_citations_conditions_and_numbers():
    raw = {"headline": "54M with chest pain [F1]",
           "history": "Pain [F1, F9] with sweating [F2]; denies fever [N1]. Risk is 80% [Z3].",
           "differential": [
               {"condition": "Unstable angina", "supporting": ["F1", "F7", "K1"], "against": ["N1"],
                "comment": "Classic [K1] 95%"},
               {"condition": "Aortic dissection", "supporting": ["F1"], "against": [], "comment": "invented"}],
           "consider_asking": ["Onset? [F2]"]}
    note = summary.validate(raw, CASE)
    assert "[F1]" in note["history"] and "F9" not in note["history"]
    assert "%" not in note["history"] and "%" not in note["differential"][0]["comment"]
    assert [d["condition"] for d in note["differential"]] == ["Unstable angina"]  # no invented conditions
    assert note["differential"][0]["supporting"] == ["F1", "K1"]
    assert note["differential"][0]["probability"] == 0.61  # the model's number, not the LLM's


def test_summary_fallback_when_llm_down():
    note, source = summary.write_summary(FakeLLM(fail=True), CASE)
    assert source == "template"
    assert note["differential"][0]["condition"] == "Unstable angina"
    assert "[F1]" in note["history"]


def test_summary_prompt_contains_grounding(rt):
    fake = FakeLLM(json_reply={"headline": "h", "history": "Pain [F1]", "differential": [], "consider_asking": []})
    note, source = summary.write_summary(fake, CASE)
    assert source == "fake-gemini"
    assert "[K1] Chest pain at rest" in fake.prompts[0] and "URGENT" in fake.prompts[0]


# ------------------------------------------------------------------ copilot tools
def _tools(rt):
    st = IntakeState(54, "M", ["E_53", "E_50"], ["E_53", "E_50", "E_91"])
    probs = rt.agent.posterior(st)
    top = probs.argsort()[::-1][:4]
    case = dict(CASE, differential=[{"condition": rt.kb.conditions[i].name, "probability": float(probs[i]),
                                     "severity": rt.kb.conditions[i].severity} for i in top])
    return copilot.CopilotTools(rt, case, st, []), case


def test_copilot_tools(rt):
    tools, case = _tools(rt)
    a, b = case["differential"][0]["condition"], case["differential"][1]["condition"]
    assert tools("get_case", {})["differential"][0]["condition"] == a
    exp = tools("explain_condition", {"condition": a})
    assert exp["typical_findings"] and {r["this_patient"] for r in exp["typical_findings"]} <= {
        "present", "denied", "not asked"}
    cmp_ = tools("compare_conditions", {"a": a, "b": b})["separating_questions"]
    assert cmp_ and all(q["code"] not in ("E_53", "E_50", "E_91") for q in cmp_)
    sug = tools("suggest_questions", {"n": 3})["questions"]
    assert 1 <= len(sug) <= 3
    wi = tools("what_if", {"answers": [{"code": sug[0]["code"], "present": True}]})
    assert abs(sum(d["probability"] for d in wi["differential"]) - 1) < 0.5  # top-5 of a distribution


def test_copilot_rejects_bad_tool_args(rt):
    tools, _ = _tools(rt)
    import pytest

    with pytest.raises(ValueError):
        tools("what_if", {"answers": [{"code": "E_53~detail", "present": True}]})
    with pytest.raises(ValueError):
        tools("explain_condition", {"condition": "Dragon pox"})


def test_copilot_loop_returns_trace(rt):
    tools, case = _tools(rt)
    fake = FakeLLM(tool_script=[("get_case", {}), ("explain_condition", {"condition": "Nonexistent"})],
                   final_text="Most likely X [F1].")
    res = copilot.run(fake, tools, [{"role": "user", "text": "What should I ask next?"}])
    assert res.text.startswith("Most likely")
    assert [t["tool"] for t in res.trace] == ["get_case", "explain_condition"]
    assert res.trace[1]["ok"] is False  # tool errors are reported back, not raised
