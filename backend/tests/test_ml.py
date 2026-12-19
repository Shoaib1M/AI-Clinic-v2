"""Knowledge base, encoding, agent maths, stopping rules and triage."""

from __future__ import annotations

import numpy as np
import pytest

from app.errors import AppError
from app.ml.agent import BUDGET, CONFIDENT, EMERGENCY_STOP, AgentConfig, IntakeAgent, IntakeState, entropy
from app.ml.questions import answer_tokens, question_card
from app.ml.triage import Triage


# ------------------------------------------------------------------ knowledge base
def test_kb_shape(kb):
    assert kb.n_classes == 49
    assert kb.n_features == 903
    assert kb.detail_of == {"E_53": "E_53~detail", "E_129": "E_129~detail", "E_151": "E_151~detail"}
    assert kb.n_inputs == kb.n_features + kb.n_groups + 4
    assert all(kb.feature_group < kb.n_groups)


def test_token_features(kb):
    assert kb.token_features("E_91") == [(kb.feature_index["E_91"], 1.0)]
    (idx, val), = kb.token_features("E_56_@_7")  # pain intensity 7/10 -> one scaled feature
    assert val == pytest.approx(0.7)
    assert kb.token_features("E_55_@_V_123") == []  # default value ("nowhere") sets nothing
    with pytest.raises(KeyError):
        kb.token_features("E_999")


def test_encode_distinguishes_unknown_from_denied(kb):
    unknown = kb.encode(["E_53"], ["E_53"], 40, "F")
    denied = kb.encode(["E_53"], ["E_53", "E_91"], 40, "F")
    gi = kb.n_features + kb.group_index["E_91"]
    assert unknown[gi] == 0 and denied[gi] == 1  # same features, different asked mask
    assert unknown[kb.feature_index["E_91"]] == denied[kb.feature_index["E_91"]] == 0


def test_detail_card_semantics(kb):
    # "no pain" makes the pain detail card known-absent; "yes pain" leaves it pending
    assert "E_53~detail" in kb.effective_asked([], ["E_53"])
    assert "E_53~detail" not in kb.effective_asked(["E_53"], ["E_53"])
    assert kb.pending_detail(["E_53"], ["E_53"]) == "E_53~detail"
    assert kb.pending_detail(["E_53", "E_56_@_4"], ["E_53", "E_53~detail"]) is None


# ------------------------------------------------------------------ agent maths (fake predictor)
@pytest.fixture()
def toy_agent(kb):
    """Agent whose 'classifier' is naive Bayes on the likelihood table: lets us test the policy alone."""
    rng = np.random.default_rng(0)
    L = rng.uniform(0.05, 0.95, size=(kb.n_groups, kb.n_classes))

    def predict(x):
        asked = x[:, kb.n_features : kb.n_features + kb.n_groups] > 0.5
        pos = np.zeros_like(asked)
        for g in range(kb.n_groups):
            pos[:, g] = x[:, : kb.n_features][:, kb.feature_group == g].max(1) > 0
        logp = np.where(asked[:, :, None], np.where(pos[:, :, None], np.log(L), np.log(1 - L)), 0).sum(1)
        return logp

    return IntakeAgent(kb, predict, L, 1.0, AgentConfig(confidence=0.99, max_questions=8, min_gain=1e-6))


def test_eig_properties(toy_agent, kb):
    p = np.full(kb.n_classes, 1 / kb.n_classes)
    g = toy_agent.expected_gains(p, {"E_91"})
    assert g[kb.group_index["E_91"]] == -np.inf  # asked
    assert g[kb.group_index["E_53~detail"]] == -np.inf  # detail cards are never chosen
    finite = g[np.isfinite(g)]
    assert (finite >= -1e-9).all()  # information never hurts in expectation
    assert finite.max() <= np.log(2) + 1e-9  # a yes/no question gives at most 1 bit
    certain = np.eye(kb.n_classes)[0]
    assert np.nanmax(toy_agent.expected_gains(certain, set())) < 1e-9


def test_batch_matches_single(toy_agent, kb):
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.ones(kb.n_classes), size=3)
    asked = np.zeros((3, kb.n_groups), dtype=bool)
    asked[1, 5] = True
    batch = toy_agent.expected_gains_batch(probs, asked)
    for i in range(3):
        single = toy_agent.expected_gains(probs[i], {kb.groups[j] for j in np.where(asked[i])[0]})
        assert np.allclose(np.nan_to_num(batch[i], neginf=-1), np.nan_to_num(single, neginf=-1))


def test_step_asks_highest_gain_and_respects_budget(toy_agent, kb):
    st = IntakeState(30, "M", ["E_91"], ["E_91"])
    turn = toy_agent.step(st)
    assert not turn.done and turn.next_group == turn.ranking[0][0]
    st.asked += [g for g in kb.groups if not kb.is_detail(g) and g not in st.asked][:8]
    assert toy_agent.step(st).reason == BUDGET


def test_detail_card_forced_after_yes(toy_agent):
    st = IntakeState(30, "M", ["E_53"], ["E_53"])
    assert toy_agent.step(st).next_group == "E_53~detail"


def test_confident_stop_needs_minimum_questions(kb, toy_agent):
    sure = lambda x: np.tile(np.r_[20.0, np.zeros(kb.n_classes - 1)], (len(x), 1))  # noqa: E731
    agent = IntakeAgent(kb, sure, toy_agent.L, 1.0, AgentConfig(confidence=0.9, min_questions=2, min_gain=0))
    st = IntakeState(30, "F", ["E_91"], ["E_91"])
    first = agent.step(st)
    assert not first.done  # confident but nothing asked yet: keep asking
    st.asked += [first.next_group, "E_201"]
    assert agent.step(st).reason == CONFIDENT


def test_complaint_facts_are_not_questions():
    st = IntakeState(30, "F", ["E_201", "E_91"], ["E_201", "E_91", "E_53"], prefilled=3)
    assert st.questions_asked == 0
    st.asked.append("E_66")
    assert st.questions_asked == 1


def test_emergency_red_flag_stops_interview(toy_agent):
    st = IntakeState(60, "M", ["E_53", "E_159"], ["E_53", "E_159"])  # lost consciousness
    turn = toy_agent.step(st)
    assert turn.done and turn.reason == EMERGENCY_STOP and turn.triage.level == "emergency"


def test_entropy():
    assert entropy(np.array([0.5, 0.5])) == pytest.approx(np.log(2))
    assert entropy(np.array([1.0, 0.0])) == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------ triage
def test_red_flag_rules(kb):
    t = Triage(kb)
    uniform = np.full(kb.n_classes, 1 / kb.n_classes)
    assert t.assess(["E_14"], uniform).level == "emergency"  # chest pain at rest
    assert t.assess(["E_45"], uniform).flags[0]["rule"] == "hemoptysis"
    chest = next(iter(t._chest_tokens))
    assert any(f["rule"] == "acs_pattern" for f in t.red_flags(["E_53", chest, "E_50"]))
    assert not any(f["rule"] == "acs_pattern" for f in t.red_flags(["E_53", "E_50"]))  # pain elsewhere


def test_risk_rule(kb):
    t = Triage(kb, urgent_threshold=0.35, critical_threshold=0.2)
    p = np.zeros(kb.n_classes)
    mild = next(c.index for c in kb.conditions if c.severity == 5)
    crit = next(c.index for c in kb.conditions if c.severity == 1)
    p[mild] = 1.0
    assert t.assess([], p).level == "routine"
    p[mild], p[crit] = 0.75, 0.25
    assert t.assess([], p).level == "emergency"


def test_vectorised_rules_match_token_rules(kb):
    t = Triage(kb)
    present = np.zeros((2, kb.n_features), dtype=bool)
    present[0, kb.feature_index["E_159"]] = True
    assert list(t.red_flag_levels_matrix(present)) == [2, 0]


# ------------------------------------------------------------------ question cards
def test_question_cards(kb):
    assert question_card(kb, "E_91")["kind"] == "yes_no"
    card = question_card(kb, "E_53~detail")
    assert card["kind"] == "details"
    kinds = {f["code"]: f["kind"] for f in card["fields"]}
    assert kinds["E_56"] == "scale" and kinds["E_55"] == "multi"
    loc = next(f for f in card["fields"] if f["code"] == "E_55")
    assert loc["searchable"] and all(o["value"] != "V_123" for o in loc["options"])


def test_answer_tokens_validation(kb):
    assert answer_tokens(kb, "E_91", {"present": True}) == ["E_91"]
    assert answer_tokens(kb, "E_91", {"present": False}) == []
    toks = answer_tokens(kb, "E_53~detail", {"values": {"E_56": 7, "E_55": ["V_29"], "E_59": 0}})
    assert toks == ["E_56_@_7", "E_55_@_V_29"]  # intensity 0 is the default, so no token
    with pytest.raises(AppError):
        answer_tokens(kb, "E_53~detail", {"values": {"E_56": 11}})
    with pytest.raises(AppError):
        answer_tokens(kb, "E_53~detail", {"values": {"E_91": True}})  # not part of this card
    with pytest.raises(AppError):
        answer_tokens(kb, "E_53~detail", {"values": {"E_55": ["V_9999"]}})


# ------------------------------------------------------------------ the real model
def test_real_model_beats_chief_complaint_alone(rt, demo_cases):
    """End-to-end: the exported ONNX model + agent on held-out DDXPlus patients."""
    from tests.conftest import oracle

    kb, agent = rt.kb, rt.agent
    hits = top3 = asked = 0
    cases = demo_cases[::3][:80]
    for case in cases:
        answer = oracle(kb, case)
        chief = case["initial"]
        st = IntakeState(case["age"], case["sex"], [chief], [chief])

        def ans(g, answer=answer):
            a = answer(g)
            if "present" in a:
                return [g] if a["present"] else []
            return answer_tokens(kb, g, a)

        final, turn, n = agent.simulate(st, ans)
        top = [kb.conditions[i].name for i in turn.probs.argsort()[::-1][:3]]
        hits += top[0] == case["pathology"]
        top3 += case["pathology"] in top
        asked += n
        assert n <= agent.config.max_questions
    assert top3 / len(cases) >= 0.9
    assert hits / len(cases) >= 0.75
    assert asked / len(cases) < 12
