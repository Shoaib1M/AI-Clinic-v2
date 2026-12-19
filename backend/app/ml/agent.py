"""The adaptive intake agent.

Loop, one question per turn::

    belief  = calibrated classifier posterior p(condition | answers so far)
    for every unasked question group g:
        p_yes(g)       = sum_d p(d) * L[g, d]              L = P(group positive | condition)
        EIG(g)         = H(p) - [p_yes H(p | yes) + p_no H(p | no)]    (Bayesian look-ahead)
    stop if  max p >= confidence  |  questions >= budget  |  max EIG < min_gain
    else ask argmax EIG

The classifier is the belief model (it sees every answer jointly); the likelihood table is
only used to look one step ahead cheaply, which keeps a turn under a millisecond on CPU.
Urgency is decided by ``triage.Triage`` (deterministic rules), never by the LLM.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.ml.kb import KnowledgeBase
from app.ml.triage import Triage, TriageResult

# Stop reasons
CONFIDENT = "confident"
BUDGET = "question_budget_reached"
NO_GAIN = "no_informative_question"
EMERGENCY_STOP = "emergency_red_flag"


class Predictor(Protocol):
    def __call__(self, x: np.ndarray) -> np.ndarray:  # (B, n_inputs) -> logits (B, n_classes)
        ...


@dataclass
class AgentConfig:
    confidence: float = 0.85  # stop when the top condition reaches this calibrated probability
    min_questions: int = 3  # never stop as "confident" before asking this many (guards early overconfidence)
    max_questions: int = 20
    min_gain: float = 0.01  # nats
    refer_below: float = 0.5  # top-1 below this at stop -> "uncertain, refer to clinician"
    stop_on_emergency: bool = True


@dataclass
class IntakeState:
    age: float
    sex: str
    tokens: list[str] = field(default_factory=list)  # positive answers (DDXPlus tokens)
    asked: list[str] = field(default_factory=list)  # question groups whose answer is known, in order
    prefilled: int = 1  # entries of ``asked`` that came from the chief complaint, not from questions

    def copy(self) -> IntakeState:
        return IntakeState(self.age, self.sex, list(self.tokens), list(self.asked), self.prefilled)

    @property
    def questions_asked(self) -> int:
        return max(0, len(self.asked) - self.prefilled)


@dataclass
class Turn:
    probs: np.ndarray
    done: bool
    reason: str | None
    next_group: str | None
    ranking: list[tuple[str, float]]  # top candidate questions by EIG
    entropy: float
    triage: TriageResult


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=axis)


class IntakeAgent:
    def __init__(
        self,
        kb: KnowledgeBase,
        predictor: Predictor,
        likelihood: np.ndarray,  # (G, D) P(group positive | condition)
        temperature: float = 1.0,
        config: AgentConfig | None = None,
        triage: Triage | None = None,
        selector: str = "eig",  # "eig" | "random" (baseline for evaluation)
        rng: np.random.Generator | None = None,
    ):
        self.kb = kb
        self.predictor = predictor
        self.L = np.clip(likelihood.astype(np.float64), 1e-4, 1 - 1e-4)
        self.temperature = temperature
        self.config = config or AgentConfig()
        self.triage = triage or Triage(kb)
        self.selector = selector
        self.rng = rng or np.random.default_rng(0)
        self.gindex = kb.group_index
        self.askable = kb.askable_mask

    # ------------------------------------------------------------------ belief
    def posterior(self, state: IntakeState) -> np.ndarray:
        x = self.kb.encode(state.tokens, state.asked, state.age, state.sex)[None]
        return self.posterior_batch(x)[0]

    def posterior_batch(self, x: np.ndarray) -> np.ndarray:
        z = self.predictor(x).astype(np.float64) / self.temperature
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    # ------------------------------------------------------------------ question choice
    def expected_gains(self, probs: np.ndarray, asked: set[str]) -> np.ndarray:
        """EIG (nats) for every group; asked groups get -inf."""
        mask = np.zeros((1, self.kb.n_groups), dtype=bool)
        for g in asked:
            mask[0, self.gindex[g]] = True
        return self.expected_gains_batch(probs[None], mask)[0]

    def expected_gains_batch(self, probs: np.ndarray, asked: np.ndarray) -> np.ndarray:
        """Vectorised EIG. probs (N, D), asked (N, G) bool -> gains (N, G)."""
        L = self.L  # (G, D)
        p_yes = probs @ L.T  # (N, G)
        joint_yes = probs[:, None, :] * L[None]  # (N, G, D)
        joint_no = probs[:, None, :] - joint_yes
        post_yes = joint_yes / np.clip(p_yes[..., None], 1e-12, None)
        post_no = joint_no / np.clip(1 - p_yes[..., None], 1e-12, None)
        h_after = p_yes * entropy(post_yes) + (1 - p_yes) * entropy(post_no)
        gains = entropy(probs)[:, None] - h_after
        gains[asked] = -np.inf
        gains[:, ~self.askable] = -np.inf  # detail cards are asked automatically, never chosen
        return gains

    def separation(self, group: str, probs: np.ndarray, k: int = 3) -> list[dict]:
        """Which likely conditions this question tells apart (for the 'why this question' UI)."""
        gi = self.gindex[group]
        top = np.argsort(-probs)[:6]
        rows = [{"condition": self.kb.conditions[d].name, "probability": float(probs[d]),
                 "p_yes": float(self.L[gi, d])} for d in top]
        rows.sort(key=lambda r: -abs(r["p_yes"] - 0.5) * r["probability"])
        return rows[:k]

    # ------------------------------------------------------------------ one turn
    def step(self, state: IntakeState, probs: np.ndarray | None = None) -> Turn:
        cfg = self.config
        if probs is None:
            probs = self.posterior(state)
        tri = self.triage.assess(state.tokens, probs)
        h = float(entropy(probs))
        asked = self.kb.effective_asked(state.tokens, state.asked)
        n_asked = state.questions_asked  # facts from the chief complaint are not questions

        gains = self.expected_gains(probs, asked)
        order = np.argsort(-gains)
        ranking = [(self.kb.groups[i], float(gains[i])) for i in order[:5] if np.isfinite(gains[i])]

        reason = None
        if cfg.stop_on_emergency and any(f["level"] == "emergency" for f in tri.flags):
            reason = EMERGENCY_STOP
        elif probs.max() >= cfg.confidence and n_asked >= cfg.min_questions:
            reason = CONFIDENT
        elif n_asked >= cfg.max_questions:
            reason = BUDGET
        elif not ranking or ranking[0][1] < cfg.min_gain:
            reason = NO_GAIN
        if reason:
            return Turn(probs, True, reason, None, ranking, h, tri)

        detail = self.kb.pending_detail(state.tokens, state.asked)
        if detail:  # "yes, I have pain" -> "where, what kind, how strong?"
            return Turn(probs, False, None, detail, ranking, h, tri)

        if self.selector == "random":
            candidates = [g for g in self.kb.groups if g not in asked and not self.kb.is_detail(g)]
            nxt = candidates[self.rng.integers(len(candidates))]
        else:
            nxt = ranking[0][0]
        return Turn(probs, False, None, nxt, ranking, h, tri)

    # ------------------------------------------------------------------ simulation
    def simulate(self, state: IntakeState, answer: Callable[[str], list[str]]) -> tuple[IntakeState, Turn, int]:
        """Run a full interview against an oracle ``answer(group) -> positive tokens``."""
        state = state.copy()
        while True:
            turn = self.step(state)
            if turn.done:
                return state, turn, state.questions_asked
            state.asked.append(turn.next_group)
            state.tokens.extend(answer(turn.next_group))
