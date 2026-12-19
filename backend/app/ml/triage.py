"""Deterministic urgency triage. The LLM never decides urgency.

Two layers, both rule-based and auditable:

1. Red-flag rules on what the patient reported (e.g. lost consciousness, chest pain at
   rest, stridor). Any match escalates to EMERGENCY regardless of the model.
2. A risk rule on the calibrated differential: the probability mass on DDXPlus conditions
   with severity 1-2 ("urgent conditions"). Thresholds are chosen on the validation set
   to keep missed urgent cases low (see training/evaluate_agent.py and docs/EVALUATION.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from app.ml.kb import KnowledgeBase

EMERGENCY, URGENT, ROUTINE = "emergency", "urgent", "routine"
LEVEL_ORDER = {ROUTINE: 0, URGENT: 1, EMERGENCY: 2}


@dataclass(frozen=True)
class RedFlagRule:
    id: str
    level: str
    message: str
    all_of: tuple[str, ...] = ()  # tokens or evidence codes that must all be present
    any_of: tuple[str, ...] = ()  # at least one of these (if given)


# Evidence codes refer to release_evidences.json. "@chest_pain" is a derived fact.
RULES: tuple[RedFlagRule, ...] = (
    RedFlagRule("loss_of_consciousness", EMERGENCY, "Reported loss of consciousness", all_of=("E_159",)),
    RedFlagRule("hematemesis", EMERGENCY, "Vomiting blood or coffee-ground material", all_of=("E_210",)),
    RedFlagRule("chest_pain_rest", EMERGENCY, "Chest pain at rest", all_of=("E_14",)),
    RedFlagRule("stridor", EMERGENCY, "High-pitched breathing (possible airway obstruction)", all_of=("E_194",)),
    RedFlagRule("facial_weakness", EMERGENCY, "One-sided facial weakness or paralysis", all_of=("E_156",)),
    RedFlagRule("ebola_contact", EMERGENCY, "Contact with an Ebola case: isolate and escalate", all_of=("E_73",)),
    RedFlagRule("airway_allergy", EMERGENCY, "Breathing difficulty after allergen exposure or with swelling",
                all_of=("E_66",), any_of=("E_42", "E_151")),
    RedFlagRule("acs_pattern", EMERGENCY, "Chest pain with sweating or jaw pain (possible cardiac event)",
                all_of=("@chest_pain",), any_of=("E_50", "E_38")),
    RedFlagRule("hemoptysis", URGENT, "Coughing up blood", all_of=("E_45",)),
    RedFlagRule("gi_bleed", URGENT, "Black stools with light-headedness", all_of=("E_140",), any_of=("E_82", "E_154")),
    RedFlagRule("arrhythmia_symptoms", URGENT, "Very irregular heartbeat with dizziness",
                all_of=("E_164",), any_of=("E_82", "E_76")),
    RedFlagRule("ascending_weakness", URGENT, "Weakness and numbness in both arms or legs",
                all_of=("E_84", "E_157")),
    RedFlagRule("severe_dyspnea_minimal_effort", URGENT, "Out of breath with minimal effort", all_of=("E_64",)),
)


@dataclass
class TriageResult:
    level: str
    urgent_probability: float
    critical_probability: float
    flags: list[dict] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "urgent_probability": round(self.urgent_probability, 4),
            "critical_probability": round(self.critical_probability, 4),
            "flags": self.flags,
            "reason": self.reason,
        }


class Triage:
    def __init__(self, kb: KnowledgeBase, urgent_threshold: float = 0.35, critical_threshold: float = 0.2):
        self.kb = kb
        self.urgent_threshold = urgent_threshold
        self.critical_threshold = critical_threshold
        self.urgent_mask = np.array([c.severity <= 2 for c in kb.conditions])
        self.critical_mask = np.array([c.severity == 1 for c in kb.conditions])
        chest = re.compile(r"chest|breast|sternum|thora", re.I)
        self._chest_tokens = {
            f"E_55_@_{v}" for v, meaning in kb.evidences["E_55"].values.items() if chest.search(meaning)
        }

    def facts(self, tokens: list[str]) -> set[str]:
        facts = set(tokens)
        facts.update(t.split("_@_")[0] for t in tokens)
        if "E_53" in facts and facts & self._chest_tokens:
            facts.add("@chest_pain")
        return facts

    def red_flags(self, tokens: list[str]) -> list[dict]:
        facts = self.facts(tokens)
        hits = []
        for r in RULES:
            if all(a in facts for a in r.all_of) and (not r.any_of or any(a in facts for a in r.any_of)):
                hits.append({"rule": r.id, "level": r.level, "message": r.message})
        return hits

    def red_flag_levels_matrix(self, present: np.ndarray) -> np.ndarray:
        """Vectorised rules for evaluation. present: (N, n_features) bool of revealed positive features.
        Returns (N,) int level (0 routine, 1 urgent, 2 emergency) from red-flag rules only."""
        kb = self.kb
        fi = kb.feature_index

        def has(code: str) -> np.ndarray:
            if code == "@chest_pain":
                chest = [fi[t] for t in self._chest_tokens if t in fi]
                return present[:, fi["E_53"]] & present[:, chest].any(1)
            return present[:, fi[code]]

        level = np.zeros(len(present), dtype=np.int8)
        for r in RULES:
            hit = np.ones(len(present), dtype=bool)
            for a in r.all_of:
                hit &= has(a)
            if r.any_of:
                hit &= np.any([has(a) for a in r.any_of], axis=0)
            level = np.maximum(level, np.where(hit, LEVEL_ORDER[r.level], 0).astype(np.int8))
        return level

    def assess(self, tokens: list[str], probs: np.ndarray) -> TriageResult:
        p_urgent = float(probs[self.urgent_mask].sum())
        p_critical = float(probs[self.critical_mask].sum())
        flags = self.red_flags(tokens)
        level, reason = ROUTINE, "No red flags and low probability of urgent conditions"
        if p_urgent >= self.urgent_threshold:
            level, reason = URGENT, f"{p_urgent:.0%} probability mass on urgent conditions"
        if p_critical >= self.critical_threshold:
            level, reason = EMERGENCY, f"{p_critical:.0%} probability mass on critical conditions"
        for f in flags:
            if LEVEL_ORDER[f["level"]] > LEVEL_ORDER[level]:
                level, reason = f["level"], f["message"]
            elif LEVEL_ORDER[f["level"]] == LEVEL_ORDER[level] and level != ROUTINE and "probability" in reason:
                reason = f["message"]
        return TriageResult(level, p_urgent, p_critical, flags, reason)
