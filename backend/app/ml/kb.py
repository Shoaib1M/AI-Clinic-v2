"""DDXPlus knowledge base: evidences, question groups, conditions and the feature layout.

The same module is used by the offline training scripts and by the running API, so the
encoding of a patient state is defined in exactly one place.

Terminology
-----------
evidence   one DDXPlus item, e.g. ``E_91`` (fever) or ``E_56`` (pain intensity)
group      a question the agent can ask. Most groups are one evidence. A parent with follow-up
           sub-questions is split in two: the yes/no question (``E_53`` "pain?") and a
           detail card (``E_53~detail``: location, character, intensity, ...). The detail
           card can only be asked after a "yes", and the agent always asks it next.
token      one observed value, e.g. ``E_91`` or ``E_54_@_V_112`` or ``E_56_@_6``.
feature    a column in the model input vector.

Model input (``KnowledgeBase.encode``)::

    [ evidence features (F) | asked mask per group (G) | age/100, age<5, age>=65, sex=M ]

An evidence feature is 0 when the value is absent *or* unknown; the asked mask tells the
two apart. That is what lets one model score a patient after any number of questions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DETAIL = "~detail"
DEMO_FEATURES = ("age_scaled", "age_under_5", "age_65_plus", "sex_male")


@dataclass(frozen=True)
class Evidence:
    code: str
    parent: str
    question: str
    data_type: str  # B (binary) | C (categorical) | M (multi-choice)
    is_antecedent: bool
    default: object
    values: dict[str, str]  # value code -> English meaning (C/M only)
    numeric: bool  # C evidences whose values are 0..10 scales


@dataclass(frozen=True)
class Condition:
    index: int
    name: str  # English name, as used in the patient files
    name_fr: str
    icd10: str
    severity: int  # 1 = most severe ... 5 = mild

    @property
    def urgent(self) -> bool:
        return self.severity <= 2


@dataclass
class KnowledgeBase:
    evidences: dict[str, Evidence]
    conditions: list[Condition]
    groups: list[str]  # parent evidence codes, in a fixed order
    feature_names: list[str]
    feature_index: dict[str, int]
    feature_group: np.ndarray  # (F,) group index of each feature
    numeric_features: dict[str, int] = field(default_factory=dict)  # evidence -> feature for 0..10 scales
    children: dict[str, list[str]] = field(default_factory=dict)
    detail_of: dict[str, str] = field(default_factory=dict)  # parent group -> its detail group
    evidence_group: dict[str, str] = field(default_factory=dict)  # evidence code -> group name

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_files(cls, evidences_path: str | Path, conditions_path: str | Path) -> KnowledgeBase:
        raw_e = json.loads(Path(evidences_path).read_text(encoding="utf-8"))
        raw_c = json.loads(Path(conditions_path).read_text(encoding="utf-8"))
        return cls.from_dicts(raw_e, raw_c)

    @classmethod
    def from_dicts(cls, raw_e: dict, raw_c: dict) -> KnowledgeBase:
        evidences: dict[str, Evidence] = {}
        for code in sorted(raw_e, key=_code_key):
            v = raw_e[code]
            values = {str(k): m.get("en", str(k)) for k, m in v.get("value_meaning", {}).items()}
            possible = v.get("possible-values", [])
            numeric = v["data_type"] == "C" and bool(possible) and isinstance(possible[0], int)
            parent = v["code_question"]
            if parent not in raw_e:  # a few parents were removed from the release
                parent = code
            if not values and possible and not numeric:
                values = {str(p): str(p) for p in possible}
            evidences[code] = Evidence(
                code=code,
                parent=parent,
                question=v["question_en"].strip(),
                data_type=v["data_type"],
                is_antecedent=bool(v["is_antecedent"]),
                default=v["default_value"],
                values=values,
                numeric=numeric,
            )

        conditions = [
            Condition(
                index=i,
                name=c["cond-name-eng"],
                name_fr=c["cond-name-fr"],
                icd10=c.get("icd10-id", ""),
                severity=int(c["severity"]),
            )
            for i, c in enumerate(sorted(raw_c.values(), key=lambda c: c["cond-name-eng"]))
        ]

        parents = [c for c, e in evidences.items() if e.parent == c]
        children: dict[str, list[str]] = {g: [] for g in parents}
        for code, e in evidences.items():
            if e.parent != code:
                children[e.parent].append(code)
        groups: list[str] = []
        detail_of: dict[str, str] = {}
        evidence_group: dict[str, str] = {}
        for g in parents:
            groups.append(g)
            evidence_group[g] = g
            if children[g]:
                detail_of[g] = f"{g}{DETAIL}"
                groups.append(detail_of[g])
                for ch in children[g]:
                    evidence_group[ch] = detail_of[g]

        names: list[str] = []
        fgroup: list[int] = []
        numeric_features: dict[str, int] = {}
        gindex = {g: i for i, g in enumerate(groups)}
        for code, e in evidences.items():
            gi = gindex[evidence_group[code]]
            if e.data_type == "B":
                names.append(code)
                fgroup.append(gi)
            elif e.numeric:
                numeric_features[code] = len(names)
                names.append(code)
                fgroup.append(gi)
            else:  # one-hot / multi-hot over the non-default values
                for val in sorted(e.values, key=_code_key):
                    if str(val) == str(e.default):
                        continue
                    names.append(f"{code}_@_{val}")
                    fgroup.append(gi)

        return cls(
            evidences=evidences,
            conditions=conditions,
            groups=groups,
            feature_names=names,
            feature_index={n: i for i, n in enumerate(names)},
            feature_group=np.asarray(fgroup, dtype=np.int32),
            numeric_features=numeric_features,
            children=children,
            detail_of=detail_of,
            evidence_group=evidence_group,
        )

    # ------------------------------------------------------------------ sizes
    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_inputs(self) -> int:
        return self.n_features + self.n_groups + len(DEMO_FEATURES)

    @property
    def n_classes(self) -> int:
        return len(self.conditions)

    @property
    def group_index(self) -> dict[str, int]:
        return {g: i for i, g in enumerate(self.groups)}

    def condition_index(self, name: str) -> int:
        for c in self.conditions:
            if c.name == name or c.name_fr == name:
                return c.index
        raise KeyError(name)

    # ------------------------------------------------------------------ tokens
    def parse_token(self, token: str) -> tuple[str, str | None]:
        """``'E_54_@_V_112'`` -> ``('E_54', 'V_112')``; ``'E_91'`` -> ``('E_91', None)``."""
        if "_@_" in token:
            code, val = token.split("_@_", 1)
            return code, val
        return token, None

    def is_default(self, code: str, value: str | None) -> bool:
        e = self.evidences[code]
        return value is not None and str(value) == str(e.default)

    def token_features(self, token: str) -> list[tuple[int, float]]:
        """Feature (index, value) pairs set by one observed token. Default values set nothing."""
        code, val = self.parse_token(token)
        if code not in self.evidences:
            raise KeyError(f"unknown evidence {code}")
        e = self.evidences[code]
        if val is None:
            return [(self.feature_index[code], 1.0)] if e.data_type == "B" else []
        if self.is_default(code, val):
            return []
        if e.numeric:
            return [(self.numeric_features[code], float(val) / 10.0)]
        name = f"{code}_@_{val}"
        if name not in self.feature_index:
            raise KeyError(f"unknown value {val} for {code}")
        return [(self.feature_index[name], 1.0)]

    def group_of(self, token: str) -> int:
        code, _ = self.parse_token(token)
        return self.group_index[self.evidence_group[code]]

    def group_name_of(self, token: str) -> str:
        return self.evidence_group[self.parse_token(token)[0]]

    @staticmethod
    def is_detail(group: str) -> bool:
        return group.endswith(DETAIL)

    @staticmethod
    def parent_of_detail(group: str) -> str:
        return group[: -len(DETAIL)]

    @property
    def parent_groups(self) -> list[str]:
        """Groups that are not detail cards, in order (chief complaints are stored as indices into this)."""
        return [g for g in self.groups if not self.is_detail(g)]

    @property
    def askable_mask(self) -> np.ndarray:
        """Groups the agent may choose by information gain (detail cards are asked automatically)."""
        return np.array([not self.is_detail(g) for g in self.groups])

    @property
    def detail_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """(parent group indices, detail group indices) for groups with follow-up cards."""
        gi = self.group_index
        parents = list(self.detail_of)
        return (np.array([gi[p] for p in parents], dtype=np.int64),
                np.array([gi[self.detail_of[p]] for p in parents], dtype=np.int64))

    # ------------------------------------------------------------------ encoding
    def effective_asked(self, tokens: list[str], asked_groups) -> set[str]:
        """Groups whose answer is known: explicitly asked, implied by a token, or the detail card
        of a parent answered "no" (no pain means no pain location)."""
        asked = set(asked_groups)
        positive = {self.group_name_of(t) for t in tokens}
        asked |= positive
        for parent, detail in self.detail_of.items():
            if parent in asked and parent not in positive:
                asked.add(detail)
        return asked

    def pending_detail(self, tokens: list[str], asked_groups) -> str | None:
        """A detail card that must be asked next (its parent was answered "yes")."""
        positive = {self.group_name_of(t) for t in tokens}
        asked = set(asked_groups) | positive
        for parent, detail in self.detail_of.items():
            if parent in positive and detail not in asked:
                return detail
        return None

    def encode(
        self,
        tokens: list[str],
        asked_groups: set[str] | list[str],
        age: float,
        sex: str,
    ) -> np.ndarray:
        """Encode one patient state as a float32 input vector.

        ``tokens`` are the positive answers; ``asked_groups`` are the question groups whose
        answer is known (a group that was asked and answered "no" is in ``asked_groups`` but
        contributes no tokens).
        """
        x = np.zeros(self.n_inputs, dtype=np.float32)
        gi = self.group_index
        asked = self.effective_asked(tokens, asked_groups)
        for t in tokens:
            for idx, val in self.token_features(t):
                x[idx] = max(x[idx], val)
        for g in asked:
            x[self.n_features + gi[g]] = 1.0
        x[self.n_features + self.n_groups :] = demographics(age, sex)
        return x


def demographics(age: float, sex: str) -> np.ndarray:
    age = float(max(0.0, min(age, 110.0)))
    return np.asarray(
        [age / 100.0, float(age < 5), float(age >= 65), float(str(sex).upper().startswith("M"))],
        dtype=np.float32,
    )


def _code_key(code: object) -> tuple:
    s = str(code)
    head, _, num = s.rpartition("_")
    return (head, int(num)) if num.isdigit() else (s, 0)


def load_default_kb(artifacts_dir: str | Path) -> KnowledgeBase:
    d = Path(artifacts_dir)
    return KnowledgeBase.from_files(d / "release_evidences.json", d / "release_conditions.json")
