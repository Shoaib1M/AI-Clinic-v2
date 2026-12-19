"""Turn question groups into UI 'question cards' and turn answers back into DDXPlus tokens."""

from __future__ import annotations

import re

from app.errors import AppError
from app.ml.kb import KnowledgeBase

# Patient-friendly wording for the detail cards and odd translations in the source data.
DETAIL_PROMPTS = {
    "E_53": "Tell us more about the pain",
    "E_129": "Tell us more about the skin problem",
    "E_151": "Tell us more about the swelling",
}
COMPLAINT_LABELS = {
    "E_53": "Pain", "E_66": "Shortness of breath", "E_201": "Cough", "E_181": "Blocked or runny nose",
    "E_91": "Fever", "E_129": "Skin rash or spots", "E_151": "Swelling", "E_45": "Coughing up blood",
    "E_50": "Heavy sweating", "E_77": "Coloured phlegm", "E_148": "Nausea or vomiting", "E_89": "Tiredness",
    "E_155": "Palpitations", "E_214": "Wheezing", "E_218": "Worse on exertion", "E_82": "Dizziness or fainting",
    "E_97": "Sore throat", "E_220": "Pain when breathing in", "E_144": "Muscle aches", "E_76": "Light-headed",
}
VALUE_FIXES = {"heartbreaking": "tearing", "haunting": "nagging", "tedious": "aching", "sensitive": "tender",
               "a knife stroke": "stabbing", "tugging": "pulling", "a pulse": "throbbing", "Y": "Yes", "N": "No"}


def _label(text: str) -> str:
    return VALUE_FIXES.get(text, text)


def _field(kb: KnowledgeBase, code: str) -> dict:
    e = kb.evidences[code]
    f = {"code": code, "question": e.question}
    if e.data_type == "B":
        f["kind"] = "yes_no"
    elif e.numeric:
        f["kind"] = "scale"
        f["min"], f["max"] = 0, 10
    else:
        f["kind"] = "multi" if e.data_type == "M" else "single"
        opts = [{"value": v, "label": _label(m)} for v, m in e.values.items() if str(v) != str(e.default)]
        if e.data_type == "M" and len(opts) > 30:
            f["searchable"] = True
        f["options"] = sorted(opts, key=lambda o: o["label"].lower()) if len(opts) > 12 else opts
        f["none_value"] = str(e.default)
    return f


def question_card(kb: KnowledgeBase, group: str) -> dict:
    if kb.is_detail(group):
        parent = kb.parent_of_detail(group)
        return {"group": group, "kind": "details", "prompt": DETAIL_PROMPTS.get(parent, "A few more details"),
                "is_history": False, "fields": [_field(kb, c) for c in kb.children[parent]]}
    e = kb.evidences[group]
    card = {"group": group, "prompt": e.question, "is_history": e.is_antecedent}
    if e.data_type == "B":
        card["kind"] = "yes_no"
    else:
        card["kind"] = "choice"
        card["fields"] = [_field(kb, group)]
    return card


def answer_tokens(kb: KnowledgeBase, group: str, answer: dict) -> list[str]:
    """Validate an answer for ``group`` and return the positive tokens it implies.

    yes/no card: {"present": true}
    details / choice card: {"values": {"E_56": 7, "E_55": ["V_29"], "E_54": ["V_161"]}}
    """
    if group not in kb.group_index:
        raise AppError(422, "UNKNOWN_QUESTION", f"Unknown question {group}")
    if not kb.is_detail(group) and kb.evidences[group].data_type == "B":
        return [group] if answer.get("present") else []

    codes = kb.children[kb.parent_of_detail(group)] if kb.is_detail(group) else [group]
    values = answer.get("values") or {}
    tokens: list[str] = []
    for code, raw in values.items():
        if code not in codes:
            raise AppError(422, "INVALID_ANSWER", f"{code} does not belong to this question")
        e = kb.evidences[code]
        if e.data_type == "B":
            if raw is True:
                tokens.append(code)
            continue
        if e.numeric:
            try:
                v = int(raw)
            except (TypeError, ValueError) as exc:
                raise AppError(422, "INVALID_ANSWER", f"{code} must be a number from 0 to 10") from exc
            if not 0 <= v <= 10:
                raise AppError(422, "INVALID_ANSWER", f"{code} must be between 0 and 10")
            if v != int(e.default):
                tokens.append(f"{code}_@_{v}")
            continue
        items = raw if isinstance(raw, list) else [raw]
        if e.data_type == "C" and len(items) > 1:
            raise AppError(422, "INVALID_ANSWER", f"{code} takes one value")
        for v in items:
            v = str(v)
            if v not in e.values:
                raise AppError(422, "INVALID_ANSWER", f"{v} is not an option for {code}")
            if v != str(e.default):
                tokens.append(f"{code}_@_{v}")
    return tokens


_LEADS = re.compile(
    r"^(are you experiencing|do you have|do you feel|have you (recently )?(had|been|noticed|felt)|did you|"
    r"are you|have you|is your|do your|does the pain|characterize your pain)\b\s*", re.I)


def short_fact(question: str) -> str:
    """'Do you have a fever (either felt or measured…)?' -> 'A fever (either felt or measured…)'."""
    q = question.strip().rstrip("?:").strip()
    q = _LEADS.sub("", q)
    q = re.sub(r"\s+in a significant way$", "", q)
    return q[:1].upper() + q[1:] if q else question


def describe_token(kb: KnowledgeBase, token: str) -> str:
    """Human-readable fact, e.g. 'Pain intensity: 7/10' or 'Pain location: lower chest'."""
    code, val = kb.parse_token(token)
    e = kb.evidences[code]
    if val is None:
        return short_fact(e.question)
    label = FIELD_LABELS.get(code) or short_fact(e.question)
    if e.numeric:
        return f"{label}: {val}/10"
    return f"{label}: {_label(e.values.get(val, val))}"


FIELD_LABELS = {
    "E_54": "Pain character", "E_55": "Pain location", "E_56": "Pain intensity", "E_57": "Pain radiates to",
    "E_58": "Pain localisation precision", "E_59": "Pain onset speed", "E_130": "Rash colour",
    "E_131": "Lesions peel off", "E_132": "Rash swelling", "E_133": "Rash location", "E_134": "Rash pain",
    "E_135": "Lesions larger than 1 cm", "E_136": "Itching severity", "E_152": "Swelling location",
    "E_204": "Recent travel",
}
