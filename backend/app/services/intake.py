"""Patient intake sessions: chief complaint -> adaptive questions -> result + doctor note.

The session lives inside its appointment document (``appointment.intake``). Patients reach it
through an unguessable token link (no account needed). Patients never see conditions,
probabilities or urgency: only questions and a thank-you screen.
"""

from __future__ import annotations

import logging
import secrets
import threading
from datetime import timedelta

from bson import ObjectId

from app.db import get_db, utcnow
from app.errors import AppError, conflict, not_found
from app.llm import complaint as complaint_llm
from app.llm import summary as summary_llm
from app.llm.gemini import get_llm
from app.ml.agent import IntakeState, Turn
from app.ml.questions import COMPLAINT_LABELS, answer_tokens, describe_token, question_card, short_fact
from app.ml.runtime import Runtime, get_runtime
from app.ml.triage import LEVEL_ORDER
from app.services import audit

log = logging.getLogger(__name__)
TOKEN_TTL = timedelta(hours=72)


# ------------------------------------------------------------------ helpers
def patient_age(patient: dict) -> int:
    return max(0, utcnow().year - int(patient["birth_year"]))


def _state(appt: dict, patient: dict) -> IntakeState:
    st = appt["intake"].get("state") or {}
    return IntakeState(float(patient_age(patient)), patient["sex"], list(st.get("tokens", [])),
                       list(st.get("asked", [])), int(st.get("prefilled", 1)))


def _top(rt: Runtime, probs, k: int = 5) -> list[dict]:
    order = probs.argsort()[::-1][:k]
    return [{"condition": rt.kb.conditions[i].name, "icd10": rt.kb.conditions[i].icd10,
             "severity": rt.kb.conditions[i].severity, "probability": round(float(probs[i]), 4)} for i in order]


def _load_by_token(token: str) -> tuple[dict, dict]:
    db = get_db()
    appt = db.appointments.find_one({"intake.token": token})
    if not appt:
        raise not_found("Intake link")
    if appt["status"] in ("cancelled", "no_show"):
        raise AppError(410, "INTAKE_CLOSED", "This appointment was cancelled")
    exp = appt["intake"].get("expires_at")
    if exp and exp < utcnow() and appt["intake"]["status"] != "completed":
        raise AppError(410, "INTAKE_EXPIRED", "This link has expired. Please ask the front desk for a new one")
    patient = db.patients.find_one({"_id": appt["patient_id"]})
    return appt, patient


def ensure_token(appt: dict) -> str:
    """Create (or reuse) the intake link token for an appointment."""
    intake = appt.get("intake") or {}
    if intake.get("token") and intake.get("status") != "completed":
        get_db().appointments.update_one({"_id": appt["_id"]}, {"$set": {"intake.expires_at": utcnow() + TOKEN_TTL}})
        return intake["token"]
    token = secrets.token_urlsafe(18)
    get_db().appointments.update_one({"_id": appt["_id"]}, {"$set": {"intake": {
        "token": token, "status": "pending", "created_at": utcnow(), "expires_at": utcnow() + TOKEN_TTL,
        "state": {"tokens": [], "asked": []}, "transcript": [], "belief_trace": []}}})
    return token


# ------------------------------------------------------------------ public (patient) API
def public_view(token: str) -> dict:
    appt, patient = _load_by_token(token)
    rt = get_runtime()
    intake = appt["intake"]
    st = intake.get("state") or {}
    view = {"status": intake["status"], "first_name": patient["full_name"].split()[0],
            "starts_at": appt["starts_at"],
            "questions_answered": max(0, len(st.get("asked", [])) - int(st.get("prefilled", 1))),
            "max_questions": rt.agent.config.max_questions}
    if intake["status"] == "pending":
        view["complaints"] = [{"group": c["group"], "label": COMPLAINT_LABELS[c["group"]]}
                              for c in rt.complaints if c["group"] in COMPLAINT_LABELS][:16]
    elif intake["status"] == "in_progress" and intake.get("next_group"):
        view["question"] = question_card(rt.kb, intake["next_group"])
        view["can_undo"] = len(intake["transcript"]) > 1
    return view


def start(token: str, text: str | None, picked: str | None) -> dict:
    appt, patient = _load_by_token(token)
    rt = get_runtime()
    if appt["intake"]["status"] != "pending":
        raise conflict("INTAKE_STARTED", "This intake has already been started")
    allowed = {c["group"] for c in rt.complaints}
    if picked:
        if picked not in allowed:
            raise AppError(422, "INVALID_COMPLAINT", "Unknown complaint")
        parsed = complaint_llm.ParsedComplaint(picked, [], [], "picked")
    elif text and text.strip():
        parsed = complaint_llm.parse(rt.kb, get_llm(), text, allowed)
    else:
        raise AppError(422, "VALIDATION_ERROR", "Describe your main symptom or pick one", {"text": "required"})
    if not parsed.chief:
        raise AppError(422, "COMPLAINT_NOT_UNDERSTOOD",
                       "We could not match that to a symptom. Please pick the closest one from the list.")

    asked = list(dict.fromkeys([parsed.chief, *parsed.positives, *parsed.negatives]))
    st = IntakeState(float(patient_age(patient)), patient["sex"], [parsed.chief, *parsed.positives], asked,
                     prefilled=len(asked))
    entry = {"kind": "complaint", "text": (text or "").strip()[:600], "source": parsed.source,
             "chief_text": rt.kb.evidences[parsed.chief].question,
             "chief": parsed.chief, "positives": parsed.positives, "negatives": parsed.negatives, "at": utcnow()}
    get_db().appointments.update_one({"_id": appt["_id"]}, {"$set": {
        "intake.status": "in_progress", "intake.started_at": utcnow(), "intake.complaint_text": entry["text"],
        "intake.complaint_source": parsed.source, "intake.transcript": [entry]}})
    audit.record("intake.started", None, "appointment", str(appt["_id"]), source=parsed.source)
    return _advance(appt["_id"], st)


def answer(token: str, group: str, payload: dict) -> dict:
    appt, patient = _load_by_token(token)
    rt = get_runtime()
    intake = appt["intake"]
    if intake["status"] != "in_progress":
        raise conflict("INTAKE_NOT_ACTIVE", "This intake is not waiting for an answer")
    if group != intake.get("next_group"):  # answers must match the question that was asked
        raise conflict("STALE_QUESTION", "This question is no longer current. Please reload.")
    st = _state(appt, patient)
    tokens = answer_tokens(rt.kb, group, payload)
    st.asked.append(group)
    st.tokens.extend(tokens)
    card = question_card(rt.kb, group)
    entry = {"kind": "answer", "group": group, "prompt": card["prompt"], "tokens": tokens,
             "answer_text": ", ".join(describe_token(rt.kb, t) for t in tokens) if tokens else "No",
             "eig": intake.get("next_gain"), "at": utcnow()}
    get_db().appointments.update_one({"_id": appt["_id"]}, {"$push": {"intake.transcript": entry}})
    return _advance(appt["_id"], st)


def undo(token: str) -> dict:
    appt, patient = _load_by_token(token)
    intake = appt["intake"]
    if intake["status"] != "in_progress" or len(intake["transcript"]) < 2:
        raise conflict("NOTHING_TO_UNDO", "There is no answer to undo")
    transcript = intake["transcript"][:-1]
    last = intake["transcript"][-1]
    st = _state(appt, patient)
    st.asked.remove(last["group"])
    for t in last["tokens"]:
        st.tokens.remove(t)
    get_db().appointments.update_one({"_id": appt["_id"]}, {"$set": {"intake.transcript": transcript},
                                                            "$pop": {"intake.belief_trace": 1}})
    return _advance(appt["_id"], st, record_trace=False)


def _advance(appt_id: ObjectId, st: IntakeState, record_trace: bool = True) -> dict:
    rt = get_runtime()
    turn: Turn = rt.agent.step(st)
    db = get_db()
    upd = {"intake.state": {"tokens": st.tokens, "asked": st.asked, "prefilled": st.prefilled},
           "intake.updated_at": utcnow()}
    push = {}
    if record_trace:
        push["intake.belief_trace"] = {"step": st.questions_asked, "entropy": round(turn.entropy, 4),
                                       "top": _top(rt, turn.probs, 5), "triage": turn.triage.level}
    if turn.done:
        upd.update(_finalize(rt, st, turn))
    else:
        upd["intake.next_group"] = turn.next_group
        upd["intake.next_gain"] = round(turn.ranking[0][1], 4) if turn.ranking else None
        upd["intake.next_separates"] = rt.agent.separation(turn.next_group, turn.probs) \
            if not rt.kb.is_detail(turn.next_group) else []
    update = {"$set": upd}
    if push:
        update["$push"] = push
    db.appointments.update_one({"_id": appt_id}, update)
    appt = db.appointments.find_one({"_id": appt_id})
    if turn.done:
        audit.record("intake.completed", None, "appointment", str(appt_id), reason=turn.reason,
                     questions=st.questions_asked, triage=turn.triage.level)
        _summary_async(appt)
    return public_view(appt["intake"]["token"])


def _finalize(rt: Runtime, st: IntakeState, turn: Turn) -> dict:
    top = _top(rt, turn.probs, 5)
    refer = top[0]["probability"] < rt.agent.config.refer_below
    result = {
        "differential": top, "triage": turn.triage.to_dict(), "stop_reason": turn.reason,
        "questions": st.questions_asked, "entropy": round(turn.entropy, 4), "refer": refer,
        "model": rt.meta.get("run"), "temperature": rt.meta.get("temperature"),
    }
    return {"intake.status": "completed", "intake.completed_at": utcnow(), "intake.next_group": None,
            "intake.result": result, "triage_level": turn.triage.level,
            "triage_rank": LEVEL_ORDER[turn.triage.level]}


# ------------------------------------------------------------------ doctor-facing helpers
def build_case(appt: dict, patient: dict) -> dict:
    """Structured, id-tagged facts for the LLM (summary and copilot)."""
    rt = get_runtime()
    intake = appt["intake"]
    st = _state(appt, patient)
    facts, negatives = [], []
    for t in st.tokens:
        facts.append({"id": f"F{len(facts) + 1}", "text": describe_token(rt.kb, t), "token": t,
                      "feature": t if t in rt.kb.feature_index else None})
    positive_groups = {rt.kb.group_name_of(t) for t in st.tokens}
    for g in st.asked:
        if g not in positive_groups and not rt.kb.is_detail(g):
            negatives.append({"id": f"N{len(negatives) + 1}", "text": short_fact(rt.kb.evidences[g].question),
                              "group": g})
    result = intake.get("result") or {}
    differential = result.get("differential") or _top(rt, rt.agent.posterior(st), 5)
    knowledge, k = {}, 0
    for d in differential[:4]:
        items = []
        for a in rt.associations.get(d["condition"], [])[:5]:
            k += 1
            items.append({"id": f"K{k}", "text": a["text"], "feature": a["feature"]})
        knowledge[d["condition"]] = items
    chief = next((e for e in intake.get("transcript", []) if e.get("kind") == "complaint"), {})
    return {"age": patient_age(patient), "sex": patient["sex"], "complaint_text": intake.get("complaint_text"),
            "chief_text": rt.kb.evidences[chief["chief"]].question if chief.get("chief") else "",
            "facts": facts, "negatives": negatives, "differential": differential[:4],
            "triage": result.get("triage") or {"level": "routine", "reason": "intake not finished"},
            "knowledge": knowledge}


def _summary_async(appt: dict) -> None:
    """Write the doctor's note without making the patient wait for the LLM."""
    from app.config import get_settings

    def run():
        try:
            generate_summary(appt)
        except Exception:  # noqa: BLE001 - optional; the intake result is already saved
            log.exception("summary generation failed")

    if get_settings().app_env == "testing":
        run()
    else:
        threading.Thread(target=run, name="summary", daemon=True).start()


def generate_summary(appt: dict) -> dict:
    patient = get_db().patients.find_one({"_id": appt["patient_id"]})
    case = build_case(appt, patient)
    note, source = summary_llm.write_summary(get_llm(), case)
    doc = {"note": note, "source": source, "generated_at": utcnow(),
           "facts": case["facts"], "negatives": case["negatives"], "knowledge": case["knowledge"]}
    get_db().appointments.update_one({"_id": appt["_id"]}, {"$set": {"intake.summary": doc}})
    return doc
