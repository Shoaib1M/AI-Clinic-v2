from __future__ import annotations

from datetime import UTC, date, datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from app.db import get_db, utcnow
from app.errors import AppError, forbidden
from app.llm import copilot
from app.llm.gemini import LLMUnavailable, get_llm
from app.ml.runtime import get_runtime
from app.security import require_role
from app.services import appointments as svc
from app.services import audit, intake

router = APIRouter(prefix="/api/appointments", tags=["appointments"])
staff = require_role("doctor", "frontdesk")
doctor_only = require_role("doctor")
frontdesk_only = require_role("frontdesk")


class AppointmentIn(BaseModel):
    patient_id: str
    doctor_id: str
    starts_at: datetime
    duration_min: int = Field(default=15, ge=15, le=60, multiple_of=15)
    visit_type: str = Field(default="consultation", pattern="^(consultation|follow_up|urgent)$")
    reason: str = Field(default="", max_length=200)


class PatchIn(BaseModel):
    status: str | None = Field(default=None, pattern="^(scheduled|checked_in|in_consultation|completed|"
                                                     "cancelled|no_show)$")
    starts_at: datetime | None = None
    duration_min: int | None = Field(default=None, ge=15, le=60, multiple_of=15)
    notes: str | None = Field(default=None, max_length=2000)


class DiagnosisIn(BaseModel):
    condition: str | None = Field(default=None, max_length=120)
    other_text: str | None = Field(default=None, max_length=200)


class ChatIn(BaseModel):
    messages: list[dict] = Field(min_length=1, max_length=20)


def _maps(docs: list[dict]) -> tuple[dict, dict]:
    db = get_db()
    pids = list({d["patient_id"] for d in docs})
    dids = list({d["doctor_id"] for d in docs})
    return ({p["_id"]: p for p in db.patients.find({"_id": {"$in": pids}})},
            {u["_id"]: u for u in db.users.find({"_id": {"$in": dids}})})


@router.get("")
def list_appointments(
    status: str | None = None, triage: str | None = None, doctor_id: str | None = None,
    patient_id: str | None = None, mine: bool = False, q: str | None = Query(None, max_length=60),
    date_from: date | None = None, date_to: date | None = None,
    sort: str = Query("time", pattern="^(time|-time|triage)$"),
    page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=200), user=Depends(staff),
):
    params = {k: v for k, v in locals().items() if k != "user"}
    docs, total = svc.list_query(params, user)
    pm, dm = _maps(docs)
    return {"data": [svc.serialize(d, pm, dm, role=user["role"]) for d in docs],
            "meta": {"total": total, "page": page, "page_size": page_size}}


@router.post("", status_code=201)
def create(body: AppointmentIn, user=Depends(frontdesk_only)):
    appt = svc.create(body.model_dump(), user)
    token = intake.ensure_token(appt)
    audit.record("appointment.created", user, "appointment", str(appt["_id"]))
    out = svc.serialize(svc.get(str(appt["_id"])), full=True, role=user["role"])
    out["intake_token"] = token
    return {"data": out}


@router.get("/slots")
def slots(doctor_id: str, day: date, user=Depends(staff)):
    return {"data": svc.slots(doctor_id, day)}


@router.get("/stats")
def stats(user=Depends(staff)):
    db = get_db()
    tz = svc.clinic_tz()
    today = datetime.now(tz).date()
    from datetime import time, timedelta

    start = datetime.combine(today, time.min, tz).astimezone(UTC)
    end = start + timedelta(days=1)
    today_q = {"starts_at": {"$gte": start, "$lt": end}}
    if user["role"] == "doctor":
        today_q["doctor_id"] = user["_id"]
    by_status = {s: 0 for s in svc.TRANSITIONS}
    for a in db.appointments.find(today_q, {"status": 1}):
        by_status[a["status"]] += 1
    waiting = list(db.appointments.find({**today_q, "status": {"$in": ["checked_in", "scheduled"]},
                                         "intake.status": "completed"}, {"triage_level": 1}))
    return {"data": {
        "today_total": sum(by_status.values()), "by_status": by_status,
        "waiting_emergency": sum(1 for a in waiting if a.get("triage_level") == "emergency"),
        "waiting_urgent": sum(1 for a in waiting if a.get("triage_level") == "urgent"),
        "intake_completed_today": db.appointments.count_documents({**today_q, "intake.status": "completed"}),
    }}


@router.get("/{appt_id}")
def detail(appt_id: str, user=Depends(staff)):
    appt = svc.get(appt_id)
    out = svc.serialize(appt, full=True, role=user["role"])
    if user["role"] == "doctor":
        db = get_db()
        prev = db.appointments.find({"patient_id": appt["patient_id"], "_id": {"$ne": appt["_id"]}}) \
            .sort("starts_at", -1).limit(10)
        out["history"] = [svc.serialize(a, role="doctor") for a in prev]
    return {"data": out}


@router.patch("/{appt_id}")
def patch(appt_id: str, body: PatchIn, user=Depends(staff)):
    appt = svc.get(appt_id)
    if body.starts_at or body.duration_min:
        if user["role"] != "frontdesk":
            raise forbidden("Only the front desk can reschedule")
        appt = svc.reschedule(appt, body.starts_at or appt["starts_at"], body.duration_min)
        audit.record("appointment.rescheduled", user, "appointment", appt_id)
    if body.notes is not None:
        if user["role"] != "doctor":
            raise forbidden("Only doctors can edit clinical notes")
        get_db().appointments.update_one({"_id": appt["_id"]}, {"$set": {"notes": body.notes,
                                                                        "updated_at": utcnow()}})
    if body.status and body.status != appt["status"]:
        appt = svc.change_status(appt, body.status, user)
        audit.record(f"appointment.{body.status}", user, "appointment", appt_id)
    return {"data": svc.serialize(svc.get(appt_id), full=True, role=user["role"])}


@router.post("/{appt_id}/intake-link")
def intake_link(appt_id: str, user=Depends(staff)):
    appt = svc.get(appt_id)
    if appt["status"] in ("completed", "cancelled", "no_show"):
        raise AppError(409, "INVALID_STATE", "This appointment is closed")
    token = intake.ensure_token(appt)
    audit.record("intake.link_issued", user, "appointment", appt_id)
    from app.config import get_settings

    return {"data": {"token": token, "url": f"{get_settings().public_app_url}/intake/{token}"}}


@router.post("/{appt_id}/diagnosis")
def diagnosis(appt_id: str, body: DiagnosisIn, user=Depends(doctor_only)):
    appt = svc.record_diagnosis(svc.get(appt_id), body.condition, body.other_text, user)
    audit.record("appointment.diagnosis_recorded", user, "appointment", appt_id,
                 ai_rank=appt["final_diagnosis"].get("ai_rank"))
    return {"data": svc.serialize(appt, full=True, role="doctor")}


@router.post("/{appt_id}/summary")
def regenerate_summary(appt_id: str, user=Depends(doctor_only)):
    appt = svc.get(appt_id)
    if (appt.get("intake") or {}).get("status") != "completed":
        raise AppError(409, "INTAKE_INCOMPLETE", "The intake is not finished yet")
    intake.generate_summary(appt)
    audit.record("intake.summary_regenerated", user, "appointment", appt_id)
    return {"data": svc.serialize(svc.get(appt_id), full=True, role="doctor")["intake"]["summary"]}


@router.post("/{appt_id}/copilot")
def copilot_chat(appt_id: str, body: ChatIn, user=Depends(doctor_only)):
    appt = svc.get(appt_id)
    if not (appt.get("intake") or {}).get("state", {}).get("asked"):
        raise AppError(409, "INTAKE_INCOMPLETE", "The copilot needs a started intake")
    db = get_db()
    patient = db.patients.find_one({"_id": appt["patient_id"]})
    rt = get_runtime()
    case = intake.build_case(appt, patient)
    history = [{"date": svc._aware(a["starts_at"]).date().isoformat(),
                "doctor_diagnosis": (a.get("final_diagnosis") or {}).get("condition")
                or (a.get("final_diagnosis") or {}).get("other_text"),
                "ai_top": ((a.get("intake") or {}).get("result") or {}).get("differential", [{}])[0].get("condition")}
               for a in db.appointments.find({"patient_id": appt["patient_id"], "_id": {"$ne": appt["_id"]},
                                              "status": "completed"}).sort("starts_at", -1).limit(10)]
    tools = copilot.CopilotTools(rt, case, intake._state(appt, patient), history)
    msgs = [{"role": m.get("role", "user"), "text": str(m.get("text", ""))[:2000]} for m in body.messages]
    try:
        res = copilot.run(get_llm(), tools, msgs)
    except LLMUnavailable as exc:
        raise AppError(503, "LLM_UNAVAILABLE", str(exc)) from exc
    audit.record("copilot.query", user, "appointment", appt_id, tools=[t["tool"] for t in res.trace],
                 latency_ms=res.latency_ms)
    return {"data": {"text": res.text, "trace": res.trace, "model": res.model, "latency_ms": res.latency_ms,
                     "tokens": res.tokens}}
