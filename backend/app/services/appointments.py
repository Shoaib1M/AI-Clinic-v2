"""Appointment rules: booking with clash detection, the status machine, serialisation."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from bson import ObjectId
from pymongo import DESCENDING

from app.config import get_settings
from app.db import get_db, next_seq, utcnow
from app.errors import AppError, conflict, forbidden, not_found
from app.ml.triage import LEVEL_ORDER

ACTIVE = ("scheduled", "checked_in", "in_consultation")
TRANSITIONS: dict[str, dict[str, set[str]]] = {
    # from-status -> to-status -> roles allowed
    "scheduled": {"checked_in": {"frontdesk"}, "cancelled": {"frontdesk"}, "no_show": {"frontdesk"}},
    "checked_in": {"in_consultation": {"doctor"}, "cancelled": {"frontdesk"}, "scheduled": {"frontdesk"}},
    "in_consultation": {"completed": {"doctor"}, "checked_in": {"doctor"}},
    "cancelled": {"scheduled": {"frontdesk"}},
    "no_show": {"scheduled": {"frontdesk"}},
    "completed": {},
}
DAY_START, DAY_END = time(9, 0), time(17, 0)
SLOT_MINUTES = 15


def clinic_tz() -> ZoneInfo:
    return ZoneInfo(get_settings().clinic_tz)


def oid(value: str, what: str = "Record") -> ObjectId:
    try:
        return ObjectId(value)
    except Exception as exc:  # noqa: BLE001
        raise not_found(what) from exc


def get(appt_id: str) -> dict:
    appt = get_db().appointments.find_one({"_id": oid(appt_id, "Appointment")})
    if not appt:
        raise not_found("Appointment")
    return appt


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def find_clash(doctor_id: ObjectId, patient_id: ObjectId, starts: datetime, minutes: int,
               exclude: ObjectId | None = None) -> dict | None:
    """Any active appointment of the same doctor or patient overlapping [starts, starts+minutes)."""
    ends = starts + timedelta(minutes=minutes)
    q = {"status": {"$in": list(ACTIVE)}, "starts_at": {"$lt": ends, "$gte": starts - timedelta(hours=4)},
         "$or": [{"doctor_id": doctor_id}, {"patient_id": patient_id}]}
    if exclude:
        q["_id"] = {"$ne": exclude}
    for other in get_db().appointments.find(q):
        o_start = _aware(other["starts_at"])
        if o_start + timedelta(minutes=other.get("duration_min", SLOT_MINUTES)) > starts:
            return other
    return None


def validate_time(starts: datetime, minutes: int, allow_past: bool = False) -> datetime:
    starts = _aware(starts).astimezone(UTC).replace(second=0, microsecond=0)
    local = starts.astimezone(clinic_tz())
    if not allow_past and starts < utcnow() - timedelta(minutes=5):
        raise AppError(422, "VALIDATION_ERROR", "Appointments cannot be booked in the past",
                       {"starts_at": "in the past"})
    end_local = (local + timedelta(minutes=minutes)).time()
    if local.time() < DAY_START or end_local > DAY_END or local.weekday() == 6:
        raise AppError(422, "OUTSIDE_HOURS", "The clinic is open Monday to Saturday, 09:00 to 17:00",
                       {"starts_at": "outside clinic hours"})
    if local.minute % SLOT_MINUTES:
        raise AppError(422, "VALIDATION_ERROR", f"Times must be on a {SLOT_MINUTES}-minute boundary",
                       {"starts_at": "not on a slot boundary"})
    return starts


def create(data: dict, user: dict) -> dict:
    db = get_db()
    patient = db.patients.find_one({"_id": oid(data["patient_id"], "Patient")})
    if not patient:
        raise not_found("Patient")
    doctor = db.users.find_one({"_id": oid(data["doctor_id"], "Doctor"), "role": "doctor"})
    if not doctor:
        raise not_found("Doctor")
    starts = validate_time(data["starts_at"], data["duration_min"])
    clash = find_clash(doctor["_id"], patient["_id"], starts, data["duration_min"])
    if clash:
        who = "The doctor" if clash["doctor_id"] == doctor["_id"] else "The patient"
        raise conflict("SLOT_TAKEN", f"{who} already has an appointment at that time",
                       {"clash_code": clash["code"], "clash_starts_at": _aware(clash["starts_at"]).isoformat()})
    doc = {
        "code": f"APT-{next_seq(db, 'appointment'):06d}",
        "patient_id": patient["_id"], "doctor_id": doctor["_id"], "starts_at": starts,
        "duration_min": data["duration_min"], "visit_type": data["visit_type"], "reason": data.get("reason", ""),
        "status": "scheduled", "triage_level": None, "triage_rank": -1,
        "created_by": user["_id"], "created_at": utcnow(), "updated_at": utcnow(),
    }
    doc["_id"] = db.appointments.insert_one(doc).inserted_id
    return doc


def reschedule(appt: dict, starts: datetime, minutes: int | None) -> dict:
    if appt["status"] not in ("scheduled", "checked_in"):
        raise conflict("INVALID_STATE", "Only upcoming appointments can be rescheduled")
    minutes = minutes or appt["duration_min"]
    starts = validate_time(starts, minutes)
    clash = find_clash(appt["doctor_id"], appt["patient_id"], starts, minutes, exclude=appt["_id"])
    if clash:
        raise conflict("SLOT_TAKEN", "That time clashes with another appointment", {"clash_code": clash["code"]})
    get_db().appointments.update_one({"_id": appt["_id"]}, {"$set": {"starts_at": starts, "duration_min": minutes,
                                                                    "updated_at": utcnow()}})
    return get(str(appt["_id"]))


def change_status(appt: dict, to: str, user: dict, version: datetime | None = None) -> dict:
    frm = appt["status"]
    roles = TRANSITIONS.get(frm, {}).get(to)
    if roles is None:
        raise conflict("INVALID_TRANSITION", f"Cannot change an appointment from {frm} to {to}")
    if user["role"] not in roles:
        raise forbidden(f"Only {' or '.join(sorted(roles))} staff can mark an appointment {to}")
    if to == "completed" and not appt.get("final_diagnosis"):
        raise AppError(422, "DIAGNOSIS_REQUIRED", "Record the final diagnosis before completing the visit")
    # optimistic concurrency: only update if nobody changed the status meanwhile
    res = get_db().appointments.update_one(
        {"_id": appt["_id"], "status": frm},
        {"$set": {"status": to, "updated_at": utcnow(), f"status_times.{to}": utcnow()}})
    if res.modified_count == 0:
        raise conflict("CONCURRENT_UPDATE", "Someone else changed this appointment. Reload and try again.")
    return get(str(appt["_id"]))


def record_diagnosis(appt: dict, condition: str | None, other_text: str | None, user: dict) -> dict:
    from app.ml.runtime import get_runtime

    if appt["status"] not in ("in_consultation", "checked_in", "completed"):
        raise conflict("INVALID_STATE", "Start the consultation before recording a diagnosis")
    rt = get_runtime()
    names = {c.name for c in rt.kb.conditions}
    if condition and condition not in names:
        raise AppError(422, "VALIDATION_ERROR", "Unknown condition", {"condition": "not in the list"})
    if not condition and not (other_text or "").strip():
        raise AppError(422, "VALIDATION_ERROR", "Pick a condition or describe the diagnosis",
                       {"condition": "required"})
    diff = ((appt.get("intake") or {}).get("result") or {}).get("differential") or []
    ranked = [d["condition"] for d in diff]
    fd = {"condition": condition, "other_text": (other_text or "").strip()[:200] or None,
          "ai_rank": ranked.index(condition) + 1 if condition in ranked else None,
          "had_ai_result": bool(ranked), "recorded_by": user["_id"], "recorded_at": utcnow()}
    get_db().appointments.update_one({"_id": appt["_id"]}, {"$set": {"final_diagnosis": fd,
                                                                    "updated_at": utcnow()}})
    return get(str(appt["_id"]))


def list_query(params: dict, user: dict) -> tuple[list[dict], int]:
    q: dict = {}
    if params.get("status"):
        q["status"] = {"$in": params["status"].split(",")}
    if params.get("triage"):
        q["triage_level"] = params["triage"]
    if params.get("doctor_id"):
        q["doctor_id"] = oid(params["doctor_id"])
    elif params.get("mine") and user["role"] == "doctor":
        q["doctor_id"] = user["_id"]
    if params.get("patient_id"):
        q["patient_id"] = oid(params["patient_id"])
    if params.get("date_from") or params.get("date_to"):
        rng = {}
        tz = clinic_tz()
        if params.get("date_from"):
            rng["$gte"] = datetime.combine(params["date_from"], time.min, tz).astimezone(UTC)
        if params.get("date_to"):
            rng["$lt"] = datetime.combine(params["date_to"] + timedelta(days=1), time.min, tz).astimezone(UTC)
        q["starts_at"] = rng
    db = get_db()
    if params.get("q"):
        term = params["q"].strip()
        import re

        rx = {"$regex": re.escape(term), "$options": "i"}
        pids = [p["_id"] for p in db.patients.find({"$or": [{"full_name": rx}, {"phone": rx}, {"code": rx}]},
                                                   {"_id": 1}).limit(200)]
        q["$or"] = [{"patient_id": {"$in": pids}}, {"code": rx}]
    sort = params.get("sort", "time")
    order = {"time": [("starts_at", 1)], "-time": [("starts_at", -1)],
             "triage": [("triage_rank", DESCENDING), ("starts_at", 1)]}.get(sort, [("starts_at", 1)])
    total = db.appointments.count_documents(q)
    page, size = params.get("page", 1), params.get("page_size", 25)
    docs = list(db.appointments.find(q).sort(order).skip((page - 1) * size).limit(size))
    return docs, total


def slots(doctor_id: str, day: date) -> list[dict]:
    tz = clinic_tz()
    start = datetime.combine(day, DAY_START, tz)
    end = datetime.combine(day, DAY_END, tz)
    booked = list(get_db().appointments.find({"doctor_id": oid(doctor_id), "status": {"$in": list(ACTIVE)},
                                              "starts_at": {"$gte": start.astimezone(UTC),
                                                            "$lt": end.astimezone(UTC)}}))
    out, t = [], start
    now = utcnow()
    while t < end:
        tu = t.astimezone(UTC)
        busy = any(_aware(b["starts_at"]) <= tu < _aware(b["starts_at"]) + timedelta(minutes=b["duration_min"])
                   for b in booked)
        out.append({"starts_at": tu.isoformat(), "local": t.strftime("%H:%M"),
                    "available": not busy and tu > now and day.weekday() != 6})
        t += timedelta(minutes=SLOT_MINUTES)
    return out


# ------------------------------------------------------------------ serialisation
def serialize(appt: dict, patients: dict | None = None, doctors: dict | None = None, full: bool = False,
              role: str = "doctor") -> dict:
    db = get_db()
    patient = (patients or {}).get(appt["patient_id"]) or db.patients.find_one({"_id": appt["patient_id"]})
    doctor = (doctors or {}).get(appt["doctor_id"]) or db.users.find_one({"_id": appt["doctor_id"]})
    intake = appt.get("intake") or {}
    result = intake.get("result") or {}
    out = {
        "id": str(appt["_id"]), "code": appt["code"], "starts_at": _aware(appt["starts_at"]).isoformat(),
        "duration_min": appt["duration_min"], "visit_type": appt["visit_type"], "reason": appt.get("reason", ""),
        "status": appt["status"], "triage_level": appt.get("triage_level"),
        "patient": {"id": str(patient["_id"]), "code": patient["code"], "full_name": patient["full_name"],
                    "phone": patient["phone"], "sex": patient["sex"],
                    "age": utcnow().year - patient["birth_year"]} if patient else None,
        "doctor": {"id": str(doctor["_id"]), "full_name": doctor["full_name"]} if doctor else None,
        "intake_status": intake.get("status", "none"),
        "top_condition": (result.get("differential") or [{}])[0].get("condition") if role == "doctor" else None,
        "final_diagnosis": _fd(appt.get("final_diagnosis")),
        "prescription_id": str(appt["prescription_id"]) if appt.get("prescription_id") else None,
    }
    if full:
        out["intake"] = _intake_view(intake, role)
        out["intake_link"] = (f"{get_settings().public_app_url}/intake/{intake['token']}"
                              if intake.get("token") and intake.get("status") != "completed" else None)
        out["notes"] = appt.get("notes", "")
    return out


def _fd(fd: dict | None) -> dict | None:
    if not fd:
        return None
    return {"condition": fd.get("condition"), "other_text": fd.get("other_text"), "ai_rank": fd.get("ai_rank"),
            "recorded_at": _aware(fd["recorded_at"]).isoformat() if fd.get("recorded_at") else None}


def _intake_view(intake: dict, role: str) -> dict | None:
    if not intake:
        return None
    base = {"status": intake.get("status"), "started_at": _iso(intake.get("started_at")),
            "completed_at": _iso(intake.get("completed_at"))}
    if role != "doctor":  # front desk sees progress, not clinical content
        st = intake.get("state") or {}
        base["questions_answered"] = max(0, len(st.get("asked", [])) - int(st.get("prefilled", 1)))
        return base
    summary = intake.get("summary")
    base.update({
        "complaint_text": intake.get("complaint_text"), "complaint_source": intake.get("complaint_source"),
        "transcript": [{**{k: v for k, v in e.items() if k != "at"}, "at": _iso(e.get("at"))}
                       for e in intake.get("transcript", [])],
        "belief_trace": intake.get("belief_trace", []), "result": intake.get("result"),
        "next_separates": intake.get("next_separates"),
        "summary": {**summary, "generated_at": _iso(summary.get("generated_at"))} if summary else None,
    })
    return base


def _iso(v):
    return _aware(v).isoformat() if isinstance(v, datetime) else v


def triage_sort_key(appt: dict) -> tuple:
    return (-LEVEL_ORDER.get(appt.get("triage_level") or "routine", 0), appt["starts_at"])
