from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.db import get_db, next_seq, utcnow
from app.errors import AppError, conflict, not_found
from app.security import require_role
from app.services import appointments as svc
from app.services import audit, drugs, pdf

router = APIRouter(prefix="/api", tags=["prescriptions"])
staff = require_role("doctor", "frontdesk")
doctor_only = require_role("doctor")


class Medication(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    dose: str = Field(default="", max_length=60)
    frequency: str = Field(default="", max_length=60)
    duration: str = Field(default="", max_length=60)
    notes: str = Field(default="", max_length=200)


class PrescriptionIn(BaseModel):
    appointment_id: str
    diagnosis: str = Field(min_length=2, max_length=200)
    medications: list[Medication] = Field(default_factory=list, max_length=15)
    advice: str = Field(default="", max_length=1500)
    follow_up_days: int | None = Field(default=None, ge=1, le=365)


def rx_out(rx: dict) -> dict:
    return {"id": str(rx["_id"]), "code": rx["code"], "appointment_id": str(rx["appointment_id"]),
            "diagnosis": rx["diagnosis"], "medications": rx["medications"], "advice": rx.get("advice", ""),
            "follow_up_days": rx.get("follow_up_days"), "created_at": rx["created_at"].isoformat(),
            "doctor_id": str(rx["doctor_id"])}


@router.post("/prescriptions", status_code=201)
def create(body: PrescriptionIn, user=Depends(doctor_only)):
    db = get_db()
    appt = svc.get(body.appointment_id)
    if appt["status"] not in ("in_consultation", "completed"):
        raise conflict("INVALID_STATE", "Start the consultation before writing a prescription")
    if appt.get("prescription_id"):
        raise conflict("PRESCRIPTION_EXISTS", "This visit already has a prescription",
                       {"prescription_id": str(appt["prescription_id"])})
    doc = {"code": f"RX-{next_seq(db, 'prescription'):06d}", "appointment_id": appt["_id"],
           "patient_id": appt["patient_id"], "doctor_id": user["_id"], "diagnosis": body.diagnosis.strip(),
           "medications": [m.model_dump() for m in body.medications], "advice": body.advice.strip(),
           "follow_up_days": body.follow_up_days, "created_at": utcnow()}
    doc["_id"] = db.prescriptions.insert_one(doc).inserted_id
    res = db.appointments.update_one({"_id": appt["_id"], "prescription_id": {"$exists": False}},
                                     {"$set": {"prescription_id": doc["_id"], "updated_at": utcnow()}})
    if res.modified_count == 0:  # lost a race with another submit
        db.prescriptions.delete_one({"_id": doc["_id"]})
        raise conflict("PRESCRIPTION_EXISTS", "This visit already has a prescription")
    audit.record("prescription.created", user, "prescription", str(doc["_id"]),
                 medications=len(doc["medications"]))
    return {"data": rx_out(doc)}


def _get(rx_id: str) -> dict:
    rx = get_db().prescriptions.find_one({"_id": svc.oid(rx_id, "Prescription")})
    if not rx:
        raise not_found("Prescription")
    return rx


@router.get("/prescriptions/{rx_id}")
def read(rx_id: str, user=Depends(staff)):
    return {"data": rx_out(_get(rx_id))}


@router.get("/prescriptions/{rx_id}/pdf")
def download(rx_id: str, user=Depends(staff)):
    db = get_db()
    rx = _get(rx_id)
    appt = db.appointments.find_one({"_id": rx["appointment_id"]})
    patient = db.patients.find_one({"_id": rx["patient_id"]})
    doctor = db.users.find_one({"_id": rx["doctor_id"]})
    local = rx["created_at"].astimezone(svc.clinic_tz())
    data = pdf.render({**rx, "patient_age": utcnow().year - patient["birth_year"],
                       "created_local": local.strftime("%d %b %Y, %H:%M")}, patient, doctor, appt)
    audit.record("prescription.downloaded", user, "prescription", rx_id)
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{rx["code"]}.pdf"'})


@router.get("/drugs/search")
def drug_search(q: str = Query(..., min_length=2, max_length=60), user=Depends(doctor_only)):
    return {"data": drugs.search(q)}


@router.get("/drugs/label")
def drug_label(name: str = Query(..., min_length=2, max_length=120), appointment_id: str | None = None,
               user=Depends(doctor_only)):
    allergies = None
    if appointment_id:
        appt = svc.get(appointment_id)
        p = get_db().patients.find_one({"_id": appt["patient_id"]})
        allergies = (p or {}).get("allergies")
    if len(name.strip()) < 2:
        raise AppError(422, "VALIDATION_ERROR", "Name too short")
    return {"data": drugs.label(name, allergies)}
