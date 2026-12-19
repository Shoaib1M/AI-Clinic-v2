from __future__ import annotations

import re

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field, field_validator

from app.db import get_db, next_seq, utcnow
from app.errors import conflict, not_found
from app.security import public_user, require_role
from app.services import audit
from app.services.appointments import oid, serialize

router = APIRouter(prefix="/api", tags=["patients"])
staff = require_role("doctor", "frontdesk")
PHONE = re.compile(r"^\+?[0-9][0-9 \-]{6,18}$")


class PatientIn(BaseModel):
    full_name: str = Field(min_length=2, max_length=80)
    phone: str
    sex: str = Field(pattern="^(M|F)$")
    birth_year: int = Field(ge=1900, le=2100)
    email: str | None = Field(default=None, max_length=120)
    allergies: str | None = Field(default=None, max_length=300)

    @field_validator("full_name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = " ".join(v.split())
        if not re.fullmatch(r"[A-Za-z][A-Za-z .'\-]+", v):
            raise ValueError("use letters, spaces, apostrophes or hyphens")
        return v

    @field_validator("phone")
    @classmethod
    def _phone(cls, v: str) -> str:
        v = v.strip()
        if not PHONE.match(v):
            raise ValueError("enter a valid phone number")
        return v

    @field_validator("birth_year")
    @classmethod
    def _year(cls, v: int) -> int:
        if v > utcnow().year:
            raise ValueError("birth year is in the future")
        return v


def patient_out(p: dict) -> dict:
    return {"id": str(p["_id"]), "code": p["code"], "full_name": p["full_name"], "phone": p["phone"],
            "sex": p["sex"], "birth_year": p["birth_year"], "age": utcnow().year - p["birth_year"],
            "email": p.get("email"), "allergies": p.get("allergies")}


@router.get("/patients")
def search(q: str = Query("", max_length=60), limit: int = Query(8, ge=1, le=50), user=Depends(staff)):
    db = get_db()
    query = {}
    if q.strip():
        rx = {"$regex": re.escape(q.strip()), "$options": "i"}
        query = {"$or": [{"full_name": rx}, {"phone": rx}, {"code": rx}]}
    return {"data": [patient_out(p) for p in db.patients.find(query).sort("full_name", 1).limit(limit)]}


@router.post("/patients", status_code=201)
def create(body: PatientIn, user=Depends(staff)):
    db = get_db()
    dup = db.patients.find_one({"full_name": {"$regex": f"^{re.escape(body.full_name)}$", "$options": "i"},
                                "phone": body.phone})
    if dup:
        raise conflict("PATIENT_EXISTS", "A patient with this name and phone already exists",
                       {"patient_id": str(dup["_id"])})
    doc = {**body.model_dump(), "code": f"PAT-{next_seq(db, 'patient'):06d}", "created_at": utcnow(),
           "created_by": user["_id"]}
    doc["_id"] = db.patients.insert_one(doc).inserted_id
    audit.record("patient.created", user, "patient", str(doc["_id"]))
    return {"data": patient_out(doc)}


@router.get("/patients/{patient_id}")
def detail(patient_id: str, user=Depends(staff)):
    db = get_db()
    p = db.patients.find_one({"_id": oid(patient_id, "Patient")})
    if not p:
        raise not_found("Patient")
    visits = db.appointments.find({"patient_id": p["_id"]}).sort("starts_at", -1).limit(50)
    return {"data": {**patient_out(p), "visits": [serialize(a, role=user["role"]) for a in visits]}}


@router.get("/users/doctors")
def doctors(user=Depends(staff)):
    return {"data": [public_user(u) for u in get_db().users.find({"role": "doctor", "active": {"$ne": False}})
                     .sort("full_name", 1)]}
