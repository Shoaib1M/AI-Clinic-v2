"""MongoDB access: client, collections, indexes and JSON-schema validators.

``MONGODB_URI=mongomock://`` gives an in-memory database (tests and offline demos).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument
from pymongo.database import Database
from pymongo.errors import CollectionInvalid, OperationFailure

from app.config import Settings

log = logging.getLogger(__name__)

_client: MongoClient | None = None
_db: Database | None = None


def utcnow() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def connect(settings: Settings) -> Database:
    global _client, _db
    if settings.mongodb_uri.startswith("mongomock"):
        import mongomock

        _client = mongomock.MongoClient(tz_aware=True)
    else:
        from pymongo.server_api import ServerApi

        _client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=settings.mongodb_timeout_ms,
                              server_api=ServerApi("1"), tz_aware=True, appname="ai-clinic-v2")
    _db = _client[settings.mongodb_db]
    return _db


def get_db() -> Database:
    if _db is None:
        raise RuntimeError("database not connected")
    return _db


def set_db(db: Database) -> None:  # tests
    global _db
    _db = db


def ping(db: Database) -> bool:
    try:
        db.client.admin.command("ping")
        return True
    except Exception:  # noqa: BLE001
        return False


def next_seq(db: Database, name: str) -> int:
    """Atomic, human-friendly counters (APT-000042, RX-000007)."""
    doc = db.counters.find_one_and_update({"_id": name}, {"$inc": {"seq": 1}}, upsert=True,
                                          return_document=ReturnDocument.AFTER)
    return int(doc["seq"])


# JSON-schema validators: the database rejects malformed documents even if a bug slips past
# the API layer. Only the fields every document must have are required.
VALIDATORS: dict[str, dict] = {
    "users": {"bsonType": "object", "required": ["username", "password_hash", "role", "full_name"],
              "properties": {"role": {"enum": ["doctor", "frontdesk"]}, "username": {"bsonType": "string"}}},
    "patients": {"bsonType": "object", "required": ["code", "full_name", "phone", "sex", "birth_year"],
                 "properties": {"sex": {"enum": ["M", "F"]}, "birth_year": {"bsonType": "int"}}},
    "appointments": {"bsonType": "object", "required": ["code", "patient_id", "starts_at", "status"],
                     "properties": {"status": {"enum": ["scheduled", "checked_in", "in_consultation",
                                                        "completed", "cancelled", "no_show"]}}},
    "prescriptions": {"bsonType": "object", "required": ["code", "appointment_id", "doctor_id", "diagnosis"]},
    "audit_log": {"bsonType": "object", "required": ["at", "action"]},
}


def init_db(db: Database) -> None:
    is_mock = type(db.client).__module__.startswith("mongomock")
    if not is_mock:
        existing = set(db.list_collection_names())
        for name, schema in VALIDATORS.items():
            try:
                if name not in existing:
                    db.create_collection(name, validator={"$jsonSchema": schema})
                else:
                    db.command("collMod", name, validator={"$jsonSchema": schema})
            except (CollectionInvalid, OperationFailure) as exc:  # e.g. limited Atlas user
                log.warning("could not apply validator to %s: %s", name, exc)
    db.users.create_index("username", unique=True)
    db.patients.create_index("code", unique=True)
    db.patients.create_index([("full_name", ASCENDING)])
    db.patients.create_index("phone")
    db.appointments.create_index("code", unique=True)
    db.appointments.create_index([("starts_at", ASCENDING)])
    db.appointments.create_index([("doctor_id", ASCENDING), ("starts_at", ASCENDING)])
    db.appointments.create_index("intake.token", unique=True, sparse=True)
    db.appointments.create_index([("status", ASCENDING), ("triage_rank", DESCENDING)])
    db.prescriptions.create_index("code", unique=True)
    db.prescriptions.create_index("appointment_id")
    db.audit_log.create_index([("at", DESCENDING)])
