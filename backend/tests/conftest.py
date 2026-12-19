from __future__ import annotations

import json
import os
from datetime import datetime, time, timedelta

import mongomock
import pytest

os.environ["APP_ENV"] = "testing"
os.environ["MONGODB_URI"] = "mongomock://"
os.environ["GEMINI_API_KEY"] = ""
os.environ["JWT_SECRET"] = "test-secret-" + "x" * 40
os.environ["DEMO_DOCTOR_PASSWORD"] = "doctor-pass-1"
os.environ["DEMO_FRONTDESK_PASSWORD"] = "desk-pass-1"

from fastapi.testclient import TestClient  # noqa: E402

from app import db as database  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.llm.gemini import set_llm  # noqa: E402
from app.ml.runtime import get_runtime  # noqa: E402
from app.security import hash_password  # noqa: E402
from tests.fakes import FakeLLM  # noqa: E402

get_settings.cache_clear()


@pytest.fixture(scope="session")
def rt():
    return get_runtime()


@pytest.fixture(scope="session")
def kb(rt):
    return rt.kb


@pytest.fixture(scope="session")
def demo_cases():
    return json.loads((get_settings().artifacts_dir / "demo_cases.json").read_text(encoding="utf-8"))


@pytest.fixture()
def db():
    d = mongomock.MongoClient(tz_aware=True)["test_" + os.urandom(4).hex()]
    database.set_db(d)
    database.init_db(d)
    yield d


@pytest.fixture()
def llm():
    fake = FakeLLM()
    set_llm(fake)
    yield fake
    set_llm(None)


_HASHES: dict[str, str] = {}


def _hash(pw: str) -> str:  # bcrypt is slow on purpose; hash each test password once
    if pw not in _HASHES:
        _HASHES[pw] = hash_password(pw)
    return _HASHES[pw]


@pytest.fixture()
def users(db):
    out = {}
    for username, role, name in (("doc", "doctor", "Dr. Test"), ("doc2", "doctor", "Dr. Second"),
                                 ("desk", "frontdesk", "Desk User")):
        doc = {"username": username, "role": role, "full_name": name, "password_hash": _hash("password-123"),
               "active": True}
        doc["_id"] = db.users.insert_one(doc).inserted_id
        out[username] = doc
    return out


@pytest.fixture()
def app(db, llm):
    from app.main import create_app

    return create_app(get_settings(), connect_db=False)


@pytest.fixture()
def client(app):
    return TestClient(app)


def login(client: TestClient, username: str, password: str = "password-123") -> TestClient:
    r = client.post("/api/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    client.headers["X-CSRF-Token"] = r.json()["data"]["csrf_token"]
    return client


@pytest.fixture()
def desk(app, users):
    return login(TestClient(app), "desk")


@pytest.fixture()
def doctor(app, users):
    return login(TestClient(app), "doc")


@pytest.fixture()
def patient(desk):
    r = desk.post("/api/patients", json={"full_name": "Test Patient", "phone": "+91 98765 43210", "sex": "F",
                                         "birth_year": 1990, "allergies": "Penicillin"})
    assert r.status_code == 201, r.text
    return r.json()["data"]


def next_slot(days: int = 1, hour: int = 10, minute: int = 0) -> str:
    """An ISO time inside clinic hours on the next working day."""
    from app.services.appointments import clinic_tz

    tz = clinic_tz()
    d = datetime.now(tz).date() + timedelta(days=days)
    while d.weekday() == 6:
        d += timedelta(days=1)
    return datetime.combine(d, time(hour, minute), tz).isoformat()


@pytest.fixture()
def appointment(desk, patient, users):
    r = desk.post("/api/appointments", json={"patient_id": patient["id"], "doctor_id": str(users["doc"]["_id"]),
                                             "starts_at": next_slot(), "duration_min": 15})
    assert r.status_code == 201, r.text
    return r.json()["data"]


def oracle(kb, case):
    """Answers intake questions from a DDXPlus patient record (same as app.cli._oracle)."""
    from app.cli import _oracle

    return _oracle(case)
