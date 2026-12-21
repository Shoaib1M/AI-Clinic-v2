"""HTTP API: auth/security, appointments, intake flow, prescriptions, insights."""

from __future__ import annotations

from io import BytesIO

from fastapi.testclient import TestClient

from tests.conftest import next_slot, oracle


# ------------------------------------------------------------------ auth & security
def test_health(client):
    body = client.get("/api/health").json()["data"]
    assert body["model"] == "ok" and body["database"] == "ok" and body["llm"] == "fallback"


def test_login_sets_httponly_cookie(app, users):
    c = TestClient(app)
    r = c.post("/api/auth/login", json={"username": "DOC", "password": "password-123"})
    assert r.status_code == 200
    set_cookie = r.headers.get_list("set-cookie")
    assert any("aic_session=" in h and "HttpOnly" in h for h in set_cookie)
    assert any("aic_csrf=" in h and "HttpOnly" not in h for h in set_cookie)
    assert "password_hash" not in r.text
    assert c.get("/api/auth/me").json()["data"]["role"] == "doctor"


def test_bad_login_and_rate_limit(app, users):
    c = TestClient(app)
    for _ in range(10):
        assert c.post("/api/auth/login", json={"username": "desk2", "password": "nope"}).status_code == 401
    r = c.post("/api/auth/login", json={"username": "desk2", "password": "nope"})
    assert r.status_code == 429 and r.json()["error"]["code"] == "RATE_LIMITED"


def test_csrf_required_for_writes(app, users, patient):
    c = TestClient(app)
    c.post("/api/auth/login", json={"username": "desk", "password": "password-123"})
    r = c.post("/api/patients", json={"full_name": "No Csrf", "phone": "+91 90000 00000", "sex": "M",
                                      "birth_year": 1980})
    assert r.status_code == 403 and r.json()["error"]["code"] == "CSRF_FAILED"


def test_unauthenticated_and_roles(client, doctor, patient, users):
    assert client.get("/api/appointments").status_code == 401
    r = doctor.post("/api/appointments", json={"patient_id": patient["id"], "doctor_id": str(users["doc"]["_id"]),
                                               "starts_at": next_slot()})
    assert r.status_code == 403  # only the front desk books


def test_validation_errors_are_per_field(desk):
    r = desk.post("/api/patients", json={"full_name": "X", "phone": "abc", "sex": "Q", "birth_year": 1800})
    assert r.status_code == 422
    details = r.json()["error"]["details"]
    assert {"full_name", "phone", "sex", "birth_year"} <= set(details)


# ------------------------------------------------------------------ appointments
def test_booking_creates_intake_link(appointment):
    assert appointment["status"] == "scheduled"
    assert appointment["intake_status"] == "pending"
    assert "/intake/" in appointment["intake_link"]


def test_slot_clash_is_409(desk, appointment, users, patient):
    r = desk.post("/api/patients", json={"full_name": "Other Person", "phone": "+91 91111 11111", "sex": "M",
                                         "birth_year": 1970})
    other = r.json()["data"]
    clash = desk.post("/api/appointments", json={"patient_id": other["id"], "doctor_id": str(users["doc"]["_id"]),
                                                 "starts_at": next_slot(minute=0), "duration_min": 30})
    assert clash.status_code == 409 and clash.json()["error"]["code"] == "SLOT_TAKEN"
    ok = desk.post("/api/appointments", json={"patient_id": other["id"], "doctor_id": str(users["doc2"]["_id"]),
                                              "starts_at": next_slot(minute=0)})
    assert ok.status_code == 201  # a different doctor is free
    slots = desk.get("/api/appointments/slots", params={"doctor_id": str(users["doc"]["_id"]),
                                                        "day": next_slot()[:10]}).json()["data"]
    assert next(s for s in slots if s["local"] == "10:00")["available"] is False


def test_outside_hours_rejected(desk, patient, users):
    r = desk.post("/api/appointments", json={"patient_id": patient["id"], "doctor_id": str(users["doc"]["_id"]),
                                             "starts_at": next_slot(hour=20)})
    assert r.status_code == 422 and r.json()["error"]["code"] == "OUTSIDE_HOURS"


def test_status_machine(desk, doctor, appointment):
    aid = appointment["id"]
    assert desk.patch(f"/api/appointments/{aid}", json={"status": "completed"}).status_code == 409
    assert doctor.patch(f"/api/appointments/{aid}", json={"status": "checked_in"}).status_code == 403
    assert desk.patch(f"/api/appointments/{aid}", json={"status": "checked_in"}).status_code == 200
    assert doctor.patch(f"/api/appointments/{aid}", json={"status": "in_consultation"}).status_code == 200
    r = doctor.patch(f"/api/appointments/{aid}", json={"status": "completed"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "DIAGNOSIS_REQUIRED"
    assert doctor.post(f"/api/appointments/{aid}/diagnosis", json={"condition": "Bronchitis"}).status_code == 200
    assert doctor.patch(f"/api/appointments/{aid}", json={"status": "completed"}).status_code == 200


def test_list_search_and_triage_sort(desk, appointment):
    r = desk.get("/api/appointments", params={"q": "test pat", "sort": "triage"})
    assert r.json()["meta"]["total"] == 1
    assert r.json()["data"][0]["top_condition"] is None  # front desk never sees AI conditions


# ------------------------------------------------------------------ intake flow
def _token(appt):
    return appt["intake_link"].rsplit("/", 1)[1]


def test_full_intake_flow(client, desk, doctor, appointment, kb, demo_cases):
    token = _token(appointment)
    case = next(c for c in demo_cases if c["sex"] == "F" and c["initial"] == "E_201")
    view = client.get(f"/api/intake/{token}").json()["data"]
    assert view["status"] == "pending" and view["first_name"] == "Test" and view["complaints"]

    r = client.post(f"/api/intake/{token}/start", json={"picked": case["initial"]})
    assert r.status_code == 200
    view = r.json()["data"]
    answer = oracle(kb, case)
    steps = 0
    while view["status"] == "in_progress":
        q = view["question"]
        assert "differential" not in view and "probability" not in str(view)  # patients never see the AI
        view = client.post(f"/api/intake/{token}/answer", json={"group": q["group"], **answer(q["group"])}) \
            .json()["data"]
        steps += 1
        assert steps <= 25
    assert view["status"] == "completed"

    doc_view = doctor.get(f"/api/appointments/{appointment['id']}").json()["data"]
    intake = doc_view["intake"]
    assert intake["result"]["differential"][0]["probability"] > 0
    assert intake["result"]["triage"]["level"] in ("routine", "urgent", "emergency")
    assert intake["summary"]["source"] == "template"  # FakeLLM has no JSON reply -> fallback note
    assert len(intake["belief_trace"]) >= 1 and intake["transcript"][0]["kind"] == "complaint"

    desk_view = desk.get(f"/api/appointments/{appointment['id']}").json()["data"]
    assert "result" not in desk_view["intake"] and "transcript" not in desk_view["intake"]


def test_intake_rejects_stale_answers_and_supports_undo(client, appointment):
    token = _token(appointment)
    view = client.post(f"/api/intake/{token}/start", json={"text": "I have a terrible cough"}).json()["data"]
    q = view["question"]
    r = client.post(f"/api/intake/{token}/answer", json={"group": "E_9999", "present": True})
    assert r.status_code == 409
    first = client.post(f"/api/intake/{token}/answer", json={"group": q["group"], "present": False}).json()["data"]
    if first["status"] == "in_progress":
        back = client.post(f"/api/intake/{token}/undo").json()["data"]
        assert back["question"]["group"] == q["group"]
    assert client.post(f"/api/intake/{token}/start", json={"text": "again"}).status_code == 409


def test_intake_unknown_token(client):
    assert client.get("/api/intake/not-a-real-token").status_code == 404


def test_emergency_case_jumps_the_queue(client, desk, doctor, appointment, users, patient):
    token = _token(appointment)
    # chief complaint text mentioning loss of consciousness -> red flag -> interview stops immediately
    view = client.post(f"/api/intake/{token}/start", json={"text": "I passed out at home"}).json()["data"]
    assert view["status"] == "completed"
    q = doctor.get("/api/appointments", params={"sort": "triage"}).json()["data"]
    assert q[0]["triage_level"] == "emergency"


def test_copilot_endpoint(client, doctor, appointment, llm):
    token = _token(appointment)
    client.post(f"/api/intake/{token}/start", json={"picked": "E_91"})
    llm.tool_script = [("get_case", {}), ("suggest_questions", {"n": 2})]
    llm.final_text = "Ask about cough."
    r = doctor.post(f"/api/appointments/{appointment['id']}/copilot",
                    json={"messages": [{"role": "user", "text": "next question?"}]})
    assert r.status_code == 200
    body = r.json()["data"]
    assert body["text"] == "Ask about cough." and [t["tool"] for t in body["trace"]] == ["get_case",
                                                                                         "suggest_questions"]
    llm.fail = True
    assert doctor.post(f"/api/appointments/{appointment['id']}/copilot",
                       json={"messages": [{"role": "user", "text": "x"}]}).status_code == 503


# ------------------------------------------------------------------ prescriptions
def test_prescription_and_pdf(desk, doctor, appointment):
    from pypdf import PdfReader

    aid = appointment["id"]
    body = {"appointment_id": aid, "diagnosis": "Acute bronchitis",
            "medications": [{"name": "Salbutamol", "dose": "100 mcg", "frequency": "2 puffs as needed",
                             "duration": "7 days"}], "advice": "Rest & fluids <b>", "follow_up_days": 7}
    assert doctor.post("/api/prescriptions", json=body).status_code == 409  # consultation not started
    desk.patch(f"/api/appointments/{aid}", json={"status": "checked_in"})
    doctor.patch(f"/api/appointments/{aid}", json={"status": "in_consultation"})
    assert desk.post("/api/prescriptions", json=body).status_code == 403
    r = doctor.post("/api/prescriptions", json=body)
    assert r.status_code == 201
    rx = r.json()["data"]
    assert rx["code"].startswith("RX-")
    assert doctor.post("/api/prescriptions", json=body).status_code == 409
    pdf = desk.get(f"/api/prescriptions/{rx['id']}/pdf")
    assert pdf.headers["content-type"] == "application/pdf"
    text = "".join(p.extract_text() for p in PdfReader(BytesIO(pdf.content)).pages)
    assert "Acute bronchitis" in text and "Salbutamol" in text and "Rest & fluids <b>" in text


def test_drug_label_allergy_alert(monkeypatch, doctor, appointment):
    from app.services import drugs

    monkeypatch.setattr(drugs, "_label", lambda name: {
        "openfda": {"generic_name": ["AMOXICILLIN"], "pharm_class_epc": ["Penicillin-class Antibacterial [EPC]"]},
        "contraindications": ["4 CONTRAINDICATIONS History of serious hypersensitivity."]})
    r = doctor.get("/api/drugs/label", params={"name": "Amoxicillin", "appointment_id": appointment["id"]})
    data = r.json()["data"]
    assert data["allergy_alerts"] and "penicillin" in data["allergy_alerts"][0]
    assert data["contraindications"].startswith("History")


# ------------------------------------------------------------------ insights
def test_model_card_public(client):
    m = client.get("/api/model").json()["data"]
    assert m["classes"] == 49 and m["temperature"] > 0 and m["policy"]["max_questions"] >= 5


def test_insights_and_audit(client, doctor, desk, appointment):
    token = _token(appointment)
    client.post(f"/api/intake/{token}/start", json={"text": "I passed out at home"})
    aid = appointment["id"]
    desk.patch(f"/api/appointments/{aid}", json={"status": "checked_in"})
    doctor.patch(f"/api/appointments/{aid}", json={"status": "in_consultation"})
    doctor.post(f"/api/appointments/{aid}/diagnosis", json={"condition": "Anemia"})
    ins = doctor.get("/api/insights").json()["data"]
    assert ins["intakes_completed"] == 1 and ins["labelled"] == 1
    assert desk.get("/api/insights").status_code == 403
    actions = [a["action"] for a in doctor.get("/api/audit").json()["data"]]
    assert "intake.completed" in actions and "auth.login" in actions
    assert all("symptom" not in str(a) for a in actions)


def test_allergy_check_without_label_class():
    from app.services.drugs import allergy_alerts

    # amoxicillin/clavulanate labels carry no class: the explicit family map still catches it
    assert allergy_alerts("Amoxicillin", ["AMOXICILLIN AND CLAVULANATE"], [], "Penicillin")
    assert allergy_alerts("Ibuprofen", ["IBUPROFEN"], [], "Aspirin, NSAIDs")
    assert allergy_alerts("Cetirizine", ["CETIRIZINE"], [], "Penicillin") == []
    text = "History of hypersensitivity to any other beta-lactams (e.g., penicillins or cephalosporins)."
    assert "contraindications" in allergy_alerts("Ceftriaxone X", [], [], "penicillin", text)[0]


def test_serves_built_spa_alongside_api(db, llm, tmp_path):
    from app.config import get_settings
    from app.main import create_app

    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><div id=root></div>")
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "favicon.svg").write_text("<svg/>")
    c = TestClient(create_app(get_settings().model_copy(update={"static_dir": tmp_path}), connect_db=False))
    assert "id=root" in c.get("/app/appointments/123").text  # client-side route -> index.html
    assert c.get("/assets/app.js").text == "console.log(1)"
    assert c.get("/favicon.svg").text == "<svg/>"
    r = c.get("/api/does-not-exist")
    assert r.status_code == 404 and r.json()["error"]["code"] == "NOT_FOUND"  # API 404s stay JSON
    assert c.get("/api/health").status_code == 200
    assert "id=root" in c.get("/..%2F..%2Fsecrets").text  # no path traversal: falls back to index.html


def test_demo_accounts_hidden_in_production_unless_enabled(db, llm):
    from app.config import get_settings
    from app.routers.auth import demo_accounts

    prod = get_settings().model_copy(update={"app_env": "production"})
    assert demo_accounts(prod)["data"] == []
    shown = demo_accounts(prod.model_copy(update={"show_demo_accounts": True}))["data"]
    assert [a["username"] for a in shown] == ["dr.mehta", "frontdesk"]


def test_sync_demo_passwords(db, users):
    from app.cli import sync_demo_passwords
    from app.config import get_settings
    from app.security import hash_password, verify_password

    db.users.insert_one({"username": "dr.mehta", "role": "doctor", "full_name": "Dr",
                         "password_hash": hash_password("old-password")})
    s = get_settings().model_copy(update={"demo_doctor_password": "new-pass", "demo_frontdesk_password": ""})
    assert sync_demo_passwords(db, s) == ["dr.mehta"]
    assert verify_password("new-pass", db.users.find_one({"username": "dr.mehta"})["password_hash"])
    assert sync_demo_passwords(db, s) == []  # idempotent
