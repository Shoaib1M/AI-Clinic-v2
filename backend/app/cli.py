"""Admin commands.

    python -m app.cli seed [--reset]          demo staff, patients, past visits and today's queue
    python -m app.cli create-user USERNAME --role doctor --full-name "Dr. Jane Smith"
"""

from __future__ import annotations

import argparse
import getpass
import json
import random
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

from app import db as database
from app.config import get_settings
from app.db import next_seq, utcnow
from app.llm.gemini import LLM, set_llm
from app.security import hash_password, verify_password

PATIENTS = [  # fictional people
    ("Aarav Sharma", "M", 1987), ("Meera Iyer", "F", 1992), ("Rohan Gupta", "M", 1975), ("Ananya Das", "F", 2001),
    ("Kabir Singh", "M", 1958), ("Ishita Banerjee", "F", 1969), ("Vihaan Reddy", "M", 2019),
    ("Saanvi Kulkarni", "F", 1984), ("Arjun Menon", "M", 1996), ("Diya Chatterjee", "F", 1950),
    ("Neil Fernandes", "M", 1979), ("Tara Joshi", "F", 1990), ("Farhan Qureshi", "M", 1966),
    ("Leela Pillai", "F", 1944), ("Dev Malhotra", "M", 2004), ("Nisha Verma", "F", 1973),
    ("Omar Siddiqui", "M", 1989), ("Riya Kapoor", "F", 1998), ("Sameer Khan", "M", 1961), ("Zoya Ahmed", "F", 2016),
    ("Kiran Rao", "F", 1982), ("Yash Patil", "M", 1993), ("Aditi Nair", "F", 1977), ("Manav Bhatt", "M", 1954),
]
ALLERGIES = {"Meera Iyer": "Penicillin", "Kabir Singh": "Sulfa drugs", "Leela Pillai": "Aspirin, NSAIDs"}


def _oracle(case: dict):
    from app.ml.runtime import get_runtime

    kb = get_runtime().kb
    by_group: dict[str, list[str]] = {}
    for t in case["evidences"]:
        code, val = kb.parse_token(t)
        if val is not None and kb.is_default(code, val):
            continue
        by_group.setdefault(kb.group_name_of(t), []).append(t)

    def answer(group: str) -> dict:
        toks = by_group.get(group, [])
        if not kb.is_detail(group) and kb.evidences[group].data_type == "B":
            return {"present": bool(toks)}
        values: dict = {}
        for t in toks:
            code, val = kb.parse_token(t)
            e = kb.evidences[code]
            if e.data_type == "B":
                values[code] = True
            elif e.numeric:
                values[code] = int(val)
            elif e.data_type == "M":
                values.setdefault(code, []).append(val)
            else:
                values[code] = val
        return {"values": values}

    return answer


def run_intake(appt: dict, case: dict) -> None:
    """Drive the real intake service with a DDXPlus test patient answering."""
    from app.services import intake

    token = intake.ensure_token(appt)
    view = intake.start(token, None, case["initial"])
    answer = _oracle(case)
    while view["status"] == "in_progress":
        q = view["question"]
        view = intake.answer(token, q["group"], answer(q["group"]))


def seed(reset: bool, use_connected: bool = False) -> None:
    from app.ml.runtime import get_runtime
    from app.services.appointments import clinic_tz

    s = get_settings()
    db = database.get_db() if use_connected else database.connect(s)
    if reset:
        for c in ("users", "patients", "appointments", "prescriptions", "audit_log", "counters"):
            db[c].drop()
    database.init_db(db)
    previous_llm = None
    from app.llm import gemini

    previous_llm = gemini._llm
    set_llm(LLM())  # template notes while seeding (fast, no API quota); doctors can regenerate with Gemini
    rt = get_runtime()
    rng = random.Random(7)

    min_len = 8 if s.app_env == "production" else 3

    def user(username, role, full_name, pw, specialty=None):
        var = f"DEMO_{'DOCTOR' if role == 'doctor' else 'FRONTDESK'}_PASSWORD"
        if not pw or len(pw) < min_len:
            raise SystemExit(f"Set {var} ({min_len}+ characters) in .env")
        db.users.update_one({"username": username}, {"$setOnInsert": {
            "username": username, "role": role, "full_name": full_name, "specialty": specialty,
            "password_hash": hash_password(pw), "active": True, "created_at": utcnow()}}, upsert=True)
        doc = db.users.find_one({"username": username})
        if not verify_password(pw, doc["password_hash"]):  # .env changed since the last seed: re-sync
            db.users.update_one({"_id": doc["_id"]}, {"$set": {"password_hash": hash_password(pw)}})
            print(f"updated the {username} password from {var}")
        return doc

    d1 = user("dr.mehta", "doctor", "Dr. Anika Mehta", s.demo_doctor_password, "General Medicine")
    d2 = user("dr.rao", "doctor", "Dr. Vikram Rao", s.demo_doctor_password, "Pulmonology")
    user("frontdesk", "frontdesk", "Priya Nair", s.demo_frontdesk_password)
    if db.appointments.count_documents({}) > 0:
        print("appointments already exist; use --reset to rebuild the demo data")
        return

    patients = []
    for name, sex, year in PATIENTS:
        doc = {"code": f"PAT-{next_seq(db, 'patient'):06d}", "full_name": name, "sex": sex, "birth_year": year,
               "phone": f"+91 98{rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(100, 999)}",
               "allergies": ALLERGIES.get(name), "created_at": utcnow()}
        doc["_id"] = db.patients.insert_one(doc).inserted_id
        patients.append(doc)

    cases = json.loads((Path(s.artifacts_dir) / "demo_cases.json").read_text(encoding="utf-8"))
    tz = clinic_tz()
    today = datetime.now(tz).date()

    def pick_case(p):
        age = today.year - p["birth_year"]
        pool = [c for c in cases if c["sex"] == p["sex"] and abs(c["age"] - age) <= 15] or cases
        return rng.choice(pool)

    def new_appt(p, doc, when, status, minutes=15, vtype="consultation"):
        a = {"code": f"APT-{next_seq(db, 'appointment'):06d}", "patient_id": p["_id"], "doctor_id": doc["_id"],
             "starts_at": when.astimezone(UTC), "duration_min": minutes, "visit_type": vtype,
             "reason": "", "status": status, "triage_level": None, "triage_rank": -1,
             "created_at": utcnow(), "updated_at": utcnow()}
        a["_id"] = db.appointments.insert_one(a).inserted_id
        return a

    # past 3 weeks: completed visits with intake + doctor diagnosis (feeds the live-agreement dashboard)
    n_past = 0
    for back in range(21, 0, -1):
        day = today - timedelta(days=back)
        if day.weekday() == 6:
            continue
        for slot in rng.sample(range(32), 3):
            p, doc = rng.choice(patients), rng.choice([d1, d2])
            when = datetime.combine(day, time(9, 0), tz) + timedelta(minutes=15 * slot)
            a = new_appt(p, doc, when, "scheduled")
            case = pick_case(p)
            run_intake(a, case)
            a = db.appointments.find_one({"_id": a["_id"]})
            diff = [d["condition"] for d in a["intake"]["result"]["differential"]]
            truth = case["pathology"] if rng.random() < 0.93 else rng.choice([c.name for c in rt.kb.conditions])
            db.appointments.update_one({"_id": a["_id"]}, {"$set": {
                "status": "completed",
                "final_diagnosis": {"condition": truth, "other_text": None,
                                    "ai_rank": diff.index(truth) + 1 if truth in diff else None,
                                    "had_ai_result": True, "recorded_by": doc["_id"], "recorded_at": when}}})
            n_past += 1

    # today: a realistic queue
    slots = [time(9, 30), time(10, 0), time(10, 15), time(10, 45), time(11, 30), time(12, 0), time(14, 0),
             time(14, 30), time(15, 15), time(16, 0)]
    urgent_case = next(c for c in cases if c["pathology"] == "Possible NSTEMI / STEMI")
    for i, t in enumerate(slots):
        if today.weekday() == 6:
            break
        p, doc = patients[i], d1 if i % 3 else d2
        when = datetime.combine(today, t, tz)
        status = "checked_in" if i < 5 else "scheduled"
        a = new_appt(p, doc, when, status, vtype="urgent" if i == 1 else "consultation")
        if i == 1:
            run_intake(a, urgent_case | {"age": today.year - p["birth_year"], "sex": p["sex"]})
        elif i < 5:
            run_intake(a, pick_case(p))
        else:
            from app.services import intake

            intake.ensure_token(a)
    set_llm(previous_llm)
    print(f"seeded 3 staff, {len(patients)} patients, {n_past} past visits and today's queue")
    print("sign in: dr.mehta / frontdesk with the passwords from .env")


def sync_demo_passwords(db, settings) -> list[str]:
    """Point existing demo accounts at the passwords in the environment (hashes are stored at seed time)."""
    changed = []
    for usernames, pw in ((("dr.mehta", "dr.rao"), settings.demo_doctor_password),
                          (("frontdesk",), settings.demo_frontdesk_password)):
        if not pw:
            continue
        for u in usernames:
            doc = db.users.find_one({"username": u})
            if doc and not verify_password(pw, doc["password_hash"]):
                db.users.update_one({"_id": doc["_id"]}, {"$set": {"password_hash": hash_password(pw)}})
                changed.append(u)
    return changed


def create_user(username: str, role: str, full_name: str) -> None:
    db = database.connect(get_settings())
    database.init_db(db)
    pw = getpass.getpass("Password (8+ characters): ")
    if len(pw) < 8:
        raise SystemExit("password too short")
    db.users.insert_one({"username": username.lower(), "role": role, "full_name": full_name,
                         "password_hash": hash_password(pw), "active": True, "created_at": utcnow()})
    print(f"created {role} {username}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m app.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed")
    s.add_argument("--reset", action="store_true")
    c = sub.add_parser("create-user")
    c.add_argument("username")
    c.add_argument("--role", choices=["doctor", "frontdesk"], required=True)
    c.add_argument("--full-name", required=True)
    args = ap.parse_args()
    if args.cmd == "seed":
        seed(args.reset)
    else:
        create_user(args.username, args.role, args.full_name)


if __name__ == "__main__":
    main()
