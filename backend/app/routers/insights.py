from __future__ import annotations

from collections import Counter, defaultdict

from fastapi import APIRouter, Depends, Query

from app.db import get_db
from app.ml.runtime import get_runtime
from app.security import require_role
from app.services.appointments import _aware, clinic_tz

router = APIRouter(prefix="/api", tags=["insights"])
doctor_only = require_role("doctor")
staff = require_role("doctor", "frontdesk")


@router.get("/model")
def model_card():
    rt = get_runtime()
    m = rt.meta
    return {"data": {
        "run": m["run"], "arch": m["arch"], "params": m["params"], "temperature": m["temperature"],
        "inputs": m["inputs"], "groups": m["groups"], "classes": m["classes"], "dataset": m["dataset"],
        "validation": m["validation"], "history": m["history"], "comparison": m.get("comparison", {}),
        "conditions": m["conditions"], "evaluation": rt.evaluation,
        "policy": {"confidence": rt.agent.config.confidence, "max_questions": rt.agent.config.max_questions,
                   "refer_below": rt.agent.config.refer_below,
                   "urgent_threshold": rt.agent.triage.urgent_threshold,
                   "critical_threshold": rt.agent.triage.critical_threshold},
    }}


@router.get("/conditions")
def conditions(user=Depends(staff)):
    rt = get_runtime()
    return {"data": [{"name": c.name, "icd10": c.icd10, "severity": c.severity} for c in rt.kb.conditions]}


@router.get("/insights")
def insights(user=Depends(doctor_only)):
    """Live monitoring: does the model agree with doctors on this clinic's real visits?"""
    db = get_db()
    done = list(db.appointments.find({"intake.status": "completed"},
                                     {"intake.result": 1, "final_diagnosis": 1, "starts_at": 1, "triage_level": 1}))
    triage = Counter(a.get("triage_level") or "routine" for a in done)
    questions = [a["intake"]["result"]["questions"] for a in done if a.get("intake", {}).get("result")]
    reasons = Counter(a["intake"]["result"]["stop_reason"] for a in done if a.get("intake", {}).get("result"))
    labelled = [a for a in done if (a.get("final_diagnosis") or {}).get("condition")]
    top1 = sum(1 for a in labelled if a["final_diagnosis"].get("ai_rank") == 1)
    top3 = sum(1 for a in labelled if (a["final_diagnosis"].get("ai_rank") or 99) <= 3)
    weekly: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    tz = clinic_tz()
    for a in labelled:
        d = _aware(a["starts_at"]).astimezone(tz)
        wk = f"{d.isocalendar().year}-W{d.isocalendar().week:02d}"
        weekly[wk][0] += 1
        weekly[wk][1] += int((a["final_diagnosis"].get("ai_rank") or 99) <= 3)
    misses = Counter(a["final_diagnosis"]["condition"] for a in labelled
                     if (a["final_diagnosis"].get("ai_rank") or 99) > 3)
    return {"data": {
        "intakes_completed": len(done), "labelled": len(labelled),
        "agreement_top1": top1 / len(labelled) if labelled else None,
        "agreement_top3": top3 / len(labelled) if labelled else None,
        "mean_questions": sum(questions) / len(questions) if questions else None,
        "question_histogram": sorted(Counter(questions).items()),
        "triage": dict(triage), "stop_reasons": dict(reasons),
        "weekly_agreement": [{"week": k, "n": v[0], "top3": v[1] / v[0]} for k, v in sorted(weekly.items())],
        "most_missed": misses.most_common(5),
    }}


@router.get("/audit")
def audit_log(page: int = Query(1, ge=1), page_size: int = Query(50, ge=1, le=200),
              action: str | None = Query(None, max_length=60), user=Depends(doctor_only)):
    db = get_db()
    q = {"action": {"$regex": f"^{action}"}} if action else {}
    total = db.audit_log.count_documents(q)
    rows = db.audit_log.find(q).sort("at", -1).skip((page - 1) * page_size).limit(page_size)
    return {"data": [{"at": _aware(r["at"]).isoformat(), "action": r["action"], "username": r.get("username"),
                      "role": r.get("role"), "entity": r.get("entity"), "entity_id": r.get("entity_id"),
                      "meta": r.get("meta", {})} for r in rows],
            "meta": {"total": total, "page": page, "page_size": page_size}}
