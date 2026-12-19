"""Append-only audit trail of who did what. Never stores symptoms or free text."""

from __future__ import annotations

from app.db import get_db, utcnow


def record(action: str, user: dict | None = None, entity: str | None = None, entity_id: str | None = None,
           **meta) -> None:
    get_db().audit_log.insert_one({
        "at": utcnow(),
        "action": action,
        "user_id": str(user["_id"]) if user else None,
        "username": user["username"] if user else None,
        "role": user["role"] if user else "patient",
        "entity": entity,
        "entity_id": entity_id,
        "meta": meta,
    })
