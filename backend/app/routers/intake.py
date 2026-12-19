"""Public patient intake (no account; the unguessable token in the link is the credential)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from app.security import RateLimiter
from app.services import intake

router = APIRouter(prefix="/api/intake", tags=["intake"])
_rl = RateLimiter(limit=240, window_s=300)  # per token+IP: generous for humans, stops scripted abuse


def throttle(token: str, request: Request) -> None:
    _rl.check(f"{token}|{request.client.host if request.client else '-'}")


class StartIn(BaseModel):
    text: str | None = Field(default=None, max_length=600)
    picked: str | None = Field(default=None, max_length=20)


class AnswerIn(BaseModel):
    group: str = Field(max_length=30)
    present: bool | None = None
    values: dict | None = None


@router.get("/{token}", dependencies=[Depends(throttle)])
def view(token: str):
    return {"data": intake.public_view(token)}


@router.post("/{token}/start", dependencies=[Depends(throttle)])
def start(token: str, body: StartIn):
    return {"data": intake.start(token, body.text, body.picked)}


@router.post("/{token}/answer", dependencies=[Depends(throttle)])
def answer(token: str, body: AnswerIn):
    return {"data": intake.answer(token, body.group, {"present": body.present, "values": body.values})}


@router.post("/{token}/undo", dependencies=[Depends(throttle)])
def undo(token: str):
    return {"data": intake.undo(token)}
