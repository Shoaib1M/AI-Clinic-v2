# API reference

Interactive OpenAPI docs are served by FastAPI at **`/docs`** (Swagger UI) and `/redoc` when
the API is running. This page summarises the contract.

**Envelope.** Success: `{"data": …, "meta"?: {…}}`. Error:
`{"error": {"code": "SLOT_TAKEN", "message": "…", "details"?: {…}}}`. Validation errors (422)
return per-field messages in `details`.

**Auth.** `POST /api/auth/login` sets an HttpOnly `aic_session` cookie and a readable `aic_csrf`
cookie. Every non-GET request with a cookie session must send `X-CSRF-Token: <aic_csrf>`.
API clients may instead send `Authorization: Bearer <jwt>`.

| Method | Path | Role | Purpose |
| --- | --- | --- | --- |
| GET | `/api/health` | public | database, model and LLM status |
| POST | `/api/auth/login` | public | sign in (rate limited: 10 / 5 min) |
| POST | `/api/auth/logout` | any | clear the session |
| GET | `/api/auth/me` | any | current user |
| GET | `/api/auth/demo-accounts` | public, non-prod | demo logins for the sign-in page |
| GET | `/api/patients?q=` | staff | search by name, phone or code |
| POST | `/api/patients` | staff | create (duplicate name + phone → 409) |
| GET | `/api/patients/{id}` | staff | patient with visit history |
| GET | `/api/users/doctors` | staff | doctors for booking |
| GET | `/api/appointments` | staff | filter `status, triage, doctor_id, patient_id, mine, q, date_from, date_to`; `sort=time\|-time\|triage`; paginated |
| POST | `/api/appointments` | front desk | book; returns the patient intake link (clash → 409 `SLOT_TAKEN`) |
| GET | `/api/appointments/slots?doctor_id&day` | staff | 15-minute slots with availability |
| GET | `/api/appointments/stats` | staff | today's counts and waiting emergencies |
| GET | `/api/appointments/{id}` | staff | full record; doctors also get intake, differential, note, history |
| PATCH | `/api/appointments/{id}` | staff | `status` (role-checked transitions), `starts_at`/`duration_min` (front desk), `notes` (doctor) |
| POST | `/api/appointments/{id}/intake-link` | staff | issue or refresh the intake token |
| POST | `/api/appointments/{id}/diagnosis` | doctor | record the final diagnosis (feeds live agreement) |
| POST | `/api/appointments/{id}/summary` | doctor | regenerate the pre-visit note with Gemini |
| POST | `/api/appointments/{id}/copilot` | doctor | `{messages:[{role,text}]}` → `{text, trace[], model, latency_ms}` |
| POST | `/api/prescriptions` | doctor | create (one per visit) |
| GET | `/api/prescriptions/{id}` | staff | read |
| GET | `/api/prescriptions/{id}/pdf` | staff | PDF download |
| GET | `/api/drugs/search?q=` | doctor | RxNorm medication names |
| GET | `/api/drugs/label?name=&appointment_id=` | doctor | openFDA label sections + allergy alerts |
| GET | `/api/model` | public | model card: comparison, evaluation, policy |
| GET | `/api/conditions` | staff | the 49 DDXPlus conditions |
| GET | `/api/insights` | doctor | live model-vs-doctor agreement |
| GET | `/api/audit` | doctor | audit log, paginated |

## Patient intake (no account, token in the link)

| Method | Path | Body | Notes |
| --- | --- | --- | --- |
| GET | `/api/intake/{token}` | — | status, first name, common complaints or the current question |
| POST | `/api/intake/{token}/start` | `{text}` or `{picked}` | free text is parsed by Gemini (keyword fallback) |
| POST | `/api/intake/{token}/answer` | `{group, present}` or `{group, values}` | must answer the current question (else 409 `STALE_QUESTION`) |
| POST | `/api/intake/{token}/undo` | — | step back one answer |

Question cards:

```json
{"group": "E_91", "kind": "yes_no", "prompt": "Do you have a fever (either felt or measured with a thermometer)?", "is_history": false}

{"group": "E_53~detail", "kind": "details", "prompt": "Tell us more about the pain", "fields": [
  {"code": "E_56", "question": "How intense is the pain?", "kind": "scale", "min": 0, "max": 10},
  {"code": "E_55", "question": "Do you feel pain somewhere?", "kind": "multi", "searchable": true,
   "options": [{"value": "V_29", "label": "lower chest"}, "…"]}
]}
```

Answer to a details card: `{"group": "E_53~detail", "values": {"E_56": 7, "E_55": ["V_29"]}}`.
Patients never receive conditions, probabilities or urgency in any response.

## Error codes

`VALIDATION_ERROR` 422 · `UNAUTHORIZED` / `SESSION_EXPIRED` / `INVALID_CREDENTIALS` 401 ·
`FORBIDDEN` / `CSRF_FAILED` 403 · `NOT_FOUND` 404 · `SLOT_TAKEN` / `INVALID_TRANSITION` /
`CONCURRENT_UPDATE` / `PRESCRIPTION_EXISTS` / `STALE_QUESTION` / `INTAKE_STARTED` 409 ·
`INTAKE_EXPIRED` / `INTAKE_CLOSED` 410 · `OUTSIDE_HOURS` / `DIAGNOSIS_REQUIRED` /
`COMPLAINT_NOT_UNDERSTOOD` 422 · `RATE_LIMITED` 429 · `LLM_UNAVAILABLE` / `DATABASE_UNAVAILABLE` 503.
