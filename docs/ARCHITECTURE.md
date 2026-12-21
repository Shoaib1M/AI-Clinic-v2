# Architecture

AI Clinic v2 is three cooperating parts: a clinic workflow app, an **adaptive intake agent**
built on a calibrated classifier, and an **LLM layer** that only does language work. Each part
can fail without taking the others down.

```
                 ┌───────────────────────── React 19 + TypeScript (Vite) ─────────────────────────┐
  patient phone  │  /intake/:token        front desk: today, calendar, booking, QR intake links    │
  (no account)   │  questions only        doctor: triage queue, note, copilot, diagnosis, Rx       │
                 └────────────┬───────────────────────────────────────┬───────────────────────────┘
                              │ JSON (fetch, credentials: include)     │ HttpOnly session cookie + CSRF header
                 ┌────────────▼───────────────────────────────────────▼───────────────────────────┐
                 │ FastAPI  ── routers ── services ── Pydantic validation ── uniform error envelope │
                 │                                                                                  │
                 │  intake service ──► IntakeAgent ──► ONNX classifier (calibrated)                 │
                 │        │               │  EIG look-ahead (likelihood table)                      │
                 │        │               └─► Triage (deterministic red-flag + risk rules)          │
                 │        └──► LLM layer: complaint parser · grounded note · tool-using copilot     │
                 │                  (Gemini 3.8 Flash → Flash-Lite fallback → offline fallbacks)    │
                 │  drugs service ──► NLM RxNorm, openFDA labels (cached, optional)                 │
                 └────────────┬─────────────────────────────────────────────────────────────────────┘
                              │ PyMongo (JSON-schema validators, indexes, atomic counters)
                         MongoDB Atlas  (or mongomock:// in-memory for tests and demos)

  offline:  DDXPlus CSVs ─► prepare_data ─► train_torch / train_trees (RTX 4050) ─► compare ─► export ─► artifacts/
```

## The intake loop

One turn, all on CPU in well under a millisecond (excluding HTTP):

1. **Encode** the state: positive answers as features, an *asked* bit per question group (so
   "denied" and "unknown" differ), plus age and sex.
2. **Believe**: the classifier returns logits; temperature scaling (fitted on validation data)
   turns them into calibrated probabilities over 49 conditions.
3. **Triage**: fixed rules check red flags in the answers (loss of consciousness, chest pain at
   rest, stridor, …) and the probability mass on severity-1/2 conditions. Emergencies stop the
   interview immediately.
4. **Stop?** when the top probability ≥ τ (0.85) *and* at least 3 questions were asked, or the
   budget (20) is used, or no question has expected information gain above ε.
5. **Choose** the unasked question with the highest expected information gain:

   ```
   p_yes(g) = Σ_d p(d) · L[g, d]                    L[g, d] = P(group g positive | condition d)
   EIG(g)   = H(p) − [ p_yes·H(p | yes) + p_no·H(p | no) ]
   ```

   The look-ahead uses the likelihood table (Bayes update) so all 209 candidate questions are scored in
   one vectorised step; the classifier is re-run only on the real answer. A "yes" to a question
   with follow-ups (pain, skin, swelling) forces its **detail card** (location, character,
   intensity) next.

Why not reinforcement learning? EIG is training-free, explainable ("asked because it best
separates pneumonia from bronchitis"), and the same code runs in the API and in the offline
evaluation, so the reported numbers describe the deployed policy.

## Why the classifier sees partial interviews

A model trained only on complete records has never seen "cough = yes, fever = unknown". Every
training batch therefore samples a fresh simulated interview per patient on the GPU: the chief
complaint is always known, each positive group is revealed with probability *u*, negatives with
probability *v*, detail cards follow their parent, and 15% of rows are fully revealed. One model
then works after 0, 5 or 30 questions, and still scores 99.8% top-1 with full evidence.

## LLM boundaries

| Job | Model input | Guardrail enforced in code |
| --- | --- | --- |
| Chief complaint → symptoms | patient text (fenced as data) + closed list of codes | JSON-schema enum; every code re-validated; keyword parser fallback; patient can pick from a list |
| Pre-visit note | id-tagged facts F#/N#, DDXPlus knowledge K#, model differential, triage | unknown citations removed; conditions outside the differential dropped; percentages stripped; probabilities always the model's |
| Copilot | doctor's question + tool results | answers only via tools backed by the classifier, EIG engine and knowledge base; tool trace shown in the UI |
| Urgency | — | never the LLM: deterministic rules only |

Availability: `gemini-3.8-flash` → `gemini-3.5-flash-lite` on 5xx/timeout with a 2-minute circuit
breaker per model → deterministic template note. The note is written on a background thread so
the patient never waits for it.

## Data model (MongoDB)

| Collection | Key fields | Notes |
| --- | --- | --- |
| `users` | username (unique), role, password_hash (bcrypt) | `doctor` / `frontdesk` |
| `patients` | code `PAT-000001`, name, phone, sex, birth_year, allergies | allergies feed the drug-label check |
| `appointments` | code, patient_id, doctor_id, starts_at, status, triage_level/rank, `intake{…}`, final_diagnosis | intake session lives inside its appointment |
| `prescriptions` | code `RX-000001`, appointment_id, diagnosis, medications[] | one per visit, race-safe |
| `audit_log` | at, action, user, entity | never stores symptoms or free text |
| `counters` | seq per entity | atomic `$inc` codes |

The appointment's `intake` sub-document holds the token, state (`tokens`, `asked`, `prefilled`),
the transcript with the expected information gain of each question, the belief trace (top-5 and
entropy after every answer), the final result and the generated note. JSON-schema validators are
applied on a real MongoDB server; indexes cover the queue sort (`status`, `triage_rank`), calendar
range queries (`doctor_id`, `starts_at`) and token lookup (unique, sparse).

## Security

* Sessions: JWT in an **HttpOnly, SameSite=Lax** cookie; writes require the double-submit
  `X-CSRF-Token` header. Bearer tokens are also accepted for API clients (no CSRF needed).
* Login rate limit (10 attempts / 5 min per username+IP), bcrypt cost 12, no user enumeration.
* Roles enforced server-side on every route; front desk never receives clinical content.
* Patient links: 144-bit random tokens, 72-hour expiry, per-token rate limit, answers must match
  the question that was asked (stale or forged answers get `409`).
* Request logs record method, path, status and latency only; never bodies or query strings.
* Production refuses to start with a short `JWT_SECRET` or an in-memory database.

## Clinic rules

* Status machine: scheduled → checked-in → in consultation → completed, plus cancel / no-show /
  reinstate, each transition limited to a role; completing requires a recorded diagnosis.
* Optimistic concurrency: status updates match on the previous status, so two clicks from two
  screens cannot both win (`409 CONCURRENT_UPDATE`).
* Booking rejects overlaps for the same doctor *or* the same patient (`409 SLOT_TAKEN`), times
  outside 09:00–17:00 Mon–Sat (clinic time zone), past times and non-15-minute boundaries.
