<div align="center">

# AI Clinic v2

**An intake that asks the right next question.**

[![AI Clinic v2 demo video: front desk booking, patient intake on a phone, doctor triage queue, cited Gemini note, copilot and evaluation](docs/demo/poster.jpg)](docs/demo/ai-clinic-v2-demo.mp4)

▶ [Watch the 60-second demo](docs/demo/ai-clinic-v2-demo.mp4) · one end-to-end flow plus every feature

![FastAPI](https://img.shields.io/badge/FastAPI-0.11x-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React_19-TypeScript-3178C6?logo=typescript&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-Atlas-47A248?logo=mongodb&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ONNX_Runtime-EB5B2D)
![Gemini](https://img.shields.io/badge/Gemini-3.8_Flash-1F5EFF?logo=googlegemini&logoColor=white)
![Tests](https://img.shields.io/badge/tests-48_pytest_·_10_vitest_·_2_e2e-0f766e)

[What it does](#what-it-does) · [Results](#results) · [How the agent works](#how-the-intake-agent-works) ·
[Getting started](#getting-started) · [Docs](#documentation)

</div>

> [!WARNING]
> **Research and teaching project, not a medical device.** The model is trained on the synthetic
> DDXPlus dataset and is not clinically validated. Doctors make every diagnosis and write every
> prescription. Do not enter real patient data.

## What it does

AI Clinic v2 connects a clinic's **front desk**, its **patients** and its **doctors**, with an AI
intake agent in the middle:

1. **The front desk books a visit.** The patient gets a link (or QR code). No account needed.
2. **The patient describes the problem in their own words** on their phone. Gemini maps the text
   to structured symptoms; the **intake agent** then asks one question at a time, each chosen by
   **expected information gain** over a calibrated XGBoost model trained on **1.3 million DDXPlus
   cases**, and stops when it is confident. Patients never see predictions.
3. **Fixed rules decide urgency** (red flags such as loss of consciousness or chest pain at rest,
   plus probability mass on critical conditions). Emergencies stop the interview and jump to the
   top of the doctor's queue.
4. **The doctor gets a triaged queue and a pre-visit note** written by Gemini in which every claim
   cites what the patient said, a calibrated differential, the interview with the information gain
   of each question, and a **copilot** that answers by calling tools over the real model
   (compare conditions, suggest questions, re-score "what if").
5. **The doctor decides**: records the final diagnosis (which feeds live model-vs-doctor
   agreement), and writes the prescription with **RxNorm** names and an **openFDA label allergy
   check**; the PDF is generated server-side.

| Doctor: triaged case with a cited Gemini note | Patient: adaptive question on a phone |
| --- | --- |
| ![Doctor case view](docs/screenshots/dr_case_top.png) | <img src="docs/screenshots/p_detail.png" alt="Pain detail card on a phone" width="300"> |
| **Triage queue, emergencies first** | **Prescribing with an FDA-label allergy alert** |
| ![Triage queue](docs/screenshots/dr_queue.png) | ![Allergy alert](docs/screenshots/dr_rx_label.png) |

## Results

Served model, **10,000 held-out DDXPlus test patients**, simulated interviews
([full evaluation](docs/EVALUATION.md)):

| | Top-1 | Top-3 | Questions | Urgent cases missed |
| --- | --- | --- | --- | --- |
| Chief complaint only | 37.7% | 60.0% | 0 | 25.9% |
| 20 random questions | 74.4% | 90.3% | 20 | 5.7% |
| **Information-gain agent (deployed)** | **98.7%** | **99.9%** | **2.7** | **0.3%** |
| Every answer known (upper bound) | 99.8% | 100% | all | — |

Calibration error (ECE) of the agent's final belief: **0.005**.

**Seven models were compared under one protocol** (naive Bayes, logistic regression, random forest
— v1's model —, XGBoost, LightGBM, a residual MLP and a set transformer, trained on an RTX 4050).
The MLP was the best *classifier*; **XGBoost was the best *agent*** (more accurate, better
calibrated, fewer missed urgent cases), so XGBoost is served. Choosing by end-to-end agent metrics
rather than classifier accuracy is the main methodological point of the project.

![Model comparison](docs/screenshots/model_table_full.png)

![Information gain vs random questions](docs/img/questions_vs_accuracy.png)

## What changed from v1

[AI-CLINIC v1](https://github.com/Shoaib1M/AI-CLINIC) predicted one of 10 conditions from a
1,000-row synthetic CSV with a random forest. v2 rebuilds the AI and hardens the app:

| | v1 | v2 |
| --- | --- | --- |
| Data | 1,000 synthetic rows, 10 conditions | DDXPlus: 1.3M patients, 49 conditions, 223 evidences |
| Model | Random forest on a full symptom list | 7 models compared; XGBoost served via ONNX, temperature-calibrated |
| Intake | Front desk types symptoms | Patient self-intake; adaptive questions by expected information gain; stopping rule |
| Safety | — | Deterministic red-flag + risk triage; "uncertain, refer" output; min-questions guard |
| LLM | — | Gemini: complaint parsing, cited note with code-enforced grounding, tool-using copilot, model fallback chain |
| Stack | Flask, React JS, JWT in localStorage | FastAPI, React 19 + TypeScript, HttpOnly cookie + CSRF, rate limiting |
| Workflow | Book, predict, prescribe | Calendar with clash detection, QR intake links, triage queue, RxNorm/openFDA prescribing, live agreement, audit log, Ctrl+K, dark mode |
| Quality | 80 pytest + 19 vitest | 48 pytest + 10 vitest + Playwright E2E, CI, Docker |

## How the intake agent works

```
state → calibrated XGBoost → p(condition | answers)          (belief)
      → fixed red-flag + risk rules → emergency / urgent / routine
      → stop?  top-1 ≥ 0.85 after ≥ 3 questions · 20-question budget · no informative question left
      → else ask argmax_g  H(p) − E_answer[ H(p | answer to g) ]   (expected information gain)
```

* **One model for any stage of the interview.** Training batches are simulated partial
  interviews, so the model knows "denied" from "not asked yet".
* **Fast look-ahead.** Information gain for all 214 candidate questions is one vectorised Bayes
  update over a likelihood table; the classifier runs once per real answer (< 1 ms).
* **The same code is evaluated and served.** The offline evaluation calls the agent's own
  `expected_gains_batch` and `Triage` on the exported ONNX file.
* **LLM boundaries are enforced in code.** Gemini can only choose symptom codes from a closed
  list; its notes lose any citation that does not exist, any condition the model did not rank and
  any percentage; the copilot gets numbers only from tools. Urgency is never decided by the LLM.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Layer | Technology |
| --- | --- |
| Frontend | React 19, TypeScript 7, Vite 8, TanStack Query, React Router, hand-written CSS (Inter / Inter Tight), qrcode.react |
| Backend | Python 3.12, FastAPI, Pydantic v2, PyMongo, bcrypt, PyJWT, ReportLab |
| ML | XGBoost, LightGBM, scikit-learn, PyTorch (CUDA) for training; ONNX + ONNX Runtime for serving |
| LLM | Google Gemini (`gemini-3.8-flash`, fallback `gemini-3.5-flash-lite`) via `google-genai`, JSON-schema output and function calling |
| Data | MongoDB Atlas (JSON-schema validators, indexes); `mongomock://` for tests and offline demos |
| External APIs | NLM RxNorm, openFDA drug labels |
| Quality | pytest, Vitest + Testing Library, Playwright, Ruff, GitHub Actions, Docker Compose |

## Getting started

Prerequisites: **Python 3.11–3.12** with [uv](https://docs.astral.sh/uv/), **Node 22+**, and
optionally a MongoDB Atlas cluster and a Gemini API key. The trained model is committed in
`backend/artifacts/`, so no training is needed to run the app.

```bash
git clone https://github.com/Shoaib1M/AI-Clinic-v2.git && cd AI-Clinic-v2
cp .env.example .env          # then edit .env (see below)

cd backend && uv sync         # API dependencies (+ dev tools)
cd ../frontend && npm install
```

Fill in `.env`:

| Variable | Purpose |
| --- | --- |
| `MONGODB_URI` | Atlas string `mongodb+srv://…` or `mongodb://localhost:27017`. `mongomock://` = in-memory demo database that seeds itself at startup |
| `MONGODB_DB` | Database name, default `ai_clinic_v2` |
| `GEMINI_API_KEY` | Google AI Studio key. Empty = offline fallbacks (keyword parser, template note; copilot disabled) |
| `JWT_SECRET` | 32+ random characters (`python -c "import secrets; print(secrets.token_urlsafe(48))"`) |
| `DEMO_DOCTOR_PASSWORD`, `DEMO_FRONTDESK_PASSWORD` | Passwords for the demo accounts `dr.mehta` and `frontdesk` |

With a real MongoDB, create the demo clinic once (staff, 24 fictional patients, three weeks of past
visits run through the real agent, and today's queue):

```bash
cd backend && uv run python -m app.cli seed            # add --reset to rebuild it
```

Run it (two terminals):

```bash
cd backend && uv run uvicorn app.main:app --reload     # API  → http://127.0.0.1:8000/docs
cd frontend && npm run dev                             # web  → http://localhost:5173
```

Sign in as `dr.mehta` (doctor) or `frontdesk` (front desk); the sign-in page lists the demo
accounts in development. Book a visit, open the intake link on your phone, answer, then open the
case as the doctor.

**Docker:** `docker compose up --build` → http://localhost:8080 (MongoDB, API and nginx-served SPA).

## Testing

```bash
cd backend && uv run pytest            # 48 tests: ML maths, agent, triage, LLM guardrails, API, PDF
cd frontend && npm test                # 10 tests: API client, intake flow, routing and auth
cd frontend && npx playwright test     # full stack E2E: booking → phone intake → doctor review
```

Backend tests use an in-memory MongoDB and a scripted fake Gemini, so they need no network.
CI runs all three suites on every push.

## Reproducing the model

```bash
cd backend && uv sync --group training                 # PyTorch (CUDA), XGBoost, LightGBM, …
# download DDXPlus (figshare, CC-BY 4.0) into data/raw/ and unzip, then:
uv run python -m training.prepare_data                 # 1.3M patients → arrays (~3 min)
uv run python -m training.train_trees --model xgb      # GPU, ~8 min on an RTX 4050
uv run python -m training.train_torch --arch mlp       # also: transformer, logreg
uv run python -m training.train_trees --model rf       # also: lgbm
uv run python -m training.compare                      # 7-model comparison
uv run python -m training.export --run xgb             # → artifacts/model.onnx + lookup tables
uv run python -m training.evaluate_agent --run served --n 10000 --write
```

No local GPU? [`backend/training/colab_train.ipynb`](backend/training/colab_train.ipynb) runs the
same pipeline on Google Colab.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Intake loop, LLM boundaries, data model, security, clinic rules |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Data, model selection, agent evaluation, stopping, calibration, limitations |
| [docs/API.md](docs/API.md) | Endpoints, error codes, intake question cards |

## Limitations

* DDXPlus is synthetic: consistent, complete answers and 49 mostly respiratory/cardiac conditions,
  with no "healthy" class. Real patients will need more questions and will be less predictable.
* Triage severity follows the dataset's labels, not a validated clinical triage standard.
* One clinic; in-process rate limiting (use Redis for several API instances).
* Not compliant with health-data regulations (HIPAA, GDPR, DPDP).

## Credits

DDXPlus: Fansi Tchango, Goel, Wu, Ghosn, Gagné (2022), CC-BY 4.0. Music in the demo: "Happy Beats
Business Moves Vol. 10" by Sascha Ende (CC BY 4.0). UI sounds: Kenney (CC0).
