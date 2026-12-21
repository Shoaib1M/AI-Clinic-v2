<div align="center">

[![AI Clinic v2 demo video: a front desk books a visit, the patient answers an adaptive intake on a phone, the doctor gets a triaged case with a cited Gemini note, a tool-using copilot and an FDA allergy check](docs/demo/preview.webp)](https://github.com/Shoaib1M/AI-Clinic-v2/blob/main/docs/demo/ai-clinic-v2-demo.mp4)

<sub>▶ Click the preview to watch the video with sound. 60 seconds: one patient end to end (front desk → phone → doctor), then the evidence. Every screen is the real app running locally with fictional demo patients.<br>Music: Sascha Ende, <a href="https://ende.app/en">ende.app</a> (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>) · UI sounds: <a href="https://kenney.nl">Kenney</a> (CC0)</sub>

</div>

<div align="center">

# AI Clinic v2

### An adaptive intake agent that asks the right next question — and a clinic built around it

A patient describes the problem in their own words. The agent asks only the questions that matter,
stops when it is sure, flags emergencies with fixed rules, and hands the doctor a triaged, cited case.
The doctor still makes every decision.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ONNX_Runtime-EB5B2D)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_(training)-EE4C2C?logo=pytorch&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-3.8_Flash-1F5EFF?logo=googlegemini&logoColor=white)
![React](https://img.shields.io/badge/React_19-TypeScript-3178C6?logo=typescript&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-Atlas-47A248?logo=mongodb&logoColor=white)
![Tests](https://img.shields.io/badge/tests-51_pytest_·_10_vitest_·_2_e2e-brightgreen)

**🌐 [Live demo](https://ai-clinic-v2.onrender.com/) · 🎬 [Demo video](https://github.com/Shoaib1M/AI-Clinic-v2/blob/main/docs/demo/ai-clinic-v2-demo.mp4) · 📖 [How it works](#-how-it-works) · 📊 [What I measured](#-what-i-measured) · 🚀 [Run it locally](#-run-it-locally)**

<img src="docs/screenshots/dr_case_top.png" alt="Doctor's case view: a rule-based emergency banner, a pre-visit note written by Gemini in which every claim carries a citation chip, and the calibrated differential with a chart of how the belief sharpened question by question" width="860">

</div>

> [!WARNING]
> **Research and teaching project, not a medical device.** The model is trained on DDXPlus, a
> synthetic dataset, and is not clinically validated. Do not enter real patient data.

---

## Why I built this

Clinic intake forms ask everything, in the same order, for everyone. Symptom-checker apps go the
other way: a model guesses a diagnosis and says it with the same confidence whether it is right or
not. Neither helps the doctor who has fifteen minutes with the patient.

I wanted an intake that behaves like a good triage nurse:

1. **Listen first.** The patient types the problem in their own words; Gemini turns that into
   structured symptoms from a closed list.
2. **Ask the most useful next question**, one at a time — the one that is expected to reduce
   uncertainty about the diagnosis the most (expected information gain), over a model trained on
   **1.3 million** DDXPlus patients.
3. **Know when to stop**: when the calibrated probability is high enough, when no remaining
   question would help, or immediately when a **red flag** appears. Urgency is decided by fixed,
   auditable rules — never by the LLM.
4. **Hand over, don't decide.** The doctor gets a triaged queue, a note where every sentence cites
   what the patient said, and a copilot that answers by calling tools over the real model. The
   doctor records the diagnosis and writes the prescription.

> 💡 **v2** is a rebuild of [AI-CLINIC v1](https://github.com/Shoaib1M/AI-CLINIC), which predicted one
> of 10 conditions from a 1,000-row CSV with a random forest. v2 replaces the AI end to end and
> hardens the clinic app. [What changed →](#-whats-new-in-v2)

---

## ✨ Highlights

| | |
|---|---|
| 🧠 **Asks, doesn't guess** | Each question is chosen by expected information gain over the current belief. **2.7 questions** on average reach **98.7%** top-1 on held-out patients; 20 random questions reach 74%. |
| 🧪 **Seven models, one protocol** | Naive Bayes, logistic regression, random forest (v1), XGBoost, LightGBM, a residual MLP and a set transformer — trained on simulated partial interviews on an RTX 4050 and judged **inside the agent loop**, not just as classifiers. |
| 🎯 **Calibrated, so stopping means something** | Temperature-scaled probabilities (ECE **0.007**). The stopping rule and the urgency rule both read probabilities directly, so they have to be honest. |
| 🚨 **Rules decide urgency** | Thirteen deterministic red-flag rules plus a probability-mass rule on severity-1/2 conditions. **0.4%** of urgent patients missed. Emergencies end the interview and jump the queue. |
| 🧾 **An LLM that can't invent** | Gemini chooses symptoms only from a closed list; its note loses any citation that doesn't exist, any condition the model didn't rank and any percentage; the copilot gets numbers only from tools. |
| 🏥 **A real clinic around it** | Calendar with clash detection, QR intake links, a status machine, RxNorm drug names, an openFDA allergy check, PDF prescriptions, live model-vs-doctor agreement, an audit log, Ctrl+K and dark mode. |
| ✅ **Tested end to end** | 51 pytest (ML maths, agent, triage, LLM guardrails, API, PDF) · 10 Vitest · Playwright booking → phone intake → doctor review · CI on every push. |

---

## 📸 Screenshots

| Patient: one question at a time | Patient: details only after a "yes" | Patient: done, no predictions shown |
|---|---|---|
| <img src="docs/screenshots/p_q0.png" alt="Yes/no question on a phone" width="260"> | <img src="docs/screenshots/p_detail.png" alt="Pain detail card on a phone" width="260"> | <img src="docs/screenshots/p_thanks.png" alt="Thank-you screen" width="260"> |

| Triage queue — emergencies first | Calendar — week view per doctor |
|---|---|
| ![Triage queue](docs/screenshots/dr_queue.png) | ![Calendar](docs/screenshots/fd_calendar.png) |
| **Calibrated differential and how the belief sharpened** | **The interview, with the information gain of each question** |
| ![Differential](docs/screenshots/dr_differential.png) | ![Transcript](docs/screenshots/dr_transcript.png) |
| **Copilot answering with tool calls** | **Prescribing: openFDA label with an allergy alert** |
| ![Copilot](docs/screenshots/dr_copilot.png) | ![Allergy alert](docs/screenshots/dr_rx_label.png) |
| **Live agreement with doctors' diagnoses** | **Dark mode** |
| ![Insights](docs/screenshots/dr_insights.png) | ![Dark mode](docs/screenshots/dr_queue_dark.png) |

---

## 🧭 How it works

### 1. Architecture

Two services and a database. The model runs inside the API through ONNX Runtime — no PyTorch or
XGBoost on the server. Gemini is optional: without it the app falls back to a keyword parser and a
template note.

```mermaid
flowchart LR
    subgraph Client["🖥️ frontend/ — React 19 + TypeScript"]
        FD["Front desk<br/>today · calendar · booking"]
        PT["Patient<br/>/intake/:token (no account)"]
        DR["Doctor<br/>queue · case · copilot · Rx"]
    end
    subgraph API["⚙️ backend/ — FastAPI"]
        R["Routers + Pydantic validation<br/>cookie session + CSRF"]
        IS["Intake service"]
        AG["IntakeAgent<br/>information gain · stopping"]
        TR["Triage<br/>deterministic rules"]
        ONNX["XGBoost → ONNX Runtime<br/>temperature-calibrated"]
        LLM["LLM layer<br/>parser · note · copilot"]
        DRUG["Drug reference"]
    end
    subgraph Ext["🌐 External"]
        M[("MongoDB Atlas<br/>ai_clinic_v2")]
        G["Gemini 3.8 Flash<br/>→ 3.5 Flash-Lite fallback"]
        RX["NLM RxNorm · openFDA"]
    end

    FD --> R
    PT --> R
    DR --> R
    R --> IS --> AG --> ONNX
    AG --> TR
    IS --> LLM --> G
    R --> DRUG --> RX
    R --> M
```

### 2. The life of one patient

```mermaid
sequenceDiagram
    autonumber
    actor F as Front desk
    actor P as Patient (phone)
    participant A as API
    participant AG as Intake agent
    participant G as Gemini
    actor D as Doctor

    F->>A: book visit (slot clash → 409)
    A-->>F: intake link + QR code
    P->>A: "Sharp chest pain since this morning, worse when I breathe in. No fever."
    A->>G: map text to symptom codes (closed list, JSON schema)
    G-->>A: chief = pain · + worse on deep breath · − fever
    loop until confident, out of budget or red flag
        A->>AG: current answers
        AG-->>A: next question (highest expected information gain)
        A-->>P: one question card
        P->>A: answer
    end
    AG-->>A: calibrated differential + triage level
    A->>G: write a pre-visit note from id-tagged facts (background)
    A-->>P: "Thank you" — no predictions shown
    D->>A: open the case from the triage queue
    D->>A: ask the copilot · record diagnosis · prescribe
```

### 3. One turn of the agent

```mermaid
flowchart TD
    S["Answers so far<br/>positives + asked/denied + age, sex"] --> E["Encode: 903 features<br/>+ 212 'asked' bits + 4 demographics"]
    E --> M["XGBoost (ONNX) → logits<br/>÷ temperature 0.69 → p(condition)"]
    M --> T{"Triage rules"}
    T -->|"red flag: lost consciousness,<br/>chest pain at rest, stridor…"| X1["🚨 stop — emergency"]
    T --> C{"top-1 ≥ 0.85<br/>after ≥ 3 questions?"}
    C -->|yes| X2["✅ stop — confident"]
    C -->|no| B{"20 questions asked?"}
    B -->|yes| X3["stop — budget"]
    B -->|no| D{"Pending detail card?<br/>(a 'yes' to pain/skin/swelling)"}
    D -->|yes| Q1["ask: where, what kind, how strong"]
    D -->|no| G["Score every unasked question:<br/>EIG = H(p) − E[H(p | answer)]"]
    G --> N{"best EIG ≥ 0.01 nats?"}
    N -->|no| X4["stop — nothing informative left"]
    N -->|yes| Q2["ask the highest-EIG question"]

    style X1 fill:#fef2f2,stroke:#dc2626
    style X2 fill:#f0fdf4,stroke:#16a34a
    style G fill:#eff6ff,stroke:#2563eb
```

**Why one-step Bayesian look-ahead instead of reinforcement learning?** It needs no training, it is
explainable ("asked because it best separates pericarditis from GERD"), and it is fast: information
gain for all 209 candidate questions is one vectorised update over a likelihood table
`L[g, d] = P(question g is answered yes | condition d)`, so a turn takes under a millisecond on one
CPU thread. The classifier — which sees every answer jointly — is re-run only on the real answer.

### 4. One model for every stage of the interview

A model trained on complete records has never seen "cough = yes, fever = not asked yet". So every
training batch is a **simulated partial interview**, re-sampled on the GPU each time:

```mermaid
flowchart LR
    P["A DDXPlus patient<br/>(all answers known)"] --> CC["chief complaint<br/>always revealed"]
    P --> POS["each positive question<br/>revealed with prob. u"]
    P --> NEG["each negative question<br/>revealed with prob. v ≤ 0.25"]
    P --> DET["detail cards follow their parent:<br/>'no pain' ⇒ no pain location"]
    P --> FULL["15% of rows:<br/>everything revealed"]
    CC & POS & NEG & DET & FULL --> X["features × asked-mask<br/>+ asked bits"]
```

The asked bits are what let the model tell **denied** from **unknown**. The same model scores
99.8% with every answer known and works after zero, three or thirty questions.

### 5. Urgency: rules, not the LLM

| Rule type | Examples | Level |
|---|---|---|
| Red flags in the answers | lost consciousness · vomiting blood · chest pain at rest · stridor · one-sided facial weakness · Ebola contact · breathing difficulty after an allergen · chest pain with sweating or jaw pain | 🚨 Emergency |
| Red flags in the answers | coughing up blood · black stools with dizziness · very irregular heartbeat with dizziness · weakness and numbness in both limbs | ⚠️ Urgent |
| Probability mass | ≥ 20% on severity-1 conditions → emergency · ≥ 35% on severity-1/2 → urgent | from the calibrated model |

An emergency red flag ends the interview immediately and puts the patient at the top of the
doctor's queue. The same rules run, vectorised, in the offline evaluation.

### 6. Grounded LLM output — enforced in code, not in the prompt

```mermaid
flowchart LR
    F["Intake facts F1…Fn (reported)<br/>N1…Nn (denied)<br/>K1…Kn (DDXPlus knowledge)<br/>+ model differential + triage"] --> G["Gemini<br/>JSON schema output"]
    G --> V{"Validator"}
    V -->|"cites an id that wasn't given"| D1["❌ citation removed"]
    V -->|"discusses a condition the model didn't rank"| D2["❌ dropped"]
    V -->|"states a percentage"| D3["❌ stripped — numbers come from the model"]
    V -->|ok| K["✅ shown with hoverable [F3] chips"]
    style D1 fill:#fef2f2,stroke:#dc2626
    style D2 fill:#fef2f2,stroke:#dc2626
    style D3 fill:#fef2f2,stroke:#dc2626
    style K fill:#f0fdf4,stroke:#16a34a
```

The **copilot** is a Gemini function-calling agent with six tools backed by the real system:
`get_case`, `explain_condition`, `compare_conditions` (which unasked questions separate two
conditions), `suggest_questions` (EIG ranking), `what_if` (re-score the differential with
hypothetical answers) and `patient_history`. The UI shows the tool trace under every answer.

**Availability:** `gemini-3.8-flash` → `gemini-3.5-flash-lite` on a 5xx or timeout, with a
two-minute circuit breaker per model → deterministic fallbacks. The note is written on a background
thread so the patient never waits for it.

### 7. Prescribing

The doctor writes every prescription; the AI never adds drugs. Medication names autocomplete from
**NLM RxNorm**; the **openFDA** label panel shows the boxed warning, contraindications and
interactions, and raises an **allergy alert** when the patient's recorded allergies match the drug,
its pharmacologic class, a known cross-reactive family (amoxicillin → penicillin) or the label's own
contraindications text. PDFs are generated server-side with the AI's pre-visit differential printed
separately and labelled as decision support.

---

## 📊 What I measured

Everything below is reproducible from `backend/training/` and the public DDXPlus release (1,025,602
train / 132,448 validation / 134,529 test patients). Full write-up: [docs/EVALUATION.md](docs/EVALUATION.md).

### Seven models — the best classifier was not the best agent

Static columns: 20,000 test patients. Agent columns: each model inside the same intake agent,
2,000 simulated interviews.

![Model comparison](docs/screenshots/model_table_full.png)

The **MLP** is the best classifier on its own (90.9% top-1 on partial interviews, lowest log-loss),
but **XGBoost is the best agent**: 98.7% top-1, 99.9% top-3, best calibration (ECE 0.005), 0.4%
urgent missed. The served model keeps its **first 100 of 293 boosting rounds** (13 MB instead of 46 MB),
so the API peaks at ~300 MB and fits a 512 MB free host; agent accuracy is unchanged within noise. The MLP is more confident, so it stops sooner and misses more. **Choosing the model
by end-to-end agent metrics instead of classifier accuracy** is the main methodological lesson of
the project. The random forest misses the fewest urgent cases only because it is badly calibrated —
it is rarely confident, so it asks 8 questions.

### The served agent on 10,000 held-out patients

Run on the exact artifact the API loads (`artifacts/model.onnx` + its temperature):

| Policy | Top-1 | Top-3 | Questions | Urgent missed | Over-triage |
|---|:-:|:-:|:-:|:-:|:-:|
| Chief complaint only | 38.3% | 60.9% | 0 | 28.9% | 18.4% |
| 20 random questions | 74.1% | 89.9% | 20 | 6.4% | 11.4% |
| Information gain, budget 20, no early stop | 99.4% | 99.9% | 4.2 | 0.3% | 5.5% |
| **Information gain + stop at 0.85 (deployed)** | **98.7%** | **99.8%** | **2.7** | **0.4%** | **4.9%** |
| Every answer known (upper bound) | 99.8% | 100% | all | — | — |

![Top-3 accuracy by number of questions: information gain reaches 99% within about five questions, random questions stay below 94% after thirty](docs/img/questions_vs_accuracy.png)

**How many questions before it is safe to stop?** On DDXPlus, raising the threshold from 0.85 to
0.95 costs 0.4 extra questions and removes about 40% of the remaining top-1 errors — stopping on a
calibrated confidence is cheap. Synthetic patients answer perfectly, so real patients will need more.

### Bugs I found by testing the real thing, not by error messages

| Symptom | Cause | Fix |
|---|---|---|
| ~2 questions gave 98% accuracy — too good | The chief complaint revealed its follow-up details (pain location, character) for free | Split follow-ups into **detail cards** that must be asked and count as questions; the "complaint only" baseline fell from 76% to 60% top-3 |
| Every model trained after that change started from the wrong complaint | Stored chief-complaint indices shifted when detail groups were inserted | Store indices against a stable list of parent questions; retrained all seven models |
| The agent was 99.5% sure of **tuberculosis** from "cough, fever, short of breath" with nothing asked | Out-of-distribution overconfidence in a state the model rarely saw | **At least 3 questions** before a confident stop (red flags still stop at once) — mirrored in the evaluation |
| "Sharp pain in my chest" became *widespread muscle pain* | Gemini picked the wrong code from the closed list | Prompt rule for localised pain + a live test of three complaint types |
| A penicillin allergy didn't flag **amoxicillin** | That FDA label lists no pharmacologic class | Cross-reactive family map + a scan of the label's contraindications text, with tests |
| The copilot took 60 s, then failed | `gemini-3.8-flash` returned 503 "high demand"; every tool round retried it | Fallback to Flash-Lite + a circuit breaker that skips a failing model for 2 minutes |
| The case page went blank in Chromium | `useEffect(() => el.scrollIntoView())` returned a Promise in this Chromium build, which React treated as a cleanup | Effects never return values |
| The transformer evaluation crashed the GPU | Attention over 212 tokens × 8,192 patients needed 11 GB on a 6 GB card | Batch size 1,024 for that architecture |
| Changing `DEMO_*_PASSWORD` in `.env` didn't change logins | Passwords are stored as bcrypt hashes at seed time | `app.cli seed` now re-syncs demo passwords from `.env` |

---

## 🛠️ Tech stack

| Layer | Technology |
|---|---|
| **Intake model** | XGBoost (CUDA) → ONNX (onnxmltools) → ONNX Runtime · temperature scaling |
| **Model comparison** | PyTorch 2.6 CUDA (residual MLP, set transformer, logistic regression) · LightGBM · scikit-learn random forest |
| **Agent** | NumPy: vectorised expected information gain, stopping rules, deterministic triage |
| **LLM** | Gemini 3.8 Flash / 3.5 Flash-Lite via `google-genai` — JSON-schema output, function calling, fallback + circuit breaker |
| **Backend** | Python 3.12 · FastAPI · Pydantic v2 · PyMongo · bcrypt · PyJWT · ReportLab · httpx |
| **Frontend** | React 19 · TypeScript 7 · Vite 8 · TanStack Query · React Router · hand-written CSS (Inter / Inter Tight) · qrcode.react |
| **Database** | MongoDB Atlas (JSON-schema validators, indexes, atomic counters) · `mongomock://` for tests and offline demos |
| **External data** | DDXPlus (CC-BY 4.0) · NLM RxNorm · openFDA drug labels |
| **Quality** | pytest · Vitest + Testing Library · Playwright · Ruff · GitHub Actions · Docker Compose |
| **Demo video** | Playwright captures of the running app · Hyperframes (HTML + GSAP) · ffmpeg |

---

## 🚀 Run it locally

**Requirements:** Python 3.11–3.12 with [uv](https://docs.astral.sh/uv/), Node.js 22+, and
(optionally) a MongoDB Atlas cluster and a Gemini API key. The trained model is committed, so no
training or GPU is needed to run the app.

> 🌐 **Try it without installing anything:** [ai-clinic-v2.onrender.com](https://ai-clinic-v2.onrender.com/) — the
> demo accounts are listed on the sign-in page. It runs on a free instance that sleeps when idle, so the
> first visit can take about a minute.

### 1. Install

```powershell
git clone https://github.com/Shoaib1M/AI-Clinic-v2.git
cd AI-Clinic-v2
copy .env.example .env            # then edit .env (step 3)

cd backend;  uv sync              # API
cd ..\frontend; npm install       # website
```

<details>
<summary>macOS / Linux</summary>

```bash
git clone https://github.com/Shoaib1M/AI-Clinic-v2.git && cd AI-Clinic-v2 && cp .env.example .env
cd backend && uv sync && cd ../frontend && npm install
```
</details>

### 2. Start — two terminals

```powershell
cd backend;  uv run uvicorn app.main:app --reload    # API  → http://127.0.0.1:8000/docs
cd frontend; npm run dev                              # web  → http://localhost:5173
```

Open **http://localhost:5173** and sign in as **`dr.mehta`** (doctor) or **`frontdesk`**
(front desk) with the passwords set in `.env`; the sign-in page lists the demo accounts. Try:
book a visit as the front desk → open the intake link → answer as the patient → open the case from
the doctor's triage queue.

### 3. Configuration (`.env`)

| Variable | What it does | Get it |
|---|---|---|
| `MONGODB_URI` | Your database. `mongomock://` = in-memory demo that seeds itself at startup (resets on restart) | MongoDB Atlas → Connect → Drivers. URL-encode special characters in the password (`@` → `%40`) |
| `MONGODB_DB` | Database name (default `ai_clinic_v2`) | — |
| `GEMINI_API_KEY` | Complaint parsing, notes, copilot. Empty = keyword parser + template note, copilot off | Free at [aistudio.google.com](https://aistudio.google.com) |
| `JWT_SECRET` | Session signing key, 32+ characters | `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `DEMO_DOCTOR_PASSWORD` · `DEMO_FRONTDESK_PASSWORD` | Passwords for `dr.mehta`/`dr.rao` and `frontdesk` | Your choice; re-run the seed after changing them |

With a real MongoDB, create the demo clinic once — 3 staff, 24 fictional patients, three weeks of
past visits run through the real agent, and today's queue. Re-run it after changing demo passwords:

```powershell
cd backend; uv run python -m app.cli seed          # add --reset to rebuild everything
```

**Docker:** `docker compose up --build` → http://localhost:8080 (MongoDB + API + nginx-served SPA).

### 4. Test

```powershell
cd backend;  uv run pytest -q         # 51 tests, offline (in-memory MongoDB, fake Gemini)
cd frontend; npm test                 # 10 tests
cd frontend; npx playwright test      # full stack: booking → phone intake → doctor review
```

### 5. Retrain (optional, needs a GPU or Colab)

```powershell
cd backend; uv sync --group training                     # PyTorch CUDA, XGBoost, LightGBM, …
# put the DDXPlus release (figshare, CC-BY 4.0) in data/raw/ and unzip it, then:
uv run python -m training.prepare_data                   # 1.3M patients → arrays
uv run python -m training.train_trees --model xgb         # ~8 min on an RTX 4050
uv run python -m training.compare                        # the 7-model table
uv run python -m training.export --run xgb               # → artifacts/model.onnx
uv run python -m training.evaluate_agent --run served --n 10000 --write
```

No local GPU? [`backend/training/colab_train.ipynb`](backend/training/colab_train.ipynb) runs the
same pipeline on Google Colab.

---

## 🔌 API

Interactive docs at **http://127.0.0.1:8000/docs**; full reference in [docs/API.md](docs/API.md).
The patient side needs no account — the token in the link is the credential:

```jsonc
// POST /api/intake/{token}/start        { "text": "Sharp pain in my chest since this morning…" }
// POST /api/intake/{token}/answer       { "group": "E_53~detail", "values": { "E_56": 7, "E_55": ["V_29"] } }
{
  "status": "in_progress",
  "first_name": "Kavya",
  "questions_answered": 1,
  "question": {
    "group": "E_3", "kind": "yes_no", "is_history": true,
    "prompt": "Have you ever had a pericarditis?"
  }
  // never: conditions, probabilities or urgency
}
```

The doctor's view of the same appointment (`GET /api/appointments/{id}`, abridged):

```jsonc
"intake": {
  "result": {
    "differential": [ { "condition": "Pericarditis", "icd10": "I30", "severity": 4, "probability": 0.9945 }, … ],
    "triage": { "level": "routine", "flags": [], "urgent_probability": 0.004,
                "reason": "No red flags and low probability of urgent conditions" },
    "stop_reason": "confident", "questions": 3, "model": "xgb"
  },
  "transcript": [ { "prompt": "Have you ever had a pericarditis?", "answer_text": "Ever had a pericarditis", "eig": /* expected information gain, nats */ }, … ],
  "summary": { "source": "gemini-3.5-flash-lite", "note": { "history": "… sharp chest pain [F1] worse on deep breathing [F2] …" } }
}
```

---

## 🗂️ Project structure

```
AI-Clinic-v2/
├── backend/                     FastAPI
│   ├── app/
│   │   ├── ml/
│   │   │   ├── kb.py                 DDXPlus knowledge base, question groups, feature encoding
│   │   │   ├── agent.py              expected information gain, stopping rules
│   │   │   ├── triage.py             deterministic red-flag + risk rules
│   │   │   ├── questions.py          question cards for the UI, answer validation
│   │   │   └── runtime.py            ONNX model + lookup tables, loaded once
│   │   ├── llm/
│   │   │   ├── gemini.py             client, fallback chain, circuit breaker
│   │   │   ├── complaint.py          free text → closed-list symptom codes
│   │   │   ├── summary.py            cited note + code-enforced grounding
│   │   │   └── copilot.py            function-calling agent and its 6 tools
│   │   ├── services/                 intake sessions, appointments, drugs, PDF, audit
│   │   ├── routers/                  auth, patients, appointments, intake, prescriptions, insights
│   │   ├── security.py               bcrypt, JWT cookie, CSRF, rate limiting
│   │   └── cli.py                    seed / create-user
│   ├── training/                     prepare · train_torch · train_trees · compare · export · evaluate_agent
│   ├── artifacts/                    model.onnx, likelihood table, metadata, evaluation
│   └── tests/                        51 tests
├── frontend/                    React 19 + TypeScript
│   ├── src/pages/                    Public · Intake · Clinic · Calendar · AppointmentDetail · Insights
│   ├── src/components/               Shell (sidebar, Ctrl+K palette), UI primitives
│   └── e2e/                          Playwright
├── docs/                        ARCHITECTURE · EVALUATION · API · screenshots · demo video
└── docker-compose.yml · .github/workflows/ci.yml
```

---

## 🧱 Principles I didn't compromise on

- **The doctor decides.** The AI ranks and explains; diagnoses and prescriptions are always written by a person.
- **Urgency is never the LLM's call.** Fixed, testable rules — the same code in the app and in the evaluation.
- **Patients never see predictions.** Only questions, then a thank-you screen.
- **Numbers come from the model, words from the LLM.** Percentages written by the LLM are stripped; conditions it invents are dropped.
- **Measure the system you ship.** The evaluation runs the exported ONNX file through the agent's own code.
- **Report what didn't work.** The leak that made early results look too good is in the table above, not hidden.
- **Privacy by default.** Logs never contain bodies or query strings; the audit log never stores symptoms.

---

## ⚠️ Known limitations

- **Synthetic patients.** DDXPlus answers are complete and consistent; real patients are vaguer and will need more questions.
- **Narrow coverage.** 49 conditions, mostly respiratory and cardiac, with no "healthy" or out-of-scope class.
- **Severity comes from the dataset's labels**, not a validated triage standard.
- **One-step look-ahead.** The question policy is greedy; it can't plan two questions ahead.
- **Single clinic, single API instance** (in-process rate limiting).
- **Not compliant with health-data regulations** (HIPAA, GDPR, DPDP).

## 🗺️ What's next

- An explicit "none of these / refer" class learned from out-of-scope cases.
- Noisy-patient simulation (wrong and skipped answers) to measure robustness, not just accuracy.
- Comparing against DDXPlus's reinforcement-learning baselines (AARLC, BASD) under the same protocol.
- Multilingual intake (Gemini parsing in the patient's language, questions translated).
- A hosted demo.

---

## 🆕 What's new in v2

| | v1 | v2 |
|---|---|---|
| Data | 1,000 synthetic rows, 10 conditions | DDXPlus: 1.3M patients, 49 conditions, 223 evidences |
| Model | Random forest on a full symptom list | 7 models compared; XGBoost served via ONNX, temperature-calibrated |
| Intake | Front desk types symptoms | Patient self-intake on a phone; adaptive questions; stopping rule |
| Safety | — | Deterministic red-flag + risk triage; min-questions guard; "uncertain" output |
| LLM | — | Gemini parser, cited note, tool-using copilot — all guard-railed in code |
| Backend | Flask, JWT in localStorage | FastAPI, HttpOnly cookie + CSRF, rate limiting, JSON-schema validators |
| Clinic | Book, predict, prescribe | Calendar + clash detection, QR intake, triage queue, RxNorm/openFDA, live agreement, audit log, Ctrl+K, dark mode |
| Tests | 80 pytest + 19 vitest | 51 pytest + 10 vitest + Playwright E2E, CI, Docker |

---

<div align="center">

Built by **Shoaib Munavary** · DDXPlus by Fansi Tchango et al. (NeurIPS 2022, CC-BY 4.0)

If you find a case it handles badly, I'd like to hear about it — that's how every rule above was added.

</div>
