# Evaluation

All numbers come from scripts in `backend/training/` and are reproducible from the public
DDXPlus release. Nothing here was measured on real patients.

## Data

[DDXPlus](https://arxiv.org/abs/2205.09148) (Fansi Tchango et al., NeurIPS 2022 Datasets and
Benchmarks, CC-BY 4.0): synthetic patients generated from a medical knowledge base, with
**1,025,602 train / 132,448 validation / 134,529 test** patients, **49 conditions** (each with a
severity 1–5) and **223 evidences** (binary, categorical and multi-choice; 903 model features).

Question groups: every yes/no evidence is one question. The three questions with follow-ups
(pain, skin lesions, swelling) are split into a yes/no question and a **detail card**
(location, character, intensity…) that is asked automatically after a "yes" and counts as a
question. An earlier version revealed the details together with the chief complaint, which made
the "chief complaint only" baseline look far better than it should; that was fixed before any of
the numbers below were produced.

## Model selection: seven models, one protocol

Every model sees the same input (features + an *asked* bit per question group + age/sex) and is
trained on **simulated partial interviews**: the chief complaint is always known, each positive
group is revealed with probability *u*, negatives with probability *v*, detail cards follow their
parent, and 15% of rows are fully revealed. Neural models get a fresh simulated interview every
batch on the GPU (RTX 4050); tree models get one fixed interview per row.

Test split (`python -m training.compare`): static metrics on 20,000 patients; the agent columns run
each model inside the intake agent on 2,000 simulated interviews (stop at τ = 0.85).

| Model | Full evidence top-1 | Complaint only top-3 | Partial top-1 | Partial NLL | ECE | Agent top-1 | Agent top-3 | Questions | Missed urgent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Naive Bayes (no learning) | 99.19% | 57.4% | 84.1% | 0.401 | 0.011 | 95.5% | 99.5% | 5.6 | 1.8% |
| Logistic regression | 99.59% | 59.9% | 89.4% | 0.319 | 0.009 | 96.0% | 98.7% | 3.7 | 3.1% |
| Random forest (v1's model) | 99.41% | 58.8% | 88.7% | 0.471 | 0.136 | 98.3% | 99.6% | 8.1 | 0.2% |
| **XGBoost (GPU) — served** | **99.71%** | 59.3% | 90.2% | 0.275 | **0.005** | **98.7%** | **99.9%** | 3.1 | 0.4% |
| LightGBM | 99.48% | 59.8% | 89.0% | 0.391 | 0.018 | 98.4% | 99.5% | 3.9 | 0.9% |
| Residual MLP (8M params) | 99.59% | 59.8% | **90.9%** | **0.251** | 0.009 | 97.6% | 99.7% | **2.3** | 1.5% |
| Set transformer (0.5M params) | 99.61% | 59.4% | 90.3% | 0.267 | 0.010 | 97.9% | 99.6% | 2.6 | 1.1% |

**Finding.** The MLP is the best classifier in isolation (highest partial-interview accuracy,
lowest NLL), but **XGBoost is the best agent**: highest agent accuracy, best calibration and few
missed urgent cases. The MLP's probabilities are sharper, so it stops sooner (2.3 questions) and
misses more. The model to serve is the one that is best *inside the loop it is used in*, so
XGBoost is exported to ONNX and served without XGBoost or PyTorch installed. Only its **first 100
of 293 boosting rounds** are kept (4,900 trees, 13 MB instead of 46 MB): building 14,357 trees in
memory briefly needed ~700 MB and crashed a 512 MB host, while 100 rounds peak at ~300 MB for the whole
API. On 2,000 simulated interviews the truncated model scored 98.1% vs 98.2% top-1 and 0.7% vs 0.6%
missed urgent (one patient) — within noise. Temperature 0.69 is re-fitted on validation for it.

The random forest misses the fewest urgent cases only because it is poorly calibrated: it is
rarely confident, so it asks 8 questions on average.

## The served agent (10,000 test patients)

`python -m training.evaluate_agent --run served --n 10000 --write` runs the exact artifact the API
loads (`backend/artifacts/model.onnx` + its temperature) through the same agent code
(`IntakeAgent.expected_gains_batch`, `Triage`) in batched simulation.

| Policy | Top-1 | Top-3 | Mean questions | ECE | Missed urgent | Over-triage |
| --- | --- | --- | --- | --- | --- | --- |
| Chief complaint only | 38.3% | 60.9% | 0 | 0.074 | 28.9% | 18.4% |
| 5 random questions | 62.4% | 82.0% | 5.0 | 0.045 | 9.8% | 15.7% |
| 20 random questions | 74.1% | 89.9% | 20.0 | 0.029 | 6.4% | 11.4% |
| Information gain, budget 5 | 95.4% | 98.0% | 2.9 | 0.011 | 1.5% | 5.7% |
| Information gain, budget 20 | 99.4% | 99.9% | 4.2 | 0.003 | 0.3% | 5.5% |
| **Information gain + stop at τ = 0.85 (deployed)** | **98.7%** | **99.8%** | **2.7** | **0.007** | **0.4%** | **4.9%** |
| Information gain + stop at τ = 0.95 | 99.2% | 99.8% | 3.1 | 0.003 | 0.2% | 5.1% |
| Full evidence (upper bound) | 99.8% | 100% | all | | | |

Question counts include detail cards. "Missed urgent" is the share of patients whose true
condition has DDXPlus severity 1–2 that the triage did not flag as urgent or emergency;
"over-triage" is the share of non-urgent patients flagged.

![Top-3 accuracy by questions asked](img/questions_vs_accuracy.png)

![Stopping threshold trade-off](img/stopping_tradeoff.png)

Both curves rise at question 1 because a "yes" to pain forces the pain detail card next under
either policy; after that, information gain reaches 99% top-3 within about 5 questions while 30
random questions stay below 94%.

## How many questions before it is safe to stop?

This is the research question the project is set up to answer. On DDXPlus:

* Stopping on confidence alone is cheap: τ = 0.85 → 0.95 costs 0.4 extra questions and removes about
  40% of the remaining top-1 errors.
* A minimum of 3 questions before a "confident" stop was added after a live test: the agent was
  99.5% sure of tuberculosis from "cough, fever, short of breath" with nothing asked, a state the
  classifier rarely saw in training. The floor costs little on DDXPlus and protects against exactly
  this out-of-distribution overconfidence.
* Rule-based red flags stop the interview immediately; together with the probability-mass rule
  they keep missed urgent cases at 0.4%.

The τ grid above was evaluated on the test split for reporting; the deployed τ = 0.85 was fixed
beforehand, not chosen from this table.

## Calibration

Temperature scaling on the validation set (partial-interview regime). For the served model,
ECE on the agent's final beliefs is 0.007: when it says 90%, it is right about 90% of the time.
That matters because the stopping rule and the urgency rule both read probabilities directly.

## Live monitoring

Doctors record a final diagnosis on every visit. `/app/insights` reports how often it was the AI's
top-1 and in its top-3, weekly, and which diagnoses the model misses most: the post-deployment
signal that offline tests cannot give.

## Related work and comparability

DDXPlus was introduced with interactive reinforcement-learning baselines (AARLC, BASD) that ask
one evidence per turn. This project differs in ways that make numbers **not directly comparable**:
a detail card answers several sub-questions in one turn, the stop rule is confidence-based rather
than learned, and the question policy is a one-step Bayesian look-ahead rather than a trained
policy. A fair comparison would re-run those baselines under this protocol.

## Limitations

* Synthetic data: DDXPlus patients answer consistently and completely; real patients do not.
* 49 conditions, mostly respiratory and cardiac; no "healthy" or out-of-scope class.
* The simulated patient is an oracle; patient-reported answers will be noisier, so the questions
  needed in practice will be higher.
* Severity labels come from the dataset's knowledge base, not clinical triage standards.
