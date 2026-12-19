"""Compare every trained model on the held-out test split.

    python -m training.compare --runs logreg rf xgb lgbm mlp transformer

For each model:
  * static regimes on 20,000 test patients: full evidence, chief complaint only, random partial
  * the model plugged into the intake agent: 2,000 simulated interviews (EIG + stop at 0.85)
  * inference latency for one patient on CPU (what the API pays per question)
Writes training/runs/comparison.json (copied into model_meta.json by the export step).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from app.ml.agent import IntakeAgent
from training.common import RUNS, build_inputs, load_kb, load_split, metrics, regime_asked, softmax
from training.evaluate_agent import likelihood_table, load_predictor, simulate, summarise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["naive_bayes", "logreg", "rf", "xgb", "lgbm", "mlp", "transformer"])
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--n-agent", type=int, default=2_000)
    args = ap.parse_args()

    kb = load_kb()
    train = load_split(kb, "train", 300_000, seed=3)
    L = likelihood_table(kb, train)
    del train
    test = load_split(kb, "test", args.n, seed=21)
    agent_split = load_split(kb, "test", args.n_agent, seed=11)
    inputs = {r: build_inputs(kb, test, regime_asked(test, r)) for r in ("full", "initial", "partial")}

    table = {}
    for run in args.runs:
        if run != "naive_bayes" and not ((RUNS / f"{run}.pt").exists() or (RUNS / f"{run}.pkl").exists()):
            print(f"skip {run}: not trained")
            continue
        predict, T = load_predictor(kb, run)
        row = {}
        for regime, x in inputs.items():
            row[regime] = metrics(softmax(predict(x), T), test.y)
        x1 = inputs["partial"][:1]
        predict(x1)
        t0 = time.perf_counter()
        for _ in range(50):
            predict(x1)
        row["latency_ms"] = (time.perf_counter() - t0) / 50 * 1000
        agent = IntakeAgent(kb, predict, L, T)
        res = simulate(agent, kb, agent_split, "eig", 30, 0.85, np.random.default_rng(0))
        row["agent"] = summarise(agent, kb, agent_split, res)
        table[run] = row
        a = row["agent"]
        print(f"{run:12s} full {row['full']['top1']:.4f}  initial top3 {row['initial']['top3']:.4f}  "
              f"partial top1 {row['partial']['top1']:.4f} nll {row['partial']['nll']:.3f} "
              f"ece {row['partial']['ece']:.3f} | agent top1 {a['top1']:.4f} top3 {a['top3']:.4f} "
              f"q {a['mean_questions']:.2f} missed-urgent {a['missed_urgent_rate']:.3f} | "
              f"{row['latency_ms']:.1f} ms")
    (RUNS / "comparison.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print("saved runs/comparison.json")


if __name__ == "__main__":
    main()
