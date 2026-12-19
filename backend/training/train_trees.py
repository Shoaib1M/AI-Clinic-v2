"""Tree-based baselines on the same simulated partial interviews.

    python -m training.train_trees --model rf        # v1's algorithm, the baseline to beat
    python -m training.train_trees --model xgb       # gradient boosting on the GPU
    python -m training.train_trees --model lgbm

Trees cannot re-sample masks per batch, so each training row gets one fixed simulated
interview. Rows are subsampled to keep CPU training times reasonable.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np

from training.common import RUNS, build_inputs, load_kb, load_split, metrics, regime_asked, sample_asked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rf", "xgb", "lgbm"], required=True)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=30_000)
    args = ap.parse_args()
    limit = args.train_limit or {"rf": 150_000, "xgb": 400_000, "lgbm": 300_000}[args.model]

    kb = load_kb()
    tr = load_split(kb, "train", limit, seed=1)
    va = load_split(kb, "validate", args.val_limit)
    rng = np.random.default_rng(7)
    Xtr = build_inputs(kb, tr, sample_asked(tr.pos_groups, tr.initial, rng, detail_pairs=kb.detail_pairs))
    print(f"{args.model}: training on {len(tr):,} simulated interviews")
    t0 = time.time()

    if args.model == "rf":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42)
        model.fit(Xtr, tr.y)
        predict = model.predict_proba
    elif args.model == "xgb":
        import xgboost as xgb

        Xva = build_inputs(kb, va, regime_asked(va, "partial"))
        model = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.1, subsample=0.8,
                                  colsample_bytree=0.6, tree_method="hist", device="cuda",
                                  early_stopping_rounds=30, eval_metric="mlogloss")
        model.fit(Xtr, tr.y, eval_set=[(Xva, va.y)], verbose=50)
        predict = model.predict_proba
    else:
        import lightgbm as lgb

        Xva = build_inputs(kb, va, regime_asked(va, "partial"))
        model = lgb.LGBMClassifier(n_estimators=800, num_leaves=63, learning_rate=0.08, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.6, verbose=-1)
        model.fit(Xtr, tr.y, eval_set=[(Xva, va.y)], callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)])
        predict = model.predict_proba

    train_s = time.time() - t0
    val = {}
    for r in ("partial", "initial", "full"):
        p = predict(build_inputs(kb, va, regime_asked(va, r)))
        full = np.zeros((len(p), kb.n_classes))
        full[:, model.classes_] = p
        val[r] = {"raw": metrics(full, va.y)}
    print(f"trained in {train_s:.0f}s")
    print(json.dumps(val, indent=1))
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / f"{args.model}.pkl", "wb") as fh:
        pickle.dump({"model": model, "val": val, "train_seconds": train_s, "rows": len(tr)}, fh)


if __name__ == "__main__":
    main()
