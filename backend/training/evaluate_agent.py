"""Simulated-interview evaluation of the intake agent.

Each test patient is interviewed by the agent; the patient record acts as the oracle that
answers questions. Interviews run in batches, with the same maths as the live agent
(``IntakeAgent.expected_gains_batch``, ``Triage``).

    python -m training.evaluate_agent --run mlp --n 5000
    python -m training.evaluate_agent --run mlp --n 10000 --write   # writes artifacts/evaluation.json + plots

Policies compared
    initial_only      chief complaint + age/sex, no questions (the number to beat)
    random@k          k random questions
    eig@k             k questions chosen by expected information gain, no early stop
    eig_stop@tau      EIG questions, stop when calibrated top-1 >= tau (budget 30)
    full_evidence     every answer known (upper bound, classic DDXPlus setting)
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from app.ml.agent import IntakeAgent, entropy
from app.ml.kb import KnowledgeBase
from app.ml.triage import Triage
from training.common import (
    ARTIFACTS,
    DOCS,
    RUNS,
    Split,
    build_inputs,
    ece,
    load_kb,
    load_split,
    topk_accuracy,
)


# ---------------------------------------------------------------------------- predictors
def naive_bayes_predictor(kb: KnowledgeBase, L: np.ndarray, prior: np.ndarray):
    """No learned model: log P(d) + sum over asked groups of log P(answer | d) from the likelihood table.
    Same question policy, so the gap to the trained model isolates what the classifier adds."""
    logL, log1mL, logp = np.log(np.clip(L, 1e-4, 1)), np.log(np.clip(1 - L, 1e-4, 1)), np.log(prior)
    onehot = np.zeros((kb.n_features, kb.n_groups), dtype=np.float32)
    onehot[np.arange(kb.n_features), kb.feature_group] = 1

    def predict(x: np.ndarray) -> np.ndarray:
        asked = x[:, kb.n_features : kb.n_features + kb.n_groups] > 0.5
        pos = ((x[:, : kb.n_features] > 0).astype(np.float32) @ onehot) > 0
        return logp + (asked & pos).astype(np.float32) @ logL + (asked & ~pos).astype(np.float32) @ log1mL

    return predict


def load_predictor(kb: KnowledgeBase, run: str):
    """Returns (predict_logits(x) -> logits, temperature)."""
    if run == "served":  # the exact artifact the API loads: artifacts/model.onnx + its calibration
        from app.ml.runtime import OnnxPredictor

        meta = json.loads((ARTIFACTS / "model_meta.json").read_text(encoding="utf-8"))
        onnx = OnnxPredictor(ARTIFACTS / "model.onnx", meta.get("output", "logits"))

        def predict_served(x: np.ndarray) -> np.ndarray:
            return np.concatenate([onnx(x[s : s + 4096]) for s in range(0, len(x), 4096)]) if len(x) else \
                np.zeros((0, kb.n_classes))

        return predict_served, meta["temperature"]
    if run == "naive_bayes":
        tr = load_split(kb, "train", 300_000, seed=3)
        prior = np.bincount(tr.y, minlength=kb.n_classes) / len(tr.y)
        return naive_bayes_predictor(kb, likelihood_table(kb, tr), prior), 1.0
    pt, pkl = RUNS / f"{run}.pt", RUNS / f"{run}.pkl"
    if pt.exists():
        import torch

        from training.train_torch import make_model

        ckpt = torch.load(pt, map_location="cpu", weights_only=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = make_model(ckpt["arch"], kb)
        model.load_state_dict(ckpt["state"])
        model.to(device).eval()

        @torch.no_grad()
        def predict(x: np.ndarray) -> np.ndarray:
            out = []
            bs = 1024 if ckpt["arch"] == "transformer" else 8192  # attention over ~214 tokens is memory-hungry
            for s in range(0, len(x), bs):
                out.append(model(torch.as_tensor(x[s : s + bs], device=device)).float().cpu().numpy())
            return np.concatenate(out) if out else np.zeros((0, kb.n_classes))

        return predict, ckpt["temperature"]
    if pkl.exists():
        model = pickle.loads(pkl.read_bytes())["model"]

        def predict(x: np.ndarray) -> np.ndarray:
            p = np.full((len(x), kb.n_classes), 1e-6)
            if len(x):
                p[:, model.classes_] = np.clip(model.predict_proba(x), 1e-6, 1)
            return np.log(p)

        return predict, 1.0
    raise FileNotFoundError(run)


def likelihood_table(kb: KnowledgeBase, train: Split) -> np.ndarray:
    """L[g, d] = P(group g positive | condition d), Laplace-smoothed."""
    L = np.zeros((kb.n_groups, kb.n_classes))
    counts = np.bincount(train.y, minlength=kb.n_classes)
    for d in range(kb.n_classes):
        L[:, d] = (train.pos_groups[train.y == d].sum(0) + 1) / (counts[d] + 2)
    return L


# ---------------------------------------------------------------------------- simulation
def simulate(agent: IntakeAgent, kb: KnowledgeBase, split: Split, selector: str, budget: int,
             stop_conf: float | None, rng: np.random.Generator, chunk: int = 1000) -> dict:
    n = len(split)
    asked = np.zeros((n, kb.n_groups), dtype=bool)
    asked[np.arange(n), split.initial] = True
    done = np.zeros(n, dtype=bool)
    n_q = np.zeros(n, dtype=np.int32)
    final = np.zeros((n, kb.n_classes))
    reasons = np.full(n, "", dtype=object)
    trace_top3 = []  # mean top-3 accuracy after each question (for the curve)
    par, det = kb.detail_pairs
    askable = kb.askable_mask

    for _ in range(budget + 1):
        act = np.where(~done)[0]
        if len(act) == 0:
            break
        # a "no" to a parent makes its detail card known-absent (free, not a question)
        neg_parent = asked[:, par] & ~split.pos_groups[:, par]
        asked[:, det] |= neg_parent
        x = build_inputs(kb, split, asked[act], act)
        probs = agent.posterior_batch(x)
        final[act] = probs
        trace_top3.append(topk_accuracy(final, split.y, 3))

        stop = n_q[act] >= budget
        reasons_now = np.where(stop, "budget", "")
        if stop_conf is not None:
            conf = (probs.max(1) >= stop_conf) & (n_q[act] >= agent.config.min_questions)
            reasons_now = np.where(conf & ~stop, "confident", reasons_now)
            stop |= conf
        # pick the next question for rows that continue
        cont = np.where(~stop)[0]
        nxt = np.full(len(act), -1)
        for s in range(0, len(cont), chunk):
            rows = cont[s : s + chunk]
            if selector == "eig":
                g = agent.expected_gains_batch(probs[rows], asked[act[rows]])
                best = g.argmax(1)
                no_gain = g[np.arange(len(rows)), best] < agent.config.min_gain
                stop[rows[no_gain]] = True
                reasons_now[rows[no_gain]] = "no_gain"
                nxt[rows] = best
            else:  # random unasked question
                r = rng.random((len(rows), kb.n_groups))
                r[asked[act[rows]]] = -1
                r[:, ~askable] = -1
                nxt[rows] = r.argmax(1)
        # a "yes" to a parent forces its detail card next (counts as a question)
        a_rows = asked[act]
        pending = a_rows[:, par] & split.pos_groups[act][:, par] & ~a_rows[:, det]
        has_pending = pending.any(1) & ~stop
        if has_pending.any():
            nxt[has_pending] = det[pending[has_pending].argmax(1)]
            reasons_now[has_pending & (reasons_now == "no_gain")] = ""
            stop[has_pending] = False
        newly = act[stop]
        done[newly] = True
        reasons[newly] = reasons_now[stop]
        go = act[~stop]
        asked[go, nxt[~stop]] = True
        n_q[go] += 1

    reasons[~done] = "budget"
    present = (split.X > 0) & asked[:, kb.feature_group]
    return {"probs": final, "questions": n_q, "asked": asked, "present": present, "reasons": reasons,
            "trace_top3": trace_top3}


def summarise(agent: IntakeAgent, kb: KnowledgeBase, split: Split, res: dict) -> dict:
    p, y = res["probs"], split.y
    tri: Triage = agent.triage
    urgent_true = np.array([kb.conditions[c].severity <= 2 for c in y])
    p_urg = p[:, tri.urgent_mask].sum(1)
    p_crit = p[:, tri.critical_mask].sum(1)
    level = np.zeros(len(y), dtype=np.int8)
    level = np.maximum(level, (p_urg >= tri.urgent_threshold).astype(np.int8))
    level = np.maximum(level, 2 * (p_crit >= tri.critical_threshold).astype(np.int8))
    level = np.maximum(level, tri.red_flag_levels_matrix(res["present"]))
    flagged = level >= 1
    refer = p.max(1) < agent.config.refer_below
    top1 = p.argmax(1) == y
    return {
        "top1": topk_accuracy(p, y, 1),
        "top3": topk_accuracy(p, y, 3),
        "top5": topk_accuracy(p, y, 5),
        "mean_questions": float(res["questions"].mean()),
        "median_questions": float(np.median(res["questions"])),
        "ece": ece(p, y),
        "mean_entropy": float(entropy(p).mean()),
        "urgent_recall": float(flagged[urgent_true].mean()),
        "missed_urgent_rate": float((~flagged[urgent_true]).mean()),
        "over_triage_rate": float(flagged[~urgent_true].mean()),
        "refer_rate": float(refer.mean()),
        "top1_when_not_referred": float(top1[~refer].mean()) if (~refer).any() else None,
        "stop_reasons": {k: int(v) for k, v in zip(*np.unique(res["reasons"], return_counts=True))},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mlp")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--split", default="test")
    ap.add_argument("--write", action="store_true", help="write artifacts/evaluation.json and docs plots")
    ap.add_argument("--quick", action="store_true", help="only the headline policies")
    args = ap.parse_args()

    kb = load_kb()
    train = load_split(kb, "train", 300_000, seed=3)
    L = likelihood_table(kb, train)
    del train
    split = load_split(kb, args.split, args.n, seed=11)
    predict, temperature = load_predictor(kb, args.run)
    agent = IntakeAgent(kb, predict, L, temperature)
    rng = np.random.default_rng(5)

    policies: list[tuple[str, str, int, float | None]] = [("initial_only", "eig", 0, None)]
    budgets = [5, 10, 15, 20, 30] if not args.quick else [10, 20]
    taus = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95] if not args.quick else [0.85]
    policies += [(f"random@{k}", "random", k, None) for k in budgets]
    policies += [(f"eig@{k}", "eig", k, None) for k in budgets]
    policies += [(f"eig_stop@{t}", "eig", 30, t) for t in taus]

    results, curves = {}, {}
    for name, sel, budget, tau in policies:
        t0 = time.time()
        res = simulate(agent, kb, split, sel, budget, tau, rng)
        results[name] = summarise(agent, kb, split, res)
        results[name]["seconds"] = round(time.time() - t0, 1)
        if tau is None and budget == max(budgets):
            curves[sel] = res["trace_top3"]
        r = results[name]
        print(f"{name:18s} top1 {r['top1']:.4f} top3 {r['top3']:.4f}  q {r['mean_questions']:5.1f}  "
              f"ece {r['ece']:.3f}  missed-urgent {r['missed_urgent_rate']:.3f}  over-triage "
              f"{r['over_triage_rate']:.3f}  ({r['seconds']}s)")

    # full evidence upper bound
    full = np.ones((len(split), kb.n_groups), dtype=bool)
    p_full = agent.posterior_batch(build_inputs(kb, split, full))
    res_full = {"probs": p_full, "questions": np.full(len(split), kb.n_groups - 1), "present": split.X > 0,
                "reasons": np.full(len(split), "full", dtype=object)}
    results["full_evidence"] = summarise(agent, kb, split, res_full)
    r = results["full_evidence"]
    print(f"{'full_evidence':18s} top1 {r['top1']:.4f} top3 {r['top3']:.4f}")

    meta_path = ARTIFACTS / "model_meta.json"
    run_name = json.loads(meta_path.read_text(encoding="utf-8"))["run"] if args.run == "served" else args.run
    out = {"run": run_name, "split": args.split, "patients": len(split), "temperature": temperature,
           "policies": results, "curves": curves}
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"agent_eval_{args.run}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if args.write:
        (ARTIFACTS / "evaluation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        plot(out, DOCS / "img")
    print(f"saved runs/agent_eval_{args.run}.json")


def plot(out: dict, outdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    ink, accent, muted = "#1d1d1b", "#b4432b", "#8a8780"

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=160)
    for key, color, label in (("eig", accent, "Information-gain agent"), ("random", muted, "Random questions")):
        if key in out["curves"]:
            c = out["curves"][key]
            ax.plot(range(len(c)), np.array(c) * 100, color=color, lw=2, label=label)
    ax.set_xlabel("Questions asked after the chief complaint")
    ax.set_ylabel("Top-3 accuracy (%)")
    ax.set_title("How fast does each policy find the condition?", loc="left", color=ink)
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#e6e2da")
    fig.tight_layout()
    fig.savefig(outdir / "questions_vs_accuracy.png")
    plt.close(fig)

    pol = out["policies"]
    taus = sorted((float(k.split("@")[1]), v) for k, v in pol.items() if k.startswith("eig_stop@"))
    if taus:
        fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=160)
        q = [v["mean_questions"] for _, v in taus]
        ax.plot(q, [v["top1"] * 100 for _, v in taus], "o-", color=accent, label="Top-1")
        ax.plot(q, [v["top3"] * 100 for _, v in taus], "s-", color=ink, label="Top-3")
        for (t, v), qq in zip(taus, q):
            ax.annotate(f"τ={t}", (qq, v["top1"] * 100), textcoords="offset points", xytext=(4, -12),
                        fontsize=8, color=muted)
        ax.set_xlabel("Mean questions before stopping")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Stopping rule: confidence threshold τ", loc="left", color=ink)
        ax.legend(frameon=False)
        ax.grid(axis="y", color="#e6e2da")
        fig.tight_layout()
        fig.savefig(outdir / "stopping_tradeoff.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
