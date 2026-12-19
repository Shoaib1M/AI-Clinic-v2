"""Shared helpers for training and evaluation: data loading and interview-state simulation.

A real intake never sees every answer. To train one model that works after 0, 5 or 30
questions we simulate partial interviews: the chief complaint is always known, each other
*positive* question group is revealed with probability u, and each *negative* group (asked,
answered "no") with probability v. A share of rows is fully revealed so that the model also
matches the classic full-evidence DDXPlus benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.ml.kb import KnowledgeBase

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "backend" / "artifacts"
RUNS = ROOT / "backend" / "training" / "runs"
DOCS = ROOT / "docs"


def load_kb() -> KnowledgeBase:
    global DETAIL_PAIRS
    kb = KnowledgeBase.from_files(ARTIFACTS / "release_evidences.json", ARTIFACTS / "release_conditions.json")
    DETAIL_PAIRS = kb.detail_pairs
    return kb


DETAIL_PAIRS: tuple[np.ndarray, np.ndarray] | None = None


@dataclass
class Split:
    X: np.ndarray  # uint8 (N, F), value x10
    y: np.ndarray
    age: np.ndarray
    male: np.ndarray
    initial: np.ndarray
    pos_groups: np.ndarray  # bool (N, G)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, idx: np.ndarray) -> Split:
        return Split(self.X[idx], self.y[idx], self.age[idx], self.male[idx], self.initial[idx],
                     self.pos_groups[idx])

    def demographics(self) -> np.ndarray:
        age = self.age.astype(np.float32)
        return np.stack([age / 100.0, age < 5, age >= 65, self.male.astype(bool)], 1).astype(np.float32)


def load_split(kb: KnowledgeBase, name: str, limit: int | None = None, seed: int = 0) -> Split:
    d = np.load(PROCESSED / f"{name}.npz")
    X, y, age, male, initial = d["X"], d["y"].astype(np.int64), d["age"], d["male"], d["initial"].astype(np.int64)
    # stored as an index into kb.parent_groups (stable when detail groups are added); map to kb.groups
    gi = kb.group_index
    initial = np.array([gi[g] for g in kb.parent_groups], dtype=np.int64)[initial]
    if limit and limit < len(y):
        idx = np.random.default_rng(seed).choice(len(y), limit, replace=False)
        idx.sort()
        X, y, age, male, initial = X[idx], y[idx], age[idx], male[idx], initial[idx]
    pos = positive_groups(kb, X)
    return Split(X, y, age, male, initial, pos)


def positive_groups(kb: KnowledgeBase, X: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    onehot = np.zeros((kb.n_features, kb.n_groups), dtype=np.float32)
    onehot[np.arange(kb.n_features), kb.feature_group] = 1
    out = np.zeros((len(X), kb.n_groups), dtype=bool)
    for s in range(0, len(X), chunk):
        out[s : s + chunk] = ((X[s : s + chunk] > 0).astype(np.float32) @ onehot) > 0
    return out


def sample_asked(
    pos_groups: np.ndarray,
    initial: np.ndarray,
    rng: np.random.Generator,
    full_frac: float = 0.15,
    max_neg_rate: float = 0.25,
    detail_pairs: tuple[np.ndarray, np.ndarray] | None = None,
    detail_rate: float = 0.7,
) -> np.ndarray:
    """Simulated 'asked' mask (N, G) for a batch of patients.

    Detail cards follow their parent: unknown if the parent is unknown, known-absent if the
    parent was answered "no", and revealed with probability ``detail_rate`` after a "yes".
    """
    n, g = pos_groups.shape
    u = rng.random((n, 1))
    v = rng.random((n, 1)) * max_neg_rate
    r = rng.random((n, g))
    asked = (pos_groups & (r < u)) | (~pos_groups & (r < v))
    asked[np.arange(n), initial] = True
    if detail_pairs is not None:
        par, det = detail_pairs
        pa = asked[:, par]
        asked[:, det] = pa & (~pos_groups[:, par] | (rng.random((n, len(det))) < detail_rate))
    full = rng.random(n) < full_frac
    asked[full] = True
    return asked


def regime_asked(split: Split, regime: str, seed: int = 123) -> np.ndarray:
    """Fixed evaluation regimes: 'full', 'initial' (chief complaint only) or 'partial'."""
    n, g = split.pos_groups.shape
    if regime == "full":
        return np.ones((n, g), dtype=bool)
    if regime == "initial":  # chief complaint only: its yes/no, not its detail card
        asked = np.zeros((n, g), dtype=bool)
        asked[np.arange(n), split.initial] = True
        return asked
    if regime == "partial":
        return sample_asked(split.pos_groups, split.initial, np.random.default_rng(seed), full_frac=0.0,
                            detail_pairs=DETAIL_PAIRS)
    raise ValueError(regime)


def build_inputs(kb: KnowledgeBase, split: Split, asked: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
    """Dense float32 model inputs for rows ``idx`` given an asked mask aligned with those rows."""
    if idx is None:
        idx = np.arange(len(split))
    X = split.X[idx].astype(np.float32) / 10.0
    X *= asked[:, kb.feature_group]
    demo = split.subset(idx).demographics() if len(idx) != len(split) else split.demographics()
    return np.concatenate([X, asked.astype(np.float32), demo], axis=1)


# ---------------------------------------------------------------------------- metrics
def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argsort(-probs, axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean())


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-1 prediction."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "top1": topk_accuracy(probs, y, 1),
        "top3": topk_accuracy(probs, y, 3),
        "top5": topk_accuracy(probs, y, 5),
        "nll": nll(probs, y),
        "ece": ece(probs, y),
    }


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
