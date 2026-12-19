"""Loads the exported model once per process and exposes the intake agent.

Artifacts (backend/artifacts, written by ``python -m training.export``):
    model.onnx               selected classifier (ONNX Runtime, no PyTorch needed to serve)
    likelihood.npy           P(question group positive | condition), for look-ahead
    model_meta.json          run name, temperature, metrics, comparison table
    complaints.json          chief complaints seen in DDXPlus with frequencies
    associations.json        top evidences per condition (grounding for the LLM summary)
    release_*.json           DDXPlus knowledge base (CC-BY 4.0)
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.ml.agent import AgentConfig, IntakeAgent
from app.ml.kb import KnowledgeBase
from app.ml.triage import Triage

log = logging.getLogger(__name__)


class OnnxPredictor:
    """Returns logits. Tree models export class probabilities (second output); those become log-probs."""

    def __init__(self, path: Path, output: str = "logits"):
        self.output = output
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, x: np.ndarray) -> np.ndarray:
        res = self.session.run(None, {self.input: x.astype(np.float32)})
        if self.output == "probabilities":
            return np.log(np.clip(np.asarray(res[1], dtype=np.float64), 1e-7, 1.0))
        return res[0]


@dataclass
class Runtime:
    kb: KnowledgeBase
    agent: IntakeAgent
    meta: dict
    complaints: list[dict]
    associations: dict[str, list[dict]]
    evaluation: dict | None


_runtime: Runtime | None = None
_lock = threading.Lock()


def load(artifacts: Path, config: AgentConfig | None = None) -> Runtime:
    kb = KnowledgeBase.from_files(artifacts / "release_evidences.json", artifacts / "release_conditions.json")
    meta = json.loads((artifacts / "model_meta.json").read_text(encoding="utf-8"))
    predictor = OnnxPredictor(artifacts / "model.onnx", meta.get("output", "logits"))
    L = np.load(artifacts / "likelihood.npy")
    triage = Triage(kb, meta.get("urgent_threshold", 0.35), meta.get("critical_threshold", 0.2))
    agent = IntakeAgent(kb, predictor, L, meta["temperature"], config or AgentConfig(), triage)
    complaints = json.loads((artifacts / "complaints.json").read_text(encoding="utf-8"))
    associations = json.loads((artifacts / "associations.json").read_text(encoding="utf-8"))
    ev = artifacts / "evaluation.json"
    evaluation = json.loads(ev.read_text(encoding="utf-8")) if ev.exists() else None
    return Runtime(kb, agent, meta, complaints, associations, evaluation)


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        with _lock:
            if _runtime is None:
                from app.config import get_settings

                s = get_settings()
                cfg = AgentConfig(confidence=s.agent_confidence, max_questions=s.agent_max_questions,
                                  refer_below=s.agent_refer_below)
                _runtime = load(Path(s.artifacts_dir), cfg)
                log.info("model loaded: %s", _runtime.meta.get("run"))
    return _runtime


def runtime_available() -> bool:
    try:
        get_runtime()
        return True
    except Exception:  # noqa: BLE001
        log.exception("model artifacts could not be loaded")
        return False
