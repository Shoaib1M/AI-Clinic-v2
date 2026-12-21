"""Export the selected run and its lookup tables into backend/artifacts.

    python -m training.export --run mlp
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from training.common import ARTIFACTS, RUNS, load_kb, load_split
from training.evaluate_agent import likelihood_table
from training.train_torch import make_model


def describe(kb, name: str) -> str:
    code, _, val = name.partition("_@_")
    e = kb.evidences[code]
    if not val or e.numeric:
        return e.question
    return f"{e.question.rstrip('?:')}: {e.values.get(val, val)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mlp")
    ap.add_argument("--rounds", type=int, default=None,
                    help="tree models: keep only the first N boosting rounds (memory: 100 rounds fit a 512 MB host)")
    args = ap.parse_args()
    kb = load_kb()

    import onnxruntime as ort

    out = ARTIFACTS / "model.onnx"
    if (RUNS / f"{args.run}.pt").exists():  # PyTorch model -> ONNX (logits output)
        ckpt = torch.load(RUNS / f"{args.run}.pt", map_location="cpu", weights_only=False)
        model = make_model(ckpt["arch"], kb)
        model.load_state_dict(ckpt["state"])
        model.eval()
        torch.onnx.export(model, torch.zeros(2, kb.n_inputs), out, input_names=["x"], output_names=["logits"],
                          dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
        x = np.random.default_rng(0).random((8, kb.n_inputs)).astype(np.float32)
        ref = model(torch.as_tensor(x)).detach().numpy()
        got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        assert np.allclose(ref, got, atol=1e-3), "ONNX output differs from PyTorch"
        info = {"arch": ckpt["arch"], "params": ckpt["params"], "temperature": ckpt["temperature"],
                "validation": ckpt["val"], "history": ckpt["history"], "output": "logits"}
    else:  # gradient-boosted trees -> ONNX TreeEnsemble (probabilities output)
        import pickle

        from onnxmltools import convert_xgboost
        from onnxmltools.convert.common.data_types import FloatTensorType

        from training.common import build_inputs, metrics, regime_asked, softmax
        from training.train_torch import fit_temperature

        saved = pickle.loads((RUNS / f"{args.run}.pkl").read_bytes())
        model = saved["model"]
        model.set_params(device="cpu")
        if args.rounds and args.rounds < model.get_booster().num_boosted_rounds():
            model._Booster = model.get_booster()[: args.rounds]  # most of the accuracy is in the early rounds
        onx = convert_xgboost(model, initial_types=[("x", FloatTensorType([None, kb.n_inputs]))], target_opset=15)
        out.write_bytes(onx.SerializeToString())
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        va = load_split(kb, "validate", 30_000)
        val, temperature = {}, 1.0
        for regime in ("partial", "initial", "full"):
            x = build_inputs(kb, va, regime_asked(va, regime))
            probs = sess.run(None, {"x": x})[1]
            assert np.allclose(probs[:50], model.predict_proba(x[:50]), atol=1e-4), "ONNX output differs from XGBoost"
            logits = np.log(np.clip(probs, 1e-7, 1))
            if regime == "partial":
                temperature = fit_temperature(logits, va.y)
            val[regime] = {"raw": metrics(probs, va.y), "calibrated": metrics(softmax(logits, temperature), va.y)}
        trees = model.get_booster().num_boosted_rounds()
        info = {"arch": "xgboost", "params": trees * kb.n_classes, "temperature": temperature, "validation": val,
                "history": [], "output": "probabilities", "trees": trees * kb.n_classes, "rounds": trees,
                "rounds_trained": saved["model"].get_booster().num_boosted_rounds() if not args.rounds else
                pickle.loads((RUNS / f"{args.run}.pkl").read_bytes())["model"].get_booster().num_boosted_rounds()}
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), parity ok")

    train = load_split(kb, "train")
    L = likelihood_table(kb, train)
    np.save(ARTIFACTS / "likelihood.npy", L.astype(np.float32))

    # chief complaints: initial evidences seen in DDXPlus, most common first
    counts = np.bincount(train.initial, minlength=kb.n_groups)
    complaints = [{"group": kb.groups[g], "question": kb.evidences[kb.groups[g]].question, "count": int(c)}
                  for g, c in sorted(enumerate(counts), key=lambda t: -t[1]) if c > 0]
    (ARTIFACTS / "complaints.json").write_text(json.dumps(complaints, indent=1), encoding="utf-8")

    # condition -> characteristic findings (high P(f|d) and high lift), used to ground the LLM
    present = train.X > 0
    base = present.mean(0) + 1e-6
    assoc = {}
    for c in kb.conditions:
        m = train.y == c.index
        pf = present[m].mean(0)
        score = pf * np.log((pf + 1e-6) / base)
        top = [i for i in np.argsort(-score)[:12] if pf[i] >= 0.3][:8]
        assoc[c.name] = [{"feature": kb.feature_names[i], "text": describe(kb, kb.feature_names[i]),
                          "p": round(float(pf[i]), 3)} for i in top]
    (ARTIFACTS / "associations.json").write_text(json.dumps(assoc, indent=1, ensure_ascii=False), encoding="utf-8")

    # demo cases: held-out test patients used by `python -m app.cli seed` and the e2e tests
    import csv

    from training.common import ROOT

    cases, seen = [], {}
    with open(ROOT / "data" / "raw" / "release_test_patients", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p = row["PATHOLOGY"]
            if seen.get(p, 0) >= 6:
                continue
            seen[p] = seen.get(p, 0) + 1
            cases.append({"age": int(row["AGE"]), "sex": row["SEX"], "pathology": p,
                          "initial": row["INITIAL_EVIDENCE"],
                          "evidences": json.loads(row["EVIDENCES"].replace("'", '"'))})
            if len(cases) >= 6 * kb.n_classes:
                break
    (ARTIFACTS / "demo_cases.json").write_text(json.dumps(cases), encoding="utf-8")

    comparison = {}
    cmp_path = RUNS / "comparison.json"
    if cmp_path.exists():
        comparison = json.loads(cmp_path.read_text(encoding="utf-8"))
    meta = {
        "run": args.run, **info,
        "inputs": kb.n_inputs, "features": kb.n_features, "groups": kb.n_groups, "classes": kb.n_classes,
        "comparison": comparison,
        "urgent_threshold": 0.35, "critical_threshold": 0.2,
        "conditions": [{"name": c.name, "icd10": c.icd10, "severity": c.severity} for c in kb.conditions],
        "dataset": "DDXPlus (Fansi Tchango et al., NeurIPS 2022 Datasets and Benchmarks), CC-BY 4.0",
    }
    (ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote likelihood.npy, complaints.json, associations.json, model_meta.json")


if __name__ == "__main__":
    main()
