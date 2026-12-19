"""Train a PyTorch model on simulated partial interviews (GPU if available).

    python -m training.train_torch --arch mlp --epochs 8
    python -m training.train_torch --arch transformer --epochs 4 --batch 512
    python -m training.train_torch --arch logreg --epochs 3

Writes training/runs/<arch>.pt (weights + temperature + validation metrics).
Masks are re-sampled every batch on the GPU, so the model sees a different partial
interview of the same patient every epoch.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.common import RUNS, build_inputs, load_kb, load_split, metrics, regime_asked, softmax
from training.models import ARCHS


def gpu_asked(pos: torch.Tensor, initial: torch.Tensor, par: torch.Tensor, det: torch.Tensor,
              full_frac=0.15, max_neg=0.25, detail_rate=0.7) -> torch.Tensor:
    """GPU twin of training.common.sample_asked."""
    n, g = pos.shape
    u = torch.rand(n, 1, device=pos.device)
    v = torch.rand(n, 1, device=pos.device) * max_neg
    r = torch.rand(n, g, device=pos.device)
    asked = (pos & (r < u)) | (~pos & (r < v))
    asked[torch.arange(n, device=pos.device), initial] = True
    pa = asked[:, par]
    asked[:, det] = pa & (~pos[:, par] | (torch.rand(n, len(det), device=pos.device) < detail_rate))
    asked[torch.rand(n, device=pos.device) < full_frac] = True
    return asked


def make_model(arch: str, kb, **kw):
    return ARCHS[arch](kb.n_inputs, kb.n_classes, n_features=kb.n_features,
                       feature_group=torch.as_tensor(kb.feature_group), n_groups=kb.n_groups, **kw)


@torch.no_grad()
def predict_logits(model, x: np.ndarray, device, batch=4096) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(x), batch):
        out.append(model(torch.as_tensor(x[s : s + batch], device=device)).float().cpu().numpy())
    return np.concatenate(out)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    z = torch.as_tensor(logits)
    t = torch.as_tensor(y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mlp", choices=list(ARCHS))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kb = load_kb()
    tr = load_split(kb, "train", args.train_limit)
    va = load_split(kb, "validate", args.val_limit)
    print(f"train {len(tr):,}  val {len(va):,}  device {device}")

    X = torch.as_tensor(tr.X, device=device)  # uint8, ~0.9 GB for the full split
    pos = torch.as_tensor(tr.pos_groups, device=device)
    y = torch.as_tensor(tr.y, device=device)
    init = torch.as_tensor(tr.initial, device=device)
    demo = torch.as_tensor(tr.demographics(), device=device)
    fg = torch.as_tensor(kb.feature_group, device=device).long()
    par, det = (torch.as_tensor(a, device=device) for a in kb.detail_pairs)

    val_sets = {r: (build_inputs(kb, va, regime_asked(va, r)), va.y) for r in ("partial", "initial", "full")}

    model = make_model(args.arch, kb).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(tr) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    print(f"{args.arch}: {n_params:,} parameters, {steps:,} steps")

    best, best_state, history = float("inf"), None, []
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr), device=device)
        t0, total = time.time(), 0.0
        for s in range(0, len(tr), args.batch):
            idx = perm[s : s + args.batch]
            asked = gpu_asked(pos[idx], init[idx], par, det)
            xb = X[idx].float().div_(10.0) * asked[:, fg]
            xb = torch.cat([xb, asked.float(), demo[idx]], 1)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(xb), y[idx], label_smoothing=0.02)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss) * len(idx)
        logits = predict_logits(model, val_sets["partial"][0], device)
        m = metrics(softmax(logits), va.y)
        history.append({"epoch": epoch + 1, "train_loss": total / len(tr), **{f"val_{k}": v for k, v in m.items()}})
        print(f"epoch {epoch + 1}: loss {total / len(tr):.4f}  val(partial) top1 {m['top1']:.4f} "
              f"top3 {m['top3']:.4f} nll {m['nll']:.4f}  {time.time() - t0:.0f}s")
        if m["nll"] < best:
            best = m["nll"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_logits = {r: predict_logits(model, x, device) for r, (x, _) in val_sets.items()}
    # Fit the temperature on the partial regime: that is the state the agent is in most of the time.
    temperature = fit_temperature(val_logits["partial"], va.y)
    val_metrics = {r: {"raw": metrics(softmax(z), va.y), "calibrated": metrics(softmax(z, temperature), va.y)}
                   for r, z in val_logits.items()}
    print(f"temperature {temperature:.3f}")
    print(json.dumps(val_metrics, indent=1))

    RUNS.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.arch
    torch.save({"arch": args.arch, "state": best_state, "temperature": temperature, "params": n_params,
                "val": val_metrics, "history": history, "args": vars(args)}, RUNS / f"{tag}.pt")
    print(f"saved {RUNS / f'{tag}.pt'}")


if __name__ == "__main__":
    main()
