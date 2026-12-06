#!/usr/bin/env python3
"""
Baseline 2 — PyTorch (Python, CPU/CUDA) — Paso 2, M01 ML 2026-B.

Misma fórmula que el Paso 1 y que train_tf.py:

    theta := theta - (alpha / m) * X^T (X theta - y)      fp32, alpha = 0.1

Gradiente manual con torch.matmul (sin optimizador de alto nivel).
Si PyTorch no está instalado, termina con un mensaje claro y salida 2;
no inventa tiempos. Ver train_numpy.py para el baseline verificado.

Uso:
    python3 train_torch.py --n 10000 --d 10 --epochs 100 --alpha 0.1
"""
import argparse
import time

import numpy as np

try:
    import torch
except ImportError as exc:
    raise SystemExit(
        "ERROR: PyTorch no está instalado en este entorno.\n"
        "Instálalo con:  pip install torch --index-url "
        "https://download.pytorch.org/whl/cpu\n"
        "Mientras tanto, el baseline verificado con la misma fórmula es "
        "train_numpy.py (NumPy fp32). No se reportan tiempos de PyTorch "
        "sin haberlo ejecutado."
    ) from exc

from generate_data import generate  # noqa: E402


def train_torch(x_aug, y, alpha=0.1, epochs=100, warmup=3):
    n, d = x_aug.shape
    x_t = torch.from_numpy(x_aug)
    y_t = torch.from_numpy(y)
    theta = torch.zeros(d, dtype=torch.float32, requires_grad=True)

    def step():
        pred = x_t @ theta
        loss = torch.mean((pred - y_t) ** 2) / 2.0
        loss.backward()
        with torch.no_grad():
            theta -= alpha * theta.grad
            theta.grad.zero_()
        return loss

    t0 = time.perf_counter()
    for _ in range(warmup):
        step()
    warmup_ms = (time.perf_counter() - t0) * 1000.0

    history = []
    t0 = time.perf_counter()
    for _ in range(epochs):
        loss = step()
        history.append(float(loss) * 2.0)
    total_ms = (time.perf_counter() - t0) * 1000.0

    theta_np = theta.detach().numpy().astype(np.float32)
    mse_final = float(np.mean((x_aug @ theta_np - y).astype(np.float64) ** 2))
    r2 = 1.0 - mse_final / float(np.var(y))
    return {"theta": theta_np, "mse_history": history, "mse_final": mse_final,
            "r2": r2, "ms_per_epoch": total_ms / epochs,
            "total_ms": total_ms, "warmup_ms": warmup_ms}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--d", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()
    print(f"PyTorch {torch.__version__}  CUDA disponible: {torch.cuda.is_available()}")
    for rep in range(args.reps):
        x_aug, y, theta_true = generate(args.n, args.d, args.seed + rep)
        res = train_torch(x_aug, y, args.alpha, args.epochs)
        theta_ls, *_ = np.linalg.lstsq(x_aug.astype(np.float64),
                                       y.astype(np.float64), rcond=None)
        print(f"[Torch rep {rep}] N={args.n} D={args.d} épocas={args.epochs} "
              f"warmup={res['warmup_ms']:.1f} ms  "
              f"ms/época={res['ms_per_epoch']:.3f}  "
              f"MSE final={res['mse_final']:.6f}  R²={res['r2']:.6f}  "
              f"max|θ−θ_true|={np.max(np.abs(res['theta']-theta_true)):.4f}  "
              f"max|θ−θ_lstsq|={np.max(np.abs(res['theta']-theta_ls)):.4f}")


if __name__ == "__main__":
    main()
