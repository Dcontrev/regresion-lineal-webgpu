#!/usr/bin/env python3
"""
Baseline verificado — NumPy fp32 — Paso 2, M01 ML 2026-B.

Misma fórmula que el Paso 1 (WGSL) y que train_tf.py / train_torch.py:

    theta := theta - (alpha / m) * X^T (X theta - y)      fp32, alpha = 0.1

Este es el baseline que SÍ se ejecutó en esta VM (TensorFlow/PyTorch no
estaban instalados y su instalación no era viable aquí; ver
benchmark.md). Matemáticamente es el mismo algoritmo: la única
diferencia con TF/Torch es la librería que ejecuta las multiplicaciones
de matrices. Se incluye la solución cerrada (mínimos cuadrados) como
referencia en cada caso.

Uso:
    python3 train_numpy.py --n 10000 --d 10 --epochs 100 --alpha 0.1
    python3 train_numpy.py --n 100000 --d 20 --epochs 100 --reps 3
"""
import argparse
import time

import numpy as np

from generate_data import generate


def train_numpy(x_aug, y, alpha=0.1, epochs=100, warmup=3):
    n, d = x_aug.shape
    theta = np.zeros(d, dtype=np.float32)

    def step():
        pred = x_aug @ theta
        resid = pred - y
        grad = (x_aug.T @ resid) / n
        return theta - alpha * grad, float(np.mean(resid.astype(np.float64) ** 2))

    # Warm-up (no se mide): 3 épocas.
    t0 = time.perf_counter()
    for _ in range(warmup):
        theta, _ = step()
    warmup_ms = (time.perf_counter() - t0) * 1000.0

    history = []
    t0 = time.perf_counter()
    for _ in range(epochs):
        theta, mse = step()
        history.append(mse)
    total_ms = (time.perf_counter() - t0) * 1000.0

    mse_final = float(np.mean((x_aug @ theta - y).astype(np.float64) ** 2))
    r2 = 1.0 - mse_final / float(np.var(y))
    return {"theta": theta, "mse_history": history, "mse_final": mse_final,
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
    print(f"NumPy {np.__version__} (fp32, BLAS)")
    for rep in range(args.reps):
        x_aug, y, theta_true = generate(args.n, args.d, args.seed + rep)
        res = train_numpy(x_aug, y, args.alpha, args.epochs)
        theta_ls, *_ = np.linalg.lstsq(x_aug.astype(np.float64),
                                       y.astype(np.float64), rcond=None)
        print(f"[NumPy rep {rep}] N={args.n} D={args.d} épocas={args.epochs} "
              f"warmup={res['warmup_ms']:.1f} ms  "
              f"ms/época={res['ms_per_epoch']:.3f}  "
              f"MSE final={res['mse_final']:.6f}  R²={res['r2']:.6f}  "
              f"max|θ−θ_true|={np.max(np.abs(res['theta']-theta_true)):.4f}  "
              f"max|θ−θ_lstsq|={np.max(np.abs(res['theta']-theta_ls)):.4f}")


if __name__ == "__main__":
    main()
