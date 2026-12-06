#!/usr/bin/env python3
"""
Generación de datos sintéticos — Paso 2, Proyecto Final M01 ML 2026-B.

Exactamente la misma especificación que el Paso 1 (verification.py y
src/data.js), para que la comparación WebGPU / TensorFlow / PyTorch /
NumPy sea justa:

    X ~ N(0, 1),  X_aug = [X | 1],  y = X_aug . theta_true + N(0, 0.1^2)
    theta_true[j] = ((j % 5) - 2) * 0.7   (j = 0..D-1),  intercepto = 2.0
    seed fija (por defecto 42),  fp32,  sigma = 0.1

Uso:
    python3 generate_data.py --n 10000 --d 10 --seed 42 --out data.npz
    python3 generate_data.py --n 10000 --d 10   # imprime un resumen
"""
import argparse

import numpy as np


def true_theta(n_features: int) -> np.ndarray:
    theta = np.array([((j % 5) - 2) * 0.7 for j in range(n_features)],
                     dtype=np.float32)
    return np.concatenate([theta, np.array([2.0], dtype=np.float32)])


def generate(n: int, n_features: int, seed: int = 42,
             sigma: float = 0.1):
    """Devuelve (X_aug, y, theta_true), todo fp32 salvo theta_true."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, n_features), dtype=np.float32)
    theta_true = true_theta(n_features)
    x_aug = np.concatenate(
        [x, np.ones((n, 1), dtype=np.float32)], axis=1).astype(np.float32)
    y = x_aug @ theta_true + (rng.standard_normal(n, dtype=np.float32) * sigma)
    return x_aug.astype(np.float32), y.astype(np.float32), theta_true


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--d", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    x_aug, y, theta_true = generate(args.n, args.d, args.seed, args.sigma)
    print(f"N={args.n}  D={args.d}  seed={args.seed}  sigma={args.sigma}")
    print(f"X_aug: {x_aug.shape} {x_aug.dtype}  "
          f"({x_aug.nbytes / 1e6:.1f} MB)")
    print(f"y: {y.shape} {y.dtype}  mean={y.mean():.4f} var={y.var():.4f}")
    print(f"theta_true: {np.round(theta_true, 3)}")
    if args.out:
        np.savez_compressed(args.out, X=x_aug, y=y, theta_true=theta_true)
        print(f"Guardado en {args.out}")


if __name__ == "__main__":
    main()
