#!/usr/bin/env python3
"""
Baseline en TensorFlow — Proyecto Final M01 ML 2026-B, Paso 2.

Regresión lineal con descenso de gradiente vectorizado en TensorFlow,
con EXACTAMENTE la misma especificación que el Paso 1 (WebGPU/WGSL)
y que verification.py:

    theta := theta - (alpha / m) * X^T (X theta - y)      (fp32)

Datos sintéticos:
  X ~ N(0, 1),  X_aug = [X | 1],  y = X_aug . theta_true + N(0, 0.1^2)
  theta_true[j] = ((j % 5) - 2) * 0.7   (j = 0..D-1),  intercepto = 2.0
  seed fija = 42 (tf.random.set_seed(42) + generador NumPy con
  default_rng(42) para los datos, igual que verification.py, de modo
  que los datos son los mismos que en la verificación NumPy).

A diferencia de un modelo Keras con optimizador, aquí el descenso de
gradiente se escribe a mano con operaciones TensorFlow (tf.matmul /
tf.transpose), para que el algoritmo comparado sea el mismo que el
de los shaders WGSL y no un optimizador distinto (Adam, etc.).

Uso:
    python3 baseline.py                # un caso rápido (N=10000, D=10)
    python3 baseline.py --n 100000 --d 20 --epochs 50 --alpha 0.1
    python3 benchmark.py               # todos los casos del protocolo
"""
import argparse
import time

import numpy as np


def true_theta(n_features: int) -> np.ndarray:
    theta = np.array([((j % 5) - 2) * 0.7 for j in range(n_features)],
                     dtype=np.float32)
    return np.concatenate([theta, np.array([2.0], dtype=np.float32)])


def generate(n: int, n_features: int, seed: int = 42, sigma: float = 0.1):
    """Idéntica a verification.py: mismo RNG, misma distribución."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, n_features), dtype=np.float32)
    theta_true = true_theta(n_features)
    x_aug = np.concatenate(
        [x, np.ones((n, 1), dtype=np.float32)], axis=1).astype(np.float32)
    y = x_aug @ theta_true + (rng.standard_normal(n, dtype=np.float32) * sigma)
    return x_aug.astype(np.float32), y.astype(np.float32), theta_true


def train_tf(x_aug, y, alpha: float, epochs: int, warmup: bool = True):
    """Descenso de gradiente manual en TensorFlow (fp32, CPU o GPU).

    Devuelve (theta, mse_history, warmup_ms, total_ms, ms_per_epoch).
    El warm-up es una época de prueba antes de cronometrar, para que
    la compilación de grafos / inicialización no contamine el tiempo.
    """
    import tensorflow as tf

    tf.random.set_seed(42)
    n, d = x_aug.shape
    x_t = tf.constant(x_aug)                       # (N, d)
    y_t = tf.constant(y[:, None])                  # (N, 1)
    theta = tf.Variable(tf.zeros((d, 1), dtype=tf.float32))

    def step():
        with tf.GradientTape() as tape:
            pred = tf.matmul(x_t, theta)           # X theta
            resid = pred - y_t
            loss = tf.reduce_mean(tf.square(resid))  # MSE
        grad = tape.gradient(loss, theta)
        # grad de MSE = (2/N) X^T resid. La fórmula del proyecto es
        # (1/N) X^T resid (gradiente de MSE/2), así que se usa la mitad:
        # theta -= alpha * (grad / 2)  ==  theta -= alpha * X^T resid / N
        theta.assign_sub(alpha * grad / 2.0)
        return loss

    if warmup:
        t0 = time.perf_counter()
        step()                                     # warm-up (sin cronometrar)
        warmup_ms = (time.perf_counter() - t0) * 1000.0
        theta.assign(tf.zeros((d, 1), dtype=tf.float32))
    else:
        warmup_ms = 0.0

    history = []
    t0 = time.perf_counter()
    for _ in range(epochs):
        loss = step()
        history.append(float(loss.numpy()))
    total_ms = (time.perf_counter() - t0) * 1000.0
    return (theta.numpy().reshape(-1), history, warmup_ms,
            total_ms, total_ms / epochs)


def metrics(theta, x_aug, y, theta_true):
    """MSE final, R², error vs. theta_true y vs. mínimos cuadrados."""
    pred = x_aug @ theta
    resid = pred - y
    mse = float(np.mean(resid.astype(np.float64) ** 2))
    r2 = 1.0 - mse / float(np.var(y))
    theta_ls, *_ = np.linalg.lstsq(x_aug.astype(np.float64),
                                   y.astype(np.float64), rcond=None)
    return {
        "mse_final": mse,
        "r2": r2,
        "max_abs_err_theta_true": float(np.max(np.abs(theta - theta_true))),
        "max_abs_err_theta_lstsq": float(np.max(np.abs(theta - theta_ls))),
        "theta_final": [float(v) for v in theta],
        "theta_true": [float(v) for v in theta_true],
        "theta_lstsq": [float(v) for v in theta_ls],
    }


def main():
    ap = argparse.ArgumentParser(description="Baseline TensorFlow (Paso 2)")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--d", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    x_aug, y, theta_true = generate(args.n, args.d, seed=args.seed)
    theta, hist, warmup_ms, total_ms, ms_epoch = train_tf(
        x_aug, y, args.alpha, args.epochs, warmup=not args.no_warmup)
    m = metrics(theta, x_aug, y, theta_true)
    print(f"N={args.n}, D={args.d}, alpha={args.alpha}, épocas={args.epochs}")
    print(f"  warm-up: {warmup_ms:.2f} ms | total: {total_ms:.1f} ms | "
          f"{ms_epoch:.3f} ms/época")
    print(f"  MSE época 1 = {hist[0]:.6f} -> MSE final = {m['mse_final']:.6f} "
          f"| R² = {m['r2']:.6f}")
    print(f"  max|theta - theta_true| = {m['max_abs_err_theta_true']:.4f} | "
          f"max|theta - theta_lstsq| = {m['max_abs_err_theta_lstsq']:.4f}")


if __name__ == "__main__":
    main()
