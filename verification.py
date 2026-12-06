#!/usr/bin/env python3
"""
Verificación de la matemática — Proyecto Final M01 ML 2026-B, Paso 1.

Replica en NumPy (sin TensorFlow) exactamente la misma fórmula que los
shaders WGSL:

    theta := theta - (alpha / m) * X^T (X theta - y)      (fp32)

Generación de datos (misma especificación que src/data.js):
  X ~ N(0, 1),  X_aug = [X | 1],  y = X_aug . theta_true + N(0, 0.1^2)
  theta_true[j] = ((j % 5) - 2) * 0.7   (j = 0..D-1),  intercepto = 2.0
  seed fija = 42 (NumPy default_rng(42); el RNG de JS es mulberry32, por
  lo que los datos no son bit a bit idénticos, pero sí la misma
  distribución, la misma fórmula de theta_true y el mismo algoritmo).

Comprobaciones:
  1. El MSE baja y converge con las épocas.
  2. theta aprendido ≈ theta de mínimos cuadrados (np.linalg.lstsq,
     solución cerrada) y ≈ theta_true (dentro del ruido).
  3. R^2 final es alto (> 0.99 con sigma = 0.1, porque Var(y) >> 0.01).
  4. Un chequeo de gradiente por diferencias finitas en un caso pequeño
     (verifica que X^T residual / N es el gradiente correcto de MSE/2).

Uso:
    python3 verification.py
Salida: imprime la tabla de resultados y escribe verification.md
        (este script NO la escribe; verification.md se genera a mano
        a partir de su salida — ver README).
"""
import time

import numpy as np


def true_theta(n_features: int) -> np.ndarray:
    theta = np.array([((j % 5) - 2) * 0.7 for j in range(n_features)],
                     dtype=np.float32)
    return np.concatenate([theta, np.array([2.0], dtype=np.float32)])


def generate(n: int, n_features: int, seed: int = 42, sigma: float = 0.1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, n_features), dtype=np.float32)
    theta_true = true_theta(n_features)
    x_aug = np.concatenate(
        [x, np.ones((n, 1), dtype=np.float32)], axis=1).astype(np.float32)
    y = x_aug @ theta_true + (rng.standard_normal(n, dtype=np.float32) * sigma)
    return x_aug.astype(np.float32), y.astype(np.float32), theta_true


def train(x_aug, y, alpha: float, epochs: int):
    """Descenso de gradiente vectorizado, misma fórmula que WGSL (fp32)."""
    n, d = x_aug.shape
    theta = np.zeros(d, dtype=np.float32)
    history = []
    for _ in range(epochs):
        pred = x_aug @ theta
        resid = pred - y
        grad = (x_aug.T @ resid) / n          # X^T (X theta - y) / m
        theta = theta - alpha * grad           # theta -= alpha * grad
        mse = float(np.mean(resid.astype(np.float64) ** 2))
        history.append(mse)
    return theta, history


def gradient_check():
    """Diferencias finitas vs. gradiente analítico, caso pequeño."""
    x_aug, y, _ = generate(50, 3, seed=7)
    n, d = x_aug.shape
    theta = np.array([0.3, -0.5, 0.8, 0.1], dtype=np.float32)
    resid = x_aug @ theta - y
    analytic = (x_aug.T @ resid) / n
    eps = 1e-3
    numeric = np.zeros(d)
    for j in range(d):
        tp = theta.copy(); tp[j] += eps
        tm = theta.copy(); tm[j] -= eps
        # f(theta) = (1/2N) ||X theta - y||^2  ->  grad = X^T resid / N
        fp = 0.5 * np.mean((x_aug @ tp - y) ** 2)
        fm = 0.5 * np.mean((x_aug @ tm - y) ** 2)
        numeric[j] = (fp - fm) / (2 * eps)
    err = float(np.max(np.abs(analytic - numeric)))
    return err, analytic, numeric


def main():
    print("=== Verificación matemática (NumPy, sin TensorFlow) ===")
    print("Fórmula: theta := theta - (alpha/m) * X^T (X theta - y), fp32")
    print()
    err, analytic, numeric = gradient_check()
    print(f"[grad-check] error máx |analítico - numérico| = {err:.2e}")
    print(f"  analítico = {np.round(analytic, 4)}")
    print(f"  numérico  = {np.round(numeric, 4)}")
    assert err < 1e-2, "el gradiente analítico no coincide con diferencias finitas"
    print("  -> GRADIENTE CORRECTO")
    print()

    cases = [
        # (N, D_features, alpha, epochs)
        (1000, 2, 0.1, 100),
        (1000, 10, 0.1, 100),
        (10000, 10, 0.1, 100),
        (10000, 20, 0.1, 100),
        (100000, 10, 0.1, 50),
    ]
    for n, dfeat, alpha, epochs in cases:
        x_aug, y, theta_true = generate(n, dfeat)
        t0 = time.perf_counter()
        theta, hist = train(x_aug, y, alpha, epochs)
        dt = time.perf_counter() - t0
        # Solución cerrada (mínimos cuadrados) como referencia.
        theta_ls, *_ = np.linalg.lstsq(x_aug.astype(np.float64),
                                       y.astype(np.float64), rcond=None)
        mse0, mse_final = hist[0], hist[-1]
        r2 = 1.0 - mse_final / float(np.var(y))
        err_true = float(np.max(np.abs(theta - theta_true)))
        err_ls = float(np.max(np.abs(theta - theta_ls)))
        print(f"N={n:>6}, D={dfeat:>2}, alpha={alpha}, épocas={epochs}:")
        print(f"  MSE época 1 = {mse0:.6f}  ->  MSE final = {mse_final:.6f}  "
              f"(x{mse0 / mse_final:.1f})   R² = {r2:.6f}")
        print(f"  max|theta - theta_true| = {err_true:.4f}   "
              f"max|theta - theta_lstsq| = {err_ls:.4f}")
        print(f"  tiempo NumPy (CPU, este equipo): {dt*1000:.1f} ms total, "
              f"{dt*1000/epochs:.2f} ms/época")
        assert mse_final < mse0 * 0.05, "el MSE no bajó lo suficiente"
        assert r2 > 0.99, "R² final demasiado bajo"
        assert err_ls < 0.05, "theta se aleja de la solución de mínimos cuadrados"
        print("  -> OK (converge, R² > 0.99, theta ≈ mínimos cuadrados)")
        print()


if __name__ == "__main__":
    main()
