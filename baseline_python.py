#!/usr/bin/env python3
"""
Baseline en Python — Proyecto Final M01 ML 2026-B, Paso 2.

Entrena regresión lineal con descenso de gradiente, con EXACTAMENTE la
misma fórmula y la misma especificación de datos que el Paso 1 (WebGPU/WGSL):

    theta := theta - (alpha / m) * X^T (X theta - y)      (fp32)

Datos sintéticos (misma especificación que src/data.js y verification.py):
  X ~ N(0, 1),  X_aug = [X | 1],  y = X_aug . theta_true + N(0, 0.1^2)
  theta_true[j] = ((j % 5) - 2) * 0.7   (j = 0..D-1),  intercepto = 2.0
  seed fija = 42 por defecto.

Backend:
  - Si TensorFlow está instalado, `train(backend="tensorflow")` lo usa
    (tf.Variable float32 + gradiente manual con tf.matmul, sin Keras
    de alto nivel para el paso de gradiente: la fórmula es la misma).
  - Si no lo está, el backend es NumPy (float32, BLAS), que es el que se
    usó realmente en este entorno: ver benchmark.md / results_summary.md.
    TensorFlow NO estaba instalado en la VM donde se corrió el benchmark
    (Python 3.12.3) y no se pudo instalar (rueda de ~500 MB con <200 MB
    de RAM libre en esa máquina). El fallback NumPy está documentado y
    es matemáticamente idéntico: misma fórmula, mismos datos, fp32.

También incluye la solución cerrada por mínimos cuadrados
(np.linalg.lstsq) como referencia de convergencia.

Uso:
    python3 baseline_python.py            # caso demo N=10000, D=10
    python3 baseline_python.py --n 100000 --d 20 --epochs 100
    python3 baseline_python.py --backend tensorflow   # falla con mensaje
                                                      # claro si no hay TF
"""
import argparse
import time

import numpy as np

DEFAULT_SEED = 42
DEFAULT_ALPHA = 0.1
DEFAULT_EPOCHS = 100
SIGMA = 0.1


def true_theta(n_features: int) -> np.ndarray:
    theta = np.array([((j % 5) - 2) * 0.7 for j in range(n_features)],
                     dtype=np.float32)
    return np.concatenate([theta, np.array([2.0], dtype=np.float32)])


def generate(n: int, n_features: int, seed: int = DEFAULT_SEED,
             sigma: float = SIGMA):
    """Misma especificación que src/data.js (RNG distinto: NumPy
    default_rng; misma distribución, misma fórmula de theta_true)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, n_features), dtype=np.float32)
    theta_true = true_theta(n_features)
    x_aug = np.concatenate(
        [x, np.ones((n, 1), dtype=np.float32)], axis=1).astype(np.float32)
    y = x_aug @ theta_true + (rng.standard_normal(n, dtype=np.float32) * sigma)
    return x_aug.astype(np.float32), y.astype(np.float32), theta_true


def mse_and_r2(x_aug, y, theta) -> tuple:
    resid = x_aug @ theta - y
    mse = float(np.mean(resid.astype(np.float64) ** 2))
    r2 = 1.0 - mse / float(np.var(y))
    return mse, r2


def closed_form(x_aug, y) -> np.ndarray:
    """Solución cerrada (mínimos cuadrados) como referencia."""
    theta_ls, *_ = np.linalg.lstsq(x_aug.astype(np.float64),
                                   y.astype(np.float64), rcond=None)
    return theta_ls.astype(np.float32)


def train_numpy(x_aug, y, alpha: float, epochs: int, warmup_epochs: int = 3):
    """Descenso de gradiente vectorizado en NumPy (fp32, BLAS).

    Devuelve (theta, history_mse, epoch_times_ms).
    Las épocas de warm-up no se cuentan en los tiempos ni en el historial.
    """
    n, d = x_aug.shape
    theta = np.zeros(d, dtype=np.float32)
    for _ in range(warmup_epochs):
        pred = x_aug @ theta
        resid = pred - y
        grad = (x_aug.T @ resid) / n
        theta = theta - alpha * grad
    history, times = [], []
    for _ in range(epochs):
        t0 = time.perf_counter()
        pred = x_aug @ theta
        resid = pred - y
        grad = (x_aug.T @ resid) / n          # X^T (X theta - y) / m
        theta = theta - alpha * grad           # theta -= alpha * grad
        times.append((time.perf_counter() - t0) * 1000.0)
        history.append(float(np.mean(resid.astype(np.float64) ** 2)))
    return theta, history, times


def train_tensorflow(x_aug, y, alpha: float, epochs: int,
                     warmup_epochs: int = 3):
    """Descenso de gradiente con TensorFlow (float32).

    Misma fórmula que WGSL/NumPy, con gradiente manual (tf.matmul),
    sin optimizador de alto nivel: theta -= alpha * (X^T resid / m).
    Requiere `tensorflow` instalado; si no, lanza ImportError.
    """
    import tensorflow as tf  # noqa: PLC0415  (import perezoso, a propósito)

    x_tf = tf.constant(x_aug, dtype=tf.float32)
    y_tf = tf.constant(y, dtype=tf.float32)
    n = tf.constant(float(x_aug.shape[0]), dtype=tf.float32)
    theta = tf.Variable(tf.zeros([x_aug.shape[1]], dtype=tf.float32))

    def step():
        pred = tf.linalg.matvec(x_tf, theta)
        resid = pred - y_tf
        grad = tf.linalg.matvec(x_tf, resid, transpose_a=True) / n
        theta.assign_sub(alpha * grad)
        return tf.reduce_mean(tf.square(resid))

    for _ in range(warmup_epochs):
        step()
    history, times = [], []
    for _ in range(epochs):
        t0 = time.perf_counter()
        mse = step()
        times.append((time.perf_counter() - t0) * 1000.0)
        history.append(float(mse.numpy()))
    return theta.numpy().astype(np.float32), history, times


def available_backends() -> list:
    backends = ["numpy"]
    try:
        import tensorflow  # noqa: F401
        backends.append("tensorflow")
    except ImportError:
        pass
    try:
        import torch  # noqa: F401
        backends.append("torch")
    except ImportError:
        pass
    return backends


def train(x_aug, y, alpha: float, epochs: int, backend: str = "auto",
          warmup_epochs: int = 3):
    """Dispatcher: 'auto' usa TensorFlow si está disponible, si no NumPy.
    Devuelve (theta, history, times_ms, backend_usado)."""
    if backend == "auto":
        backend = "tensorflow" if "tensorflow" in available_backends() else "numpy"
    if backend == "tensorflow":
        try:
            theta, hist, times = train_tensorflow(x_aug, y, alpha, epochs,
                                                  warmup_epochs)
        except ImportError as e:
            raise ImportError(
                "TensorFlow no está instalado en este entorno "
                "(pip install tensorflow). Usa backend='numpy' "
                "o backend='auto' (NumPy como fallback documentado)."
            ) from e
    elif backend == "numpy":
        theta, hist, times = train_numpy(x_aug, y, alpha, epochs,
                                         warmup_epochs)
    else:
        raise ValueError(f"backend desconocido: {backend!r} "
                         f"(disponibles: {available_backends()})")
    return theta, hist, times, backend


def main():
    ap = argparse.ArgumentParser(description="Baseline Python, Paso 2")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--d", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "numpy", "tensorflow"])
    args = ap.parse_args()

    print(f"Backends disponibles: {available_backends()}")
    x_aug, y, theta_true = generate(args.n, args.d, seed=args.seed)
    t0 = time.perf_counter()
    theta, hist, times, used = train(x_aug, y, args.alpha, args.epochs,
                                     backend=args.backend)
    total = time.perf_counter() - t0
    mse, r2 = mse_and_r2(x_aug, y, theta)
    theta_ls = closed_form(x_aug, y)
    print(f"backend usado: {used}")
    print(f"N={args.n}, D={args.d}, alpha={args.alpha}, "
          f"épocas={args.epochs}, seed={args.seed}")
    print(f"  MSE época 1 = {hist[0]:.6f} -> MSE final = {mse:.6f}  "
          f"R² = {r2:.6f}")
    print(f"  max|theta - theta_true| = "
          f"{float(np.max(np.abs(theta - theta_true))):.4f}   "
          f"max|theta - theta_lstsq| = "
          f"{float(np.max(np.abs(theta - theta_ls))):.4f}")
    print(f"  tiempo: {total*1000:.1f} ms total, "
          f"{float(np.mean(times)):.2f} ms/época "
          f"(±{float(np.std(times)):.2f})")
    print(f"  esperado: MSE final ≈ {SIGMA**2} (sigma²), R² > 0.99")


if __name__ == "__main__":
    main()
