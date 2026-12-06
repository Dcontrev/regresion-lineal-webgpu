#!/usr/bin/env python3
"""
Baseline 1 — TensorFlow (Python, CPU/CUDA) — Paso 2, M01 ML 2026-B.

Regresión lineal con descenso de gradiente, MISMA fórmula que el Paso 1
(WebGPU/WGSL) y que verification.py:

    theta := theta - (alpha / m) * X^T (X theta - y)      fp32, alpha = 0.1

El gradiente se escribe a mano con operaciones TensorFlow (tf.matmul),
NO con un optimizador de alto nivel (nada de Adam/SGD de keras): la
única diferencia con el baseline NumPy es la librería que ejecuta las
multiplicaciones de matrices, que es justo lo que se quiere comparar.

Si TensorFlow no está instalado, el script termina con un mensaje claro
y código de salida 2 — NO inventa tiempos. En ese caso, usa
train_numpy.py, que ejecuta la misma fórmula y los mismos datos.

Uso:
    python3 train_tf.py --n 10000 --d 10 --epochs 100 --alpha 0.1
    python3 train_tf.py --n 100000 --d 20 --epochs 100 --reps 3
"""
import argparse
import time

import numpy as np

try:
    import tensorflow as tf
except ImportError as exc:  # pragma: no cover - ruta documentada
    raise SystemExit(
        "ERROR: TensorFlow no está instalado en este entorno.\n"
        "Instálalo con:  pip install -r requirements.txt\n"
        "  (o 'pip install tensorflow' para GPU NVIDIA, 'pip install "
        "tensorflow-cpu' para CPU).\n"
        "Mientras tanto, el baseline verificado con la misma fórmula es "
        "train_numpy.py (NumPy fp32). No se reportan tiempos de "
        "TensorFlow sin haberlo ejecutado."
    ) from exc

from generate_data import generate, true_theta  # noqa: E402


def train_tf(x_aug, y, alpha=0.1, epochs=100, warmup=3):
    """Un entrenamiento completo. Devuelve dict con métricas y MSE/época."""
    n, d = x_aug.shape
    # Tensores fp32; theta empieza en cero, como en WGSL y en NumPy.
    x_t = tf.constant(x_aug, dtype=tf.float32)
    y_t = tf.constant(y, dtype=tf.float32)
    theta = tf.Variable(tf.zeros(d, dtype=tf.float32))

    def step():
        with tf.GradientTape() as tape:
            pred = tf.linalg.matvec(x_t, theta)
            # MSE/2 -> su gradiente es exactamente X^T resid / N.
            loss = tf.reduce_mean(tf.square(pred - y_t)) / 2.0
        grad = tape.gradient(loss, theta)
        theta.assign_sub(alpha * grad)
        return loss

    # Warm-up: compila el grafo / inicializa; no se mide.
    t0 = time.perf_counter()
    for _ in range(warmup):
        step()
    warmup_ms = (time.perf_counter() - t0) * 1000.0

    history = []
    t0 = time.perf_counter()
    for _ in range(epochs):
        loss = step()
        history.append(float(loss) * 2.0)  # MSE (no MSE/2)
    total_ms = (time.perf_counter() - t0) * 1000.0

    theta_np = theta.numpy().astype(np.float32)
    pred = x_aug @ theta_np
    resid = pred - y
    mse_final = float(np.mean(resid.astype(np.float64) ** 2))
    r2 = 1.0 - mse_final / float(np.var(y))
    return {
        "theta": theta_np,
        "mse_history": history,
        "mse_final": mse_final,
        "r2": r2,
        "ms_per_epoch": total_ms / epochs,
        "total_ms": total_ms,
        "warmup_ms": warmup_ms,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--d", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()

    print(f"TensorFlow {tf.__version__}  "
          f"GPUs visibles: {[d.name for d in tf.config.list_physical_devices('GPU')]}")
    for rep in range(args.reps):
        x_aug, y, theta_true = generate(args.n, args.d, args.seed + rep)
        res = train_tf(x_aug, y, args.alpha, args.epochs)
        theta_ls, *_ = np.linalg.lstsq(x_aug.astype(np.float64),
                                       y.astype(np.float64), rcond=None)
        print(f"[TF rep {rep}] N={args.n} D={args.d} épocas={args.epochs} "
              f"warmup={res['warmup_ms']:.1f} ms  "
              f"ms/época={res['ms_per_epoch']:.3f}  "
              f"MSE final={res['mse_final']:.6f}  R²={res['r2']:.6f}  "
              f"max|θ−θ_true|={np.max(np.abs(res['theta']-theta_true)):.4f}  "
              f"max|θ−θ_lstsq|={np.max(np.abs(res['theta']-theta_ls)):.4f}")


if __name__ == "__main__":
    main()
