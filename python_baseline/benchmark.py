#!/usr/bin/env python3
"""
Benchmark del baseline TensorFlow — Proyecto Final M01 ML 2026-B, Paso 2.

Protocolo (mismo que el proyecto pide para WebGPU):
  N = 10^3, 10^4, 10^5, 10^6 filas
  D = 2, 10, 20, 100 atributos (más el intercepto)
  alpha = 0.1, seed = 42, sigma = 0.1, fp32, misma fórmula que WGSL.

Épocas por caso: 100 para N <= 10^5; 20 para N = 10^6.
Por qué: el coste por época es O(N·D) y con N=10^6, D=100 una época
ya es cara en CPU; 20 épocas bastan para medir el tiempo por época
con estabilidad y para comprobar la convergencia (el MSE ya cae
varios órdenes de magnitud), sin que el benchmark dure horas.
En el Paso 1 la verificación NumPy usó el mismo criterio (50 épocas
para N=10^5).

Cada caso se cronometra así:
  - warm-up: 1 época de prueba (compilación de grafo / inicialización),
    cronometrada por separado y NO incluida en el tiempo por época.
  - tiempo por época: tiempo total de las épocas cronometradas / épocas.
  - transferencia: en TensorFlow CPU no hay transferencia CPU<->GPU;
    se registra como 0 / no aplicable y se explica en benchmark.md.

Salida:
  results/benchmark_results.csv  (una fila por caso)
  results/benchmark_results.json (casos + entorno + historia de MSE)
  plots/*.png                    (tiempo vs N, MSE vs época, tiempo vs D)

Uso:
    python3 benchmark.py
    python3 benchmark.py --quick      # solo 3 casos pequeños, para probar
"""
import argparse
import csv
import json
import os
import platform
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
PLOTS = os.path.join(HERE, "plots")

# (N, D_features, epochs)
CASES = [
    (1000, 2, 100),
    (1000, 10, 100),
    (10000, 2, 100),
    (10000, 10, 100),
    (10000, 20, 100),
    (10000, 100, 100),
    (100000, 10, 100),
    (100000, 20, 100),
    (100000, 100, 50),
    (1000000, 10, 20),
    (1000000, 20, 20),
    (1000000, 100, 20),
]

QUICK_CASES = [
    (1000, 2, 100),
    (10000, 10, 100),
    (100000, 10, 50),
]


def env_info():
    import tensorflow as tf

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count_logical": os.cpu_count(),
        "cpu": platform.processor() or platform.machine(),
        "numpy": np.__version__,
        "tensorflow": tf.__version__,
        "tf_gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
        "tf_cpus": [d.name for d in tf.config.list_physical_devices("CPU")],
        "device": "CPU (sin GPU/CUDA en este entorno)" if not tf.config.list_physical_devices("GPU") else "GPU",
    }


def main():
    ap = argparse.ArgumentParser(description="Benchmark TensorFlow (Paso 2)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cases = QUICK_CASES if args.quick else CASES

    from baseline import generate, metrics, train_tf

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)
    env = env_info()
    print("Entorno:", json.dumps(env, indent=2, ensure_ascii=False))
    print()

    rows = []
    histories = {}
    for n, dfeat, epochs in cases:
        print(f"--- N={n}, D={dfeat}, épocas={epochs} ---", flush=True)
        t_gen0 = time.perf_counter()
        x_aug, y, theta_true = generate(n, dfeat)
        gen_ms = (time.perf_counter() - t_gen0) * 1000.0
        theta, hist, warmup_ms, total_ms, ms_epoch = train_tf(
            x_aug, y, alpha=0.1, epochs=epochs)
        m = metrics(theta, x_aug, y, theta_true)
        row = {
            "backend": "TensorFlow (CPU)",
            "N": n,
            "D_features": dfeat,
            "D_augmented": dfeat + 1,
            "epochs": epochs,
            "alpha": 0.1,
            "seed": 42,
            "sigma": 0.1,
            "dtype": "float32",
            "warmup_ms": round(warmup_ms, 3),
            "data_gen_ms": round(gen_ms, 3),
            "total_train_ms": round(total_ms, 3),
            "ms_per_epoch": round(ms_epoch, 4),
            "mse_epoch_1": round(hist[0], 6),
            "mse_final": round(m["mse_final"], 6),
            "r2": round(m["r2"], 6),
            "max_abs_err_theta_true": round(m["max_abs_err_theta_true"], 5),
            "max_abs_err_theta_lstsq": round(m["max_abs_err_theta_lstsq"], 5),
            "transfer_cpu_gpu_ms": 0.0,
            "transfer_note": "N/A en CPU: no hay transferencia CPU<->GPU",
        }
        rows.append(row)
        histories[f"N{n}_D{dfeat}"] = [round(v, 6) for v in hist]
        print(f"  warm-up {warmup_ms:.2f} ms | {ms_epoch:.3f} ms/época | "
              f"MSE {hist[0]:.4f} -> {m['mse_final']:.6f} | R² {m['r2']:.6f}",
              flush=True)

    csv_path = os.path.join(RESULTS, "benchmark_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json_path = os.path.join(RESULTS, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"environment": env, "cases": rows,
                   "mse_history": histories},
                  f, indent=2, ensure_ascii=False)

    print()
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")

    # Gráficas
    try:
        from plots import make_plots
        make_plots(rows, histories, PLOTS)
        print(f"Gráficas en: {PLOTS}")
    except Exception as e:  # noqa: BLE001 - no bloquear el benchmark
        print(f"[aviso] no se pudieron generar las gráficas: {e}")


if __name__ == "__main__":
    main()
