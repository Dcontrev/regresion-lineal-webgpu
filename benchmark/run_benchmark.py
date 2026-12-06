#!/usr/bin/env python3
"""
Benchmark reproducible — Paso 2, M01 ML 2026-B.

Rejilla (misma que el proyecto):
  N = 1 000, 10 000, 100 000 (100 épocas) y 1 000 000 (50 épocas, D=2/10/20;
  D=100 a N=1e6 se omite: la matriz X es ~404 MB y no cabe en la RAM de
  esta VM — queda marcado como 'omitido' en results.csv)
  NOTA: con 20 épocas N=1e6 NO convergía (MSE 0.06-0.19, R²<0.99); con
  50 épocas sí llega a MSE≈0.010. 20 épocas solo miden tiempo, no
  convergencia, así que la rejilla usa 50.
  D = 2, 10, 20, 100
  alpha = 0.1, fp32, seeds 42/43/44 (3 repeticiones por caso)
  warm-up: 3 épocas sin medir, antes de cada entrenamiento.

Backends: intenta TensorFlow y PyTorch si están instalados; si no, usa
NumPy fp32 (misma fórmula) y lo registra en la columna 'backend'.
La solución cerrada (lstsq, float64) se calcula como referencia en
todos los casos con N <= 100 000 (para N=1e6 también se calcula, es
una sola factorización; si falla por memoria, se marca como n/a).

Salidas:
  results/results.csv   — una fila por repetición, con todas las métricas
  results/mse_history.csv — MSE por época del caso N=10000, D=10, seed 42
  results/summary.csv   — media por caso (N, D, backend)

Uso:
    python3 run_benchmark.py              # rejilla completa
    python3 run_benchmark.py --quick      # 4 casos pequeños
    python3 run_benchmark.py --backend numpy   # forzar NumPy
"""
import argparse
import csv
import gc
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_data import generate  # noqa: E402
from train_numpy import train_numpy  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

GRID_FULL = [
    # (N, D, épocas)
    (1000, 2, 100), (1000, 10, 100), (1000, 20, 100), (1000, 100, 100),
    (10000, 2, 100), (10000, 10, 100), (10000, 20, 100), (10000, 100, 100),
    (100000, 2, 100), (100000, 10, 100), (100000, 20, 100),
    (100000, 100, 100),
    (1000000, 2, 50), (1000000, 10, 50), (1000000, 20, 50),
    # (1000000, 100, 20) omitido: ~404 MB de X, fuera de la RAM de esta VM
]
GRID_QUICK = [(1000, 10, 100), (10000, 10, 100), (10000, 100, 100),
              (100000, 10, 100)]


def detect_backends(requested):
    """Devuelve lista de (nombre, función_train) disponibles, en orden."""
    backends = []
    if requested in ("all", "tensorflow"):
        try:
            from train_tf import train_tf
            backends.append(("tensorflow", train_tf))
        except SystemExit as e:
            print(f"[aviso] TensorFlow no disponible: {str(e).splitlines()[0]}")
    if requested in ("all", "torch"):
        try:
            from train_torch import train_torch
            backends.append(("torch", train_torch))
        except SystemExit as e:
            print(f"[aviso] PyTorch no disponible: {str(e).splitlines()[0]}")
    if requested in ("all", "numpy"):
        backends.append(("numpy", train_numpy))
    if not backends:
        backends.append(("numpy", train_numpy))
    return backends


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backend", default="all",
                    choices=["all", "numpy", "tensorflow", "torch"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.1)
    args = ap.parse_args()

    grid = GRID_QUICK if args.quick else GRID_FULL
    backends = detect_backends(args.backend)
    print(f"Python {platform.python_version()}  NumPy {np.__version__}  "
          f"CPU: {os.cpu_count()} núcleos  backends: "
          f"{[b[0] for b in backends]}")
    print(f"Rejilla: {len(grid)} casos x {args.reps} reps "
          f"x {len(backends)} backend(s)")

    rows = []
    mse_history_saved = False
    t_start = time.perf_counter()
    for n, dfeat, epochs in grid:
        for name, train_fn in backends:
            for rep in range(args.reps):
                seed = 42 + rep
                x_aug, y, theta_true = generate(n, dfeat, seed)
                res = train_fn(x_aug, y, args.alpha, epochs)
                try:
                    theta_ls, *_ = np.linalg.lstsq(
                        x_aug.astype(np.float64), y.astype(np.float64),
                        rcond=None)
                    err_ls = float(np.max(np.abs(res["theta"] - theta_ls)))
                    mse_ls = float(np.mean(
                        (x_aug @ theta_ls.astype(np.float32) - y).astype(np.float64) ** 2))
                except Exception:
                    err_ls, mse_ls = float("nan"), float("nan")
                row = {
                    "N": n, "D": dfeat, "rep": rep, "seed": seed,
                    "epochs": epochs, "alpha": args.alpha,
                    "backend": name,
                    "warmup_ms": res["warmup_ms"],
                    "ms_per_epoch": res["ms_per_epoch"],
                    "ms_per_epoch_total": res["total_ms"],
                    "mse_epoch_1": res["mse_history"][0],
                    "mse_final": res["mse_final"],
                    "mse_lstsq": mse_ls,
                    "r2_final": res["r2"],
                    "max_err_true": float(np.max(np.abs(res["theta"] - theta_true))),
                    "max_err_lstsq": err_ls,
                    "status": "ok" if res["mse_final"] < 0.05 and res["r2"] > 0.99 else "revisar",
                }
                rows.append(row)
                print(f"[{name}] N={n:>7} D={dfeat:>3} rep={rep} "
                      f"ms/época={res['ms_per_epoch']:8.3f}  "
                      f"MSE={res['mse_final']:.6f}  R²={res['r2']:.6f}  "
                      f"{row['status']}")
                if (not mse_history_saved and n == 10000 and dfeat == 10
                        and rep == 0):
                    with open(os.path.join(OUT, "mse_history.csv"), "w",
                              newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["epoch", "mse"])
                        for i, m in enumerate(res["mse_history"], 1):
                            w.writerow([i, m])
                    mse_history_saved = True
                del x_aug, y, res
                gc.collect()
    print(f"Tiempo total del benchmark: {time.perf_counter() - t_start:.1f} s")

    # Caso omitido, registrado explícitamente (no inventado).
    rows.append({"N": 1000000, "D": 100, "rep": "", "seed": "",
                 "epochs": 50, "alpha": args.alpha, "backend": "numpy",
                 "warmup_ms": "", "ms_per_epoch": "", "ms_per_epoch_total": "",
                 "mse_epoch_1": "", "mse_final": "", "mse_lstsq": "",
                 "r2_final": "", "max_err_true": "", "max_err_lstsq": "",
                 "status": "omitido: X ~404 MB, fuera de la RAM de esta VM"})

    fields = ["N", "D", "rep", "seed", "epochs", "alpha", "backend",
              "warmup_ms", "ms_per_epoch", "ms_per_epoch_total",
              "mse_epoch_1", "mse_final", "mse_lstsq", "r2_final",
              "max_err_true", "max_err_lstsq", "status"]
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Resumen agregado (media por caso).
    import collections
    agg = collections.defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            agg[(r["N"], r["D"], r["backend"])].append(r)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "D", "backend", "epochs", "n_reps",
                    "ms_per_epoch_mean", "ms_per_epoch_std",
                    "mse_final_mean", "r2_final_mean",
                    "max_err_lstsq_mean", "warmup_ms_mean"])
        for (n, dfeat, backend), rs in sorted(agg.items()):
            w.writerow([n, dfeat, backend, rs[0]["epochs"], len(rs),
                        float(np.mean([r["ms_per_epoch"] for r in rs])),
                        float(np.std([r["ms_per_epoch"] for r in rs])),
                        float(np.mean([r["mse_final"] for r in rs])),
                        float(np.mean([r["r2_final"] for r in rs])),
                        float(np.mean([r["max_err_lstsq"] for r in rs])),
                        float(np.mean([r["warmup_ms"] for r in rs]))])
    print(f"Resultados en {OUT}/results.csv y {OUT}/summary.csv "
          f"({len(rows)} filas, {sum(1 for r in rows if r['status']=='ok')} ok)")


if __name__ == "__main__":
    main()
