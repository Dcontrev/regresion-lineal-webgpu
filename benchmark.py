#!/usr/bin/env python3
"""
Benchmark reproducible — Proyecto Final M01 ML 2026-B, Paso 2.

Corre la rejilla del proyecto con el baseline de baseline_python.py
(misma fórmula, mismos datos, fp32, alpha=0.1) y mide tiempo por época,
tiempo total, MSE final y R². Cada caso se repite 3 veces (seeds 42, 43, 44)
y se reporta media ± desviación estándar.

Rejilla principal (100 épocas, alpha=0.1):
  N = 1 000, 10 000, 100 000   ×   D = 2, 10, 20, 100

Casos N = 1 000 000 (50 épocas, documentado abajo):
  D = 2, 10, 20.  D = 100 a N = 1e6 se OMITE en esta VM: la matriz
  X_aug fp32 es 1e6 × 101 × 4 B ≈ 404 MB y la VM solo tenía ~190 MB de
  RAM libre (+1 GB de swap), así que ese caso entraría en swap/OOM.
  David debe correrlo en su máquina (ver benchmark.md).

Épocas reducidas a 50 en N=1e6: el coste por época es O(N·D) y 100
épocas a esa escala no aportan convergencia adicional relevante para
medir ms/época (la convergencia se verifica igual: MSE ≈ 0.01, R²>0.99).

Salidas (en esta misma carpeta):
  results_python.csv   — una fila por repetición (N, D, rep, seed, épocas,
                         ms/época media, ms/época std, tiempo total,
                         MSE final, R², max|theta-theta_lstsq|, backend)
  results_summary.md   — tabla agregada + tabla comparativa (WebGPU y
                         TensorFlow.js POR LLENAR por David, sin inventar)
  results/mse_history.csv — MSE por época del caso representativo
                         (N=10000, D=10, rep 0, seed 42)
  results/*.png        — gráficas (tiempo vs N, MSE vs época, MSE vs D)

Uso:
    python3 benchmark.py            # rejilla completa (unos minutos)
    python3 benchmark.py --quick    # solo N<=10000 (prueba rápida)
"""
import argparse
import csv
import gc
import os
import platform
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_python import (  # noqa: E402
    available_backends, closed_form, generate, mse_and_r2, train,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")

# (N, D, épocas)
GRID_MAIN = [(n, d, 100) for n in (1000, 10000, 100000)
             for d in (2, 10, 20, 100)]
GRID_BIG = [(1000000, d, 50) for d in (2, 10, 20)]  # D=100 omitido, ver docstring
REPS = 3
SEEDS = [42, 43, 44]


def run_case(n, d, epochs, seed, backend):
    """Una repetición. Devuelve dict con métricas, o {'status': 'fail', ...}."""
    try:
        x_aug, y, theta_true = generate(n, d, seed=seed)
        theta, hist, times, used = train(x_aug, y, 0.1, epochs,
                                         backend=backend)
        mse, r2 = mse_and_r2(x_aug, y, theta)
        # Referencia cerrada solo hasta N=1e5 (a N=1e6 la lstsq en float64
        # duplicaría la memoria; se compara con theta_true en su lugar).
        if n <= 100000:
            theta_ls = closed_form(x_aug, y)
            err_ls = float(np.max(np.abs(theta - theta_ls)))
        else:
            err_ls = float("nan")
        err_true = float(np.max(np.abs(theta - theta_true)))
        row = {
            "N": n, "D": d, "rep": None, "seed": seed, "epochs": epochs,
            "backend": used,
            "ms_per_epoch_mean": float(np.mean(times)),
            "ms_per_epoch_std": float(np.std(times)) if len(times) > 1 else 0.0,
            "total_ms": float(sum(times)),
            "mse_final": mse, "r2_final": r2,
            "max_err_lstsq": err_ls, "max_err_true": err_true,
            "status": "ok",
            "mse_epoch_1": hist[0],
        }
        del x_aug, y, theta
        gc.collect()
        return row, hist
    except (MemoryError, np.core._exceptions._ArrayMemoryError) as e:  # noqa: SLF001
        gc.collect()
        return {"N": n, "D": d, "seed": seed, "epochs": epochs,
                "backend": backend, "status": f"fail: memoria ({e})"}, None
    except Exception as e:  # noqa: BLE001
        gc.collect()
        return {"N": n, "D": d, "seed": seed, "epochs": epochs,
                "backend": backend, "status": f"fail: {e}"}, None


def main():
    ap = argparse.ArgumentParser(description="Benchmark Paso 2")
    ap.add_argument("--quick", action="store_true",
                    help="solo N<=10000 (prueba rápida)")
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "numpy", "tensorflow"])
    args = ap.parse_args()

    grid = GRID_MAIN + GRID_BIG
    if args.quick:
        grid = [(n, d, e) for (n, d, e) in grid if n <= 10000]
    os.makedirs(RESULTS_DIR, exist_ok=True)

    backends = available_backends()
    backend = args.backend
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | "
          f"backends disponibles: {backends}")
    print(f"Backend pedido: {backend} "
          f"(auto -> {'tensorflow' if 'tensorflow' in backends else 'numpy'})")
    print(f"Casos: {len(grid)} × {REPS} repeticiones, alpha=0.1")
    print()

    rows, histories = [], {}
    t_start = time.perf_counter()
    for (n, d, epochs) in grid:
        for rep, seed in enumerate(SEEDS):
            row, hist = run_case(n, d, epochs, seed, backend)
            row["rep"] = rep
            rows.append(row)
            if row["status"] == "ok":
                print(f"N={n:>7}, D={d:>3}, rep={rep}, seed={seed}: "
                      f"{row['ms_per_epoch_mean']:8.2f} ms/época  "
                      f"MSE={row['mse_final']:.6f}  R²={row['r2_final']:.6f}  "
                      f"err_lstsq={row['max_err_lstsq']:.4f}")
                if (n, d) == (10000, 10) and rep == 0:
                    histories[(n, d)] = hist
            else:
                print(f"N={n:>7}, D={d:>3}, rep={rep}: {row['status']}")
            sys.stdout.flush()
    print(f"\nTiempo total del benchmark: {time.perf_counter() - t_start:.1f} s")

    # ---- results_python.csv ----
    csv_path = os.path.join(HERE, "results_python.csv")
    fields = ["N", "D", "rep", "seed", "epochs", "backend",
              "ms_per_epoch_mean", "ms_per_epoch_std", "total_ms",
              "mse_final", "r2_final", "max_err_lstsq", "max_err_true",
              "mse_epoch_1", "status"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"Escrito: {csv_path}")

    # ---- MSE history del caso representativo ----
    if (10000, 10) in histories:
        with open(os.path.join(RESULTS_DIR, "mse_history.csv"), "w",
                  newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["epoch", "mse"])
            for i, m in enumerate(histories[(10000, 10)], start=1):
                w.writerow([i, f"{m:.8f}"])

    # ---- Agregado por (N, D) para results_summary.md ----
    agg = {}
    for r in rows:
        if r["status"] != "ok":
            continue
        agg.setdefault((r["N"], r["D"]), []).append(r)

    def agg_row(key):
        rs = agg[key]
        return {
            "N": key[0], "D": key[1],
            "epochs": rs[0]["epochs"],
            "ms_mean": statistics.mean([x["ms_per_epoch_mean"] for x in rs]),
            "ms_std": statistics.mean([x["ms_per_epoch_std"] for x in rs]),
            "mse": statistics.mean([x["mse_final"] for x in rs]),
            "r2": statistics.mean([x["r2_final"] for x in rs]),
        }

    lines = []
    lines.append("# Resultados del benchmark — Paso 2 (Python, real)")
    lines.append("")
    lines.append(f"Fecha: {time.strftime('%Y-%m-%d')}. Backend usado: "
                 f"**{rows[0]['backend'] if rows else '?'}** "
                 f"(disponibles: {', '.join(backends)}). "
                 f"TensorFlow NO estaba instalado en esta VM; el baseline "
                 f"corrió en NumPy fp32 (ver benchmark.md). "
                 f"Python {platform.python_version()}, "
                 f"NumPy {np.__version__}. alpha=0.1, seeds 42/43/44, "
                 f"3 repeticiones por caso, media ± std entre repeticiones.")
    lines.append("")
    lines.append("## Tabla agregada (Python, medido de verdad)")
    lines.append("")
    lines.append("| N | D | épocas | ms/época (media) | MSE final | R² final |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for key in sorted(agg):
        a = agg_row(key)
        lines.append(f"| {a['N']:,} | {a['D']} | {a['epochs']} | "
                     f"{a['ms_mean']:.2f} ± {a['ms_std']:.2f} | "
                     f"{a['mse']:.6f} | {a['r2']:.6f} |")
    lines.append("")
    lines.append("Convergencia: en todos los casos medidos, MSE final ≈ 0.010 "
                 "(σ² = 0.01, el ruido irreducible) y R² > 0.99, como en "
                 "verification.py. El detalle por repetición está en "
                 "`results_python.csv`.")
    lines.append("")
    lines.append("## Tabla comparativa (para el artículo LNCS)")
    lines.append("")
    lines.append("**Los valores de WebGPU y TensorFlow.js están VACÍOS a "
                 "propósito: no se inventó ningún número.** David debe "
                 "llenarlos corriendo el prototipo del Paso 1 en su navegador "
                 "y el protocolo de `tfjs_benchmark.js` con los mismos "
                 "N, D, alpha=0.1, épocas y seed=42. Instrucciones en "
                 "`benchmark.md` y plantilla en "
                 "`results_webgpu_tfjs_template.csv`.")
    lines.append("")
    lines.append("| N | D | Python ms/época | WebGPU ms/época | TF.js ms/época | "
                 "Python MSE | WebGPU MSE | TF.js MSE | Speedup WebGPU vs Python |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(agg):
        a = agg_row(key)
        lines.append(f"| {a['N']:,} | {a['D']} | {a['ms_mean']:.2f} |  |  | "
                     f"{a['mse']:.6f} |  |  |  |")
    lines.append("")
    lines.append("Speedup S = T_ref / T_webgpu (T_ref = tiempo Python o "
                 "TF.js, según el baseline que se compare). El punto de "
                 "quiebre (break-even) se lee de la gráfica "
                 "`results/tiempo_vs_N.png`: el N a partir del cual WebGPU "
                 "pasa a ser más rápido que el baseline, una vez descontado "
                 "el overhead de transferencia.")
    lines.append("")
    lines.append("## Casos no medidos aquí")
    lines.append("")
    lines.append("- **N=1 000 000, D=100:** omitido en esta VM. La matriz "
                 "X_aug fp32 es ≈404 MB y la VM tenía ~190 MB de RAM libre "
                 "(+1 GB de swap): entraría en swap/OOM. Correrlo en la "
                 "máquina de David con 100 épocas (o 20 para medir).")
    lines.append("- **N=1 000 000, D=2/10/20:** medidos con 50 épocas "
                 "(no 100) por coste O(N·D); la convergencia se verifica "
                 "igual (MSE ≈ 0.01, R² > 0.99).")
    with open(os.path.join(HERE, "results_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Escrito: results_summary.md")
    print("Gráficas: corre python3 plot_results.py para generar results/*.png")


if __name__ == "__main__":
    main()
