#!/usr/bin/env python3
"""Gráficas del benchmark — Paso 2.

Lee results/results.csv (o --csv) y genera en plots/:
  1. tiempo_vs_N.png   — ms/época vs N (escala log en ambos ejes),
                         una curva por D, panel izquierdo NumPy y
                         panel derecho TensorFlow (backends separados,
                         nunca promediados entre sí)
  2. mse_vs_epoca.png  — MSE vs época, caso N=10000, D=10, seed 42
                         (results/mse_history.csv)
  3. tiempo_vs_D.png   — ms/época vs D, una curva por N, paneles
                         NumPy / TensorFlow separados

Uso:  python3 plot_results.py [--csv results/results.csv]
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load(csv_path):
    """Devuelve {(backend, N, D): ms/época media} solo de filas 'ok'."""
    agg = defaultdict(list)
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] != "ok":
                continue
            agg[(r["backend"], int(r["N"]), int(r["D"]))].append(
                float(r["ms_per_epoch"]))
    return {k: sum(v) / len(v) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=os.path.join(HERE, "results", "results.csv"))
    args = ap.parse_args()
    plots = os.path.join(HERE, "plots")
    os.makedirs(plots, exist_ok=True)
    data = load(args.csv)

    # 1. Tiempo vs N, paneles por backend.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, backend in zip(axes, ["numpy", "tensorflow"]):
        for d in sorted({d for (b, nn, d) in data if b == backend}):
            ns = sorted(n for (b, n, dd) in data if b == backend and dd == d)
            ax.plot(ns, [data[(backend, n, d)] for n in ns],
                    marker="o", label=f"D={d}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("N (escala log)")
        ax.set_title(f"{'NumPy fp32' if backend == 'numpy' else 'TensorFlow 2.22 CPU'}")
        ax.grid(True, which="both", alpha=0.3); ax.legend()
    axes[0].set_ylabel("ms por época (escala log)")
    fig.suptitle("Tiempo por época vs N")
    fig.tight_layout()
    fig.savefig(os.path.join(plots, "tiempo_vs_N.png"), dpi=150)
    plt.close(fig)

    # 2. MSE vs época.
    hist = os.path.join(HERE, "results", "mse_history.csv")
    if os.path.exists(hist):
        epochs, mses = [], []
        with open(hist, newline="") as f:
            for r in csv.DictReader(f):
                epochs.append(int(r["epoch"])); mses.append(float(r["mse"]))
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, mses, marker="o", markersize=3)
        plt.axhline(0.01, color="red", linestyle="--", label="σ² = 0.010 (ruido)")
        plt.xlabel("Época"); plt.ylabel("MSE")
        plt.title("Convergencia del MSE — N=10000, D=10, α=0.1, seed 42")
        plt.grid(True, alpha=0.3); plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots, "mse_vs_epoca.png"), dpi=150)
        plt.close()

    # 3. Tiempo vs D, paneles por backend.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, backend in zip(axes, ["numpy", "tensorflow"]):
        for n in sorted({n for (b, n, dd) in data if b == backend}):
            ds = sorted(d for (b, nn, d) in data if b == backend and nn == n)
            ax.plot(ds, [data[(backend, n, d)] for d in ds],
                    marker="o", label=f"N={n}")
        ax.set_xlabel("D (número de características)")
        ax.set_title(f"{'NumPy fp32' if backend == 'numpy' else 'TensorFlow 2.22 CPU'}")
        ax.grid(True, alpha=0.3); ax.legend()
    axes[0].set_ylabel("ms por época")
    fig.suptitle("Tiempo por época vs D")
    fig.tight_layout()
    fig.savefig(os.path.join(plots, "tiempo_vs_D.png"), dpi=150)
    plt.close(fig)
    print(f"Gráficas en {plots}/")


if __name__ == "__main__":
    main()
