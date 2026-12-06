#!/usr/bin/env python3
"""Gráficas del Paso 2 a partir de results_python.csv (datos reales).

Genera en results/:
  tiempo_vs_N.png   — ms/época vs N (escala log en ambos ejes), una línea por D
  mse_vs_epoca.png  — MSE vs época, caso representativo N=10000, D=10
  mse_final_vs_D.png — MSE final vs D (media por N)

Uso: python3 plot_results.py
"""
import csv
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def load_rows():
    with open(os.path.join(HERE, "results_python.csv")) as f:
        return [r for r in csv.DictReader(f) if r["status"] == "ok"]


def main():
    os.makedirs(RESULTS, exist_ok=True)
    rows = load_rows()

    # Agregado por (N, D)
    agg = {}
    for r in rows:
        agg.setdefault((int(r["N"]), int(r["D"])), []).append(r)
    keys = sorted(agg)
    ds = sorted({d for _, d in keys})

    # 1. Tiempo por época vs N (log-log)
    plt.figure()
    for d in ds:
        ns = [n for (n, dd) in keys if dd == d]
        ms = [statistics.mean([float(x["ms_per_epoch_mean"])
                               for x in agg[(n, d)]]) for n in ns]
        plt.plot(ns, ms, marker="o", label=f"D={d}")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("N (instancias, escala log)")
    plt.ylabel("ms / época (escala log)")
    plt.title("Tiempo por época vs N — baseline Python (NumPy, fp32)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "tiempo_vs_N.png"), dpi=150)
    plt.close()

    # 2. MSE vs época (caso representativo)
    hist_path = os.path.join(RESULTS, "mse_history.csv")
    if os.path.exists(hist_path):
        epochs, mses = [], []
        with open(hist_path) as f:
            for r in csv.DictReader(f):
                epochs.append(int(r["epoch"]))
                mses.append(float(r["mse"]))
        plt.figure()
        plt.plot(epochs, mses)
        plt.yscale("log")
        plt.xlabel("Época")
        plt.ylabel("MSE (escala log)")
        plt.title("Convergencia del MSE — N=10 000, D=10, α=0.1, seed 42")
        plt.grid(True, which="both", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS, "mse_vs_epoca.png"), dpi=150)
        plt.close()

    # 3. MSE final vs D
    plt.figure()
    for n in sorted({nn for nn, _ in keys}):
        dvals = [d for (nn, d) in keys if nn == n]
        mvals = [statistics.mean([float(x["mse_final"])
                                  for x in agg[(n, d)]]) for d in dvals]
        plt.plot(dvals, mvals, marker="o", label=f"N={n:,}")
    plt.axhline(0.01, color="gray", linestyle="--",
                label="σ² = 0.01 (ruido irreducible)")
    plt.xlabel("D (características)")
    plt.ylabel("MSE final")
    plt.title("MSE final vs D — baseline Python (α=0.1)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "mse_final_vs_D.png"), dpi=150)
    plt.close()
    print("Gráficas escritas en results/: tiempo_vs_N.png, "
          "mse_vs_epoca.png, mse_final_vs_D.png")


if __name__ == "__main__":
    main()
