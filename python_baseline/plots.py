#!/usr/bin/env python3
"""Gráficas del benchmark TensorFlow (Paso 2).

1. Tiempo por época vs N (log-log), una curva por D.
2. MSE vs época para un caso representativo (N=10000, D=10).
3. Tiempo por época vs D (N=10000 fijo).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def make_plots(rows, histories, outdir):
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"font.size": 11})

    # 1. ms/época vs N, por D
    fig, ax = plt.subplots(figsize=(8, 5))
    for d in sorted({r["D_features"] for r in rows}):
        pts = sorted([(r["N"], r["ms_per_epoch"]) for r in rows
                      if r["D_features"] == d])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker="o", label=f"D={d}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N (número de instancias, escala log)")
    ax.set_ylabel("Tiempo por época (ms, escala log)")
    ax.set_title("TensorFlow (CPU): tiempo por época vs N")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "tiempo_vs_N.png"), dpi=150)
    plt.close(fig)

    # 2. MSE vs época, caso representativo
    key = "N10000_D10"
    if key in histories:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(1, len(histories[key]) + 1), histories[key])
        ax.set_yscale("log")
        ax.set_xlabel("Época")
        ax.set_ylabel("MSE (escala log)")
        ax.set_title("TensorFlow (CPU): MSE vs época (N=10000, D=10, α=0.1)")
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "mse_vs_epoca.png"), dpi=150)
        plt.close(fig)

    # 3. ms/época vs D, N=10000 fijo
    pts = sorted([(r["D_features"], r["ms_per_epoch"]) for r in rows
                  if r["N"] == 10000])
    if pts:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o")
        ax.set_xlabel("D (número de atributos)")
        ax.set_ylabel("Tiempo por época (ms)")
        ax.set_title("TensorFlow (CPU): tiempo por época vs D (N=10000)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "tiempo_vs_D.png"), dpi=150)
        plt.close(fig)
