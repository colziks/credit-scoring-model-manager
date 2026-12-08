"""3D-графики комплексного критерия менеджера: J = L + mu * C.

Вход: CSV с одной строкой на пару порогов (tau, nmax), посчитанный на ВАЛИДАЦИИ:
    tau   - порог по числу дефолтов D (для режима «только CatBoost» поставьте 0,
            для «только TabPFN-2.5» - большое число, больше любого D)
    nmax  - граница N_max
    L     - суммарная по режимам ошибка I рода (формула 5), доля, не проценты
    C     - относительная стоимость вычислений (формула 6), у «только TabPFN-2.5» C = 1
Запуск:
    python plot_manager_3d.py grid.csv --mu 0.02 --out figures/fig_3d
Создаёт fig_3d_surface.png (J по (tau, N_max), минимум отмечен) и
fig_3d_pareto.png (точки сетки в осях C, L, J; режимы выделены).
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--mu", type=float, default=0.02)
    ap.add_argument("--out", default="fig_3d")
    a = ap.parse_args()

    g = pd.read_csv(a.grid)
    g["J"] = g["L"] + a.mu * g["C"]
    taus = sorted(g["tau"].unique())
    nmaxs = sorted(g["nmax"].unique())
    # при плато берётся средняя по порядку возрастания tau точка (как в статье)
    ties = g[g["J"] <= g["J"].min() + 1e-9].sort_values(["tau", "nmax"]).reset_index(drop=True)
    best = ties.loc[len(ties) // 2]
    print(f"mu={a.mu}: min J={best.J:.4f} при tau={best.tau}, N_max={best.nmax} "
          f"(L={best.L:.4f}, C={best.C:.3f})")
    # плато: сколько точек отличается от минимума меньше чем на 0,0005
    print("точек в пределах 0,0005 от минимума (плато):", int((g.J - best.J < 5e-4).sum()))

    FS, TS = 7, 6  # размеры шрифтов под ширину колонки статьи (~8,6 см)

    # --- 1. поверхность J(tau, N_max) ---
    X, Y = np.meshgrid(range(len(taus)), range(len(nmaxs)))
    Z = np.full(X.shape, np.nan)
    for _, r in g.iterrows():
        Z[nmaxs.index(r.nmax), taus.index(r.tau)] = r.J
    fig = plt.figure(figsize=(3.6, 3.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z * 100, cmap="viridis", alpha=0.9, edgecolor="k", linewidth=0.15)
    bx, by, bz = taus.index(best.tau), nmaxs.index(best.nmax), best.J * 100
    top = np.nanmax(Z) * 100
    ax.plot([bx, bx], [by, by], [bz, top], color="red", lw=1, ls="--")
    ax.scatter([bx], [by], [top], color="red", s=22, depthshade=False,
               label=f"минимум J: τ = {best.tau:g}, N_max = {best.nmax:g}")
    step = max(1, len(taus) // 5)
    ax.set_xticks(range(0, len(taus), step))
    ax.set_xticklabels([f"{taus[i]:g}" for i in range(0, len(taus), step)], fontsize=TS)
    ax.set_yticks(range(len(nmaxs)))
    ax.set_yticklabels([f"{n:g}" for n in nmaxs], fontsize=TS)
    ax.tick_params(axis="z", labelsize=TS, pad=1)
    ax.tick_params(axis="x", pad=-3)
    ax.tick_params(axis="y", pad=-3)
    ax.set_xlabel("порог τ", fontsize=FS, labelpad=1)
    ax.set_ylabel("N_max", fontsize=FS, labelpad=1)
    ax.set_zlabel("J, %", fontsize=FS, labelpad=6)
    ax.set_title(f"J = L + μC, μ = {a.mu:g}", fontsize=FS, pad=-2)
    ax.legend(loc="upper left", fontsize=TS, frameon=False, bbox_to_anchor=(-0.05, 0.98))
    fig.subplots_adjust(left=0.0, right=0.88, bottom=0.07, top=0.95)
    fig.savefig(a.out + "_surface.png", dpi=300)
    plt.close(fig)

    # --- 2. точки сетки в осях (C, L, J) ---
    fig = plt.figure(figsize=(3.6, 3.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(g.C, g.L * 100, g.J * 100, c="lightgray", s=8, label="пары (τ, N_max)")
    only_cb = g[g.tau <= g.tau.min()]
    only_tab = g[(g.tau >= g.tau.max()) & (g.nmax >= g.nmax.max())]
    for sub, col, lab in ((only_cb, "tab:blue", "только CatBoost"),
                          (only_tab, "tab:orange", "только TabPFN-2.5")):
        ax.scatter(sub.C, sub.L * 100, sub.J * 100, c=col, s=26, label=lab)
    ax.scatter([best.C], [best.L * 100], [best.J * 100], c="red", s=34, label="минимум J")
    ax.tick_params(labelsize=TS)
    ax.set_xlabel("затраты C", fontsize=FS, labelpad=1)
    ax.set_ylabel("ошибка I рода L, %", fontsize=FS, labelpad=1)
    ax.set_zlabel("J, %", fontsize=FS, labelpad=6)
    ax.set_title(f"μ = {a.mu:g}", fontsize=FS, pad=-2)
    ax.legend(fontsize=TS, loc="upper left", frameon=False, bbox_to_anchor=(-0.05, 0.98))
    fig.subplots_adjust(left=0.0, right=0.88, bottom=0.07, top=0.95)
    fig.savefig(a.out + "_pareto.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
