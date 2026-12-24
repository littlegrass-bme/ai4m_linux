#!/usr/bin/env python3
"""Generate Fig 2: Arrhenius diffusion comparison (300 DPI, green-free Okabe-Ito palette)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KB_EV_K = 8.617333262e-5

# Green-free Okabe-Ito palette
C_SKY = "#56B4E9"        # ORB-v3 zero-shot (100 ps)
C_VERMILION = "#D55E00"  # 3-model committee ablation (50 ps)
C_PURPLE = "#CC79A7"     # PET-OMAT-S zero-shot (100 ps)
C_BLUE = "#0072B2"       # MACE-OMAT-0 anti-forgetting FT s4_low_lr_short (100 ps)
C_NAVY = "#1F3A5F"
C_BAND = "#B8C0C8"       # Muted light gray reference slope band

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
OUT_PATH = BASE_DIR / "figures" / "fig2_arrhenius_diffusion.png"


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "axes.titlesize": 13.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.2,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 8.9,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CCCCCC",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.grid": True,
        "grid.color": "#E2E6EA",
        "grid.linewidth": 0.7,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
    })


def load_antishake_series(anti_json: Path, key: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    data = json.loads(anti_json.read_text(encoding="utf-8"))
    arr = data["antishake"][key]["arrhenius"]
    temps = sorted(arr["temperatures"], key=lambda x: int(x["temp_k"]))
    xs = np.array([1000.0 / float(t["temp_k"]) for t in temps], dtype=np.float64)
    ys = np.array([math.log(float(t["D_cm2_s"]) * 1e5) for t in temps], dtype=np.float64)
    return xs, ys, float(arr["Ea_eV"]), float(arr["arrhenius_r2"])


def load_stage4_series(md_json: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    data = json.loads(md_json.read_text(encoding="utf-8"))
    runs = sorted(data["runs"], key=lambda x: int(x["temp_k"]))
    xs = np.array([1000.0 / float(r["temp_k"]) for r in runs], dtype=np.float64)
    d_mid = np.array([float(r["D_1e5_cm2_s"]) for r in runs], dtype=np.float64)
    d_lo = np.array([float(r["sens_min_1e5"]) for r in runs], dtype=np.float64)
    d_hi = np.array([float(r["sens_max_1e5"]) for r in runs], dtype=np.float64)
    ys = np.log(d_mid)
    yerr_lo = ys - np.log(d_lo)
    yerr_hi = np.log(d_hi) - ys
    yerr = np.vstack([yerr_lo, yerr_hi])
    arr = data["arrhenius"]
    return xs, ys, yerr, float(arr["Ea_eV"]), float(arr["r2"])


def main() -> None:
    setup_style()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    anti_json = ROOT_DIR / "antishake_summary.json"
    orb_x, orb_y, orb_ea, orb_r2 = load_antishake_series(anti_json, "s3_ft_single")
    com_x, com_y, com_ea, com_r2 = load_antishake_series(anti_json, "s3_ft_committee")
    pet_x, pet_y, pet_err, pet_ea, pet_r2 = load_stage4_series(BASE_DIR / "out_stage4_md" / "pet_omat_s_zs" / "stage4_md_summary.json")
    s4_x, s4_y, s4_err, s4_ea, s4_r2 = load_stage4_series(BASE_DIR / "out_stage4_md" / "s4_low_lr_short" / "stage4_md_summary.json")

    fig, ax = plt.subplots(figsize=(9.6, 5.9), dpi=300)

    # Light-gray literature AIMD slope reference band (Ea = 0.17–0.24 eV)
    x_grid = np.linspace(0.73, 1.47, 100)
    x_ref = float(1000.0 / 1300.0)
    y_anchor = float(np.mean([orb_y[3], pet_y[3], s4_y[3]]))
    y_low = y_anchor - (0.24 / (1000.0 * KB_EV_K)) * (x_grid - x_ref)
    y_high = y_anchor - (0.17 / (1000.0 * KB_EV_K)) * (x_grid - x_ref)
    ax.fill_between(
        x_grid,
        y_low,
        y_high,
        color=C_BAND,
        alpha=0.28,
        label="文献 LGPS AIMD 斜率参考带 (Ea=0.17–0.24 eV)",
        zorder=1,
    )
    ax.plot(x_grid, y_low, color="#8A949E", linestyle=":", linewidth=1.0, zorder=1)
    ax.plot(x_grid, y_high, color="#8A949E", linestyle=":", linewidth=1.0, zorder=1)

    # 1) ORB-v3 zero-shot (100 ps)
    ax.plot(
        orb_x,
        orb_y,
        color=C_SKY,
        marker="o",
        markersize=7.0,
        linewidth=2.2,
        label=f"ORB-v3 原始 (100 ps): Ea={orb_ea:.3f} eV, R²={orb_r2:.3f}",
        zorder=4,
    )

    # 2) 3-model committee ablation (50 ps)
    ax.plot(
        com_x,
        com_y,
        color=C_VERMILION,
        marker="s",
        markersize=6.8,
        linewidth=2.0,
        linestyle="--",
        label=f"三模型强行融合 (50 ps, 反面消融): Ea={com_ea:.3f} eV, R²={com_r2:.3f}",
        zorder=3,
    )

    # 3) PET-OMAT-S zero-shot (100 ps) with multi-window sensitivity error bars
    ax.errorbar(
        pet_x,
        pet_y,
        yerr=pet_err,
        color=C_PURPLE,
        marker="D",
        markersize=6.2,
        linewidth=2.0,
        elinewidth=1.3,
        capsize=3.5,
        label=f"PET-OMAT-S 原始 (100 ps): Ea={pet_ea:.3f} eV, R²={pet_r2:.3f}",
        zorder=4,
    )

    # 4) MACE-OMAT-0 anti-forgetting FT s4_low_lr_short (100 ps)
    ax.errorbar(
        s4_x,
        s4_y,
        yerr=s4_err,
        color=C_BLUE,
        marker="^",
        markersize=7.2,
        linewidth=2.3,
        elinewidth=1.3,
        capsize=3.5,
        label=f"MACE-OMAT-0 防遗忘微调 s4_low_lr_short (100 ps): Ea={s4_ea:.3f} eV, R²={s4_r2:.3f}",
        zorder=5,
    )

    ax.set_xlim(0.73, 1.47)
    ax.set_ylim(-0.62, 2.25)
    ax.set_xlabel("1000 / T (K$^{-1}$)")
    ax.set_ylabel("ln(D / 10$^{-5}$ cm$^2$·s$^{-1}$)")
    ax.set_title("Arrhenius 扩散对比：单模型防遗忘微调与零样本强基座均优于强行融合", pad=28)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Top temperature axis ticks: 1300 / 1100 / 900 / 700 K
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    t_ticks = [1300, 1100, 900, 700]
    ax_top.set_xticks([1000.0 / t for t in t_ticks])
    ax_top.set_xticklabels([f"{t} K" for t in t_ticks], fontsize=9.8, fontweight="bold", color=C_NAVY)
    ax_top.tick_params(axis="x", pad=3)
    ax_top.spines["right"].set_visible(False)

    ax.legend(loc="lower left", fontsize=8.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC")

    fig.text(
        0.5,
        0.012,
        "注：灰带仅为文献 LGPS AIMD 激活能斜率参考（非同构型真值）；细误差棒表示 PET-OMAT-S 与 s4_low_lr_short 的多拟合窗敏感性范围（sens_min–sens_max）。",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#4A5560",
    )

    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(OUT_PATH, dpi=300)
    plt.close(fig)
    print(f"[FIG2] saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
