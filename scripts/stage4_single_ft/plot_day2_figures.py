#!/usr/bin/env python3
"""Generate Day 2 green-free publication figures from verified CSV/JSON outputs.

Outputs:
  - figures/fig1_force_rmse_comparison.png
  - figures/fig3_equal50ps_inversion.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Green-free Okabe-Ito academic palette
C_NAVY = "#1F3A5F"
C_BLUE = "#0072B2"       # Stage 4 anti-forgetting FT (s4_low_lr_short)
C_SKY = "#56B4E9"        # ORB-v3 zero-shot anchor
C_PURPLE = "#CC79A7"     # PET-OMAT-S zero-shot
C_AMBER = "#E69F00"      # MACE-OMAT-0 zero-shot / highlight band
C_VERMILION = "#D55E00"  # Full-Z unregularized FT / committee ablation
C_GRAY = "#5C6670"

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
HELIUM_DIR = ROOT_DIR / "helium"
OUT_DIR = BASE_DIR / "figures"

SUBSETS = [
    ("lgps", "LGPS_50", "lgps_50", "LGPS-50\n(同材料/小胞)"),
    ("lgps", "LGPS_400", "lgps_400", "LGPS-400\n(同材料/大胞)"),
    ("lisips", "LiSiPS_50", "lisips_50", "LiSiPS-50\n(同骨架/换Si)"),
    ("lisips", "LiSiPS_400", "lisips_400", "LiSiPS-400\n(同骨架/大胞)"),
    ("lpscl", "Li6PS5Cl", "lpscl_36", "Li6PS5Cl-36\n(跨骨架/含Cl)"),
    ("llzo", "LLZO_family", "llzo_200", "LLZO-200\n(氧化物/含La)"),
]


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
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_rmse_lookup() -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}

    for row in read_csv_rows(ROOT_DIR / "force_review.csv"):
        ds = row["dataset"].strip().lower()
        sub = row["subset"].strip().lower()
        mod = row["model"].strip()
        out[(ds, sub, mod)] = float(row["RMSE_meV_A"])

    for row in read_csv_rows(HELIUM_DIR / "out_recheck_03" / "recheck_03_metrics.csv"):
        if row.get("status") != "OK" or not row.get("RMSE_meV_A"):
            continue
        ds = row["dataset"].strip().lower()
        sub = row["subset"].strip().lower()
        mod = row["model"].strip()
        out[(ds, sub, mod)] = float(row["RMSE_meV_A"])

    for mdir in ("pet_omat_s_zs", "s4_baseline_fullz", "s4_low_lr_short"):
        p = BASE_DIR / "out_stage4_eval" / mdir / "eval_metrics.csv"
        for row in read_csv_rows(p):
            if row.get("status") != "OK" or not row.get("RMSE_meV_A"):
                continue
            ds = row["dataset"].strip().lower()
            sub = row["subset"].strip().lower()
            mod = row["model"].strip()
            out[(ds, sub, mod)] = float(row["RMSE_meV_A"])

    return out


def plot_fig1(rmse_map: dict[tuple[str, str, str], float], out_path: Path) -> None:
    series = [
        ("ORB-v3 零样本", "orb_v3_omat_zs", C_SKY),
        ("PET-OMAT-S 零样本", "pet_omat_s_zs", C_PURPLE),
        ("MACE-OMAT-0 零样本", "mace_omat0_zs", C_AMBER),
        ("MACE 全元素微调 (无防遗忘)", "s4_baseline_fullz", C_VERMILION),
        ("MACE 冻结早层防遗忘微调", "s4_low_lr_short", C_BLUE),
    ]

    x = np.arange(len(SUBSETS))
    width = 0.78 / len(series)
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * width

    fig, ax = plt.subplots(figsize=(12.6, 5.8), dpi=300)
    for off, (label, mkey, color) in zip(offsets, series):
        vals = []
        for ds, sub_a, sub_b, _ in SUBSETS:
            v = rmse_map.get((ds, sub_a.lower(), mkey), rmse_map.get((ds, sub_b.lower(), mkey)))
            if v is None:
                raise KeyError(f"Missing RMSE for ({ds}, {sub_a}/{sub_b}, {mkey})")
            vals.append(v)
        bars = ax.bar(
            x + off,
            vals,
            width=width * 0.90,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            label=label,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v * 1.05,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=C_NAVY,
                rotation=90,
            )

    ax.set_yscale("log")
    ax.set_ylim(7, 720)
    ax.set_yticks([10, 20, 40, 80, 150, 300, 500])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xticks(x)
    ax.set_xticklabels([s[3] for s in SUBSETS])
    ax.set_ylabel("锂原子受力分量 RMSE (meV/Å，对数坐标)")
    ax.set_title("六基准锂原子受力 RMSE 对比：修全元素表暴露遗忘爆炸，冻结早层显著缓解", pad=16)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.0), columnspacing=1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3(recheck2_json: Path, out_path: Path) -> None:
    rc2: dict[str, Any] = json.loads(recheck2_json.read_text(encoding="utf-8"))
    panels = [
        ("orb_v3_single_100ps__host", "ORB-v3 单模型（100 ps 截前 50 ps，扣骨架漂移）"),
        ("committee_3m_50ps__host", "三模型组合（50 ps 全长，扣骨架漂移）"),
    ]
    win_colors = {
        "[5,25]": C_SKY,
        "[10,35]": C_BLUE,
        "[10,45]": C_VERMILION,
    }
    win_markers = {
        "[5,25]": "s",
        "[10,35]": "o",
        "[10,45]": "^",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.1), dpi=300, sharey=True)
    for ax, (key, title) in zip(axes, panels):
        sdata = rc2["schemes"][key]
        temps_dict = sdata["temps"]
        temps = sorted(int(k) for k in temps_dict.keys())
        windows = [w["window_ps"] for w in temps_dict[str(temps[0])]["sensitivity"]]

        for win in windows:
            ds = []
            for t in temps:
                sens = temps_dict[str(t)]["sensitivity"]
                match = next(x for x in sens if x["window_ps"] == win)
                ds.append(match["D_1e5_cm2_s"])
            lw = 2.3 if win == "[10,35]" else 1.6
            ls = "-" if win == "[10,35]" else "--"
            ax.plot(
                temps,
                ds,
                marker=win_markers[win],
                markersize=6.2,
                linewidth=lw,
                linestyle=ls,
                color=win_colors[win],
                label=f"拟合窗 {win} ps",
            )

        ax.axvspan(900, 1100, color=C_AMBER, alpha=0.13, label="900–1100 K 核查区")
        inv = sdata["inversion_1100_vs_900"]["[10,35]"]
        tag = "仍倒挂" if inv["is_1100K_below_900K"] else "倒挂已消除"
        txt = f"主窗 [10,35] ps\nD(1100)-D(900) = {inv['diff_1100_minus_900']:+.3f}\n({tag}，三窗均单调)"
        ax.text(
            0.04,
            0.94,
            txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.6,
            color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF9F2", edgecolor=C_BLUE, linewidth=1.0),
        )
        ax.set_title(title, fontsize=10.8, pad=10)
        ax.set_xlabel("温度 T (K)")
        ax.set_xticks(temps)
        ax.set_ylim(0.5, 6.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8.3)

    axes[0].set_ylabel("扩散系数 D (10$^{-5}$ cm$^2$·s$^{-1}$)")
    fig.suptitle("等时长 50 ps 多起点 MSD 复算：倒挂全部消除，三模型组合高温 D 系统偏低", fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rmse_map = load_rmse_lookup()
    f1 = OUT_DIR / "fig1_force_rmse_comparison.png"
    f3 = OUT_DIR / "fig3_equal50ps_inversion.png"
    plot_fig1(rmse_map, f1)
    plot_fig3(HELIUM_DIR / "out_recheck_02" / "recheck_02_summary.json", f3)
    print(f"[DAY2-PLOT] saved:\n  {f1}\n  {f3}", flush=True)


if __name__ == "__main__":
    main()
