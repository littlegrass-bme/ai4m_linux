#!/usr/bin/env python3
"""Stage 4 Day 3: Publication-style, green-free Matplotlib summary plots (300 DPI).

Reads outputs from recheck_01, recheck_02, recheck_03, and optional Stage 4 JSON/CSV files.
Never fabricates missing values: absent series are omitted and noted on the figure.

Generated figures:
  1. fig1_force_rmse_comparison.png  (LGPS-50/400, LiSiPS-50/400, Li6PS5Cl-36, LLZO-200)
  2. fig2_arrhenius_diffusion.png    (ln D vs 1000/T with Ea=0.17-0.24 eV slope reference band)
  3. fig3_equal50ps_inversion.png    (Equal 50 ps sensitivity windows & 1100 K < 900 K inversion)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Green-free Okabe-Ito inspired academic palette
C_BLUE = "#0072B2"       # Stage 4 anti-forgetting FT / primary
C_SKY = "#56B4E9"        # Zero-shot anchor / ORB
C_VERMILION = "#D55E00"  # Old FT / 3-model committee ablation
C_AMBER = "#E69F00"      # Literature Ea band / highlight
C_PURPLE = "#CC79A7"     # Secondary sensitivity window
C_NAVY = "#1F3A5F"       # Dark accent / text
C_GRAY = "#5C6670"       # Muted reference

KB_EV_K = 8.617333262e-5

SUBSET_ORDER = [
    ("lgps", "LGPS_50", "LGPS-50"),
    ("lgps", "LGPS_400", "LGPS-400"),
    ("lisips", "LiSiPS_50", "LiSiPS-50"),
    ("lisips", "LiSiPS_400", "LiSiPS-400"),
    ("lpscl", "Li6PS5Cl", "Li6PS5Cl-36"),
    ("llzo", "llzo", "LLZO-200"),
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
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


def read_csv_rows(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def index_rmse(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for r in rows:
        val = r.get("RMSE_meV_A", "")
        if not val or val.lower() == "nan":
            continue
        ds = r.get("dataset", "").strip().lower()
        sub = r.get("subset", "").strip()
        mod = r.get("model", "").strip()
        out[(ds, sub, mod)] = float(val)
    return out


def plot_fig1_force_rmse(
    recheck1_csv: Path | None,
    recheck3_csv: Path | None,
    stage4_csv: Path | None,
    zs_model: str,
    old_ft_model: str,
    new_ft_model: str,
    out_path: Path,
) -> None:
    rows = read_csv_rows(recheck1_csv) + read_csv_rows(recheck3_csv) + read_csv_rows(stage4_csv)
    rmse_map = index_rmse(rows)

    def lookup(ds: str, sub: str, model_key: str) -> float:
        for (d, s, m), v in rmse_map.items():
            if d == ds and (s == sub or s.lower() == sub.lower()) and m == model_key:
                return v
        return float("nan")

    labels = [item[2] for item in SUBSET_ORDER]
    series_defs = [
        ("原始预训练 (ZS)", zs_model, C_SKY),
        ("旧微调", old_ft_model, C_VERMILION),
        ("防遗忘微调 (Stage 4)", new_ft_model, C_BLUE),
    ]
    data = {name: [lookup(ds, sub, mkey) for ds, sub, _ in SUBSET_ORDER] for name, mkey, _ in series_defs}
    active = [(name, mkey, col) for name, mkey, col in series_defs if any(not math.isnan(v) for v in data[name])]

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=300)
    x = np.arange(len(labels))
    if not active:
        ax.text(0.5, 0.5, "未检测到可用的 force RMSE CSV 数据", ha="center", va="center", transform=ax.transAxes, fontsize=13, color=C_GRAY)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
    else:
        width = 0.72 / len(active)
        offsets = (np.arange(len(active)) - (len(active) - 1) / 2.0) * width
        ymax = 0.0
        for off, (name, mkey, col) in zip(offsets, active):
            vals = data[name]
            finite = [v for v in vals if not math.isnan(v)]
            if finite:
                ymax = max(ymax, max(finite))
            bars = ax.bar(x + off, [0.0 if math.isnan(v) else v for v in vals], width=width * 0.92, color=col, edgecolor="#FFFFFF", linewidth=0.6, label=f"{name} [{mkey}]")
            for b, v in zip(bars, vals):
                if math.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2.0, 4.0, "N/A", ha="center", va="bottom", fontsize=7.0, color=C_GRAY, rotation=90)
                else:
                    ax.text(b.get_x() + b.get_width() / 2.0, v + max(ymax * 0.015, 2.5), f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=C_NAVY)

        ax.set_ylim(0, max(ymax * 1.18, 50.0))
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend(loc="upper left", ncol=min(len(active), 3), bbox_to_anchor=(0.0, 1.0))

    ax.set_ylabel("锂原子受力 RMSE (meV/Å)")
    ax.set_title("跨尺度与跨材料锂原子受力 RMSE 对照（原始 vs 旧微调 vs 防遗忘微调）", pad=14)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_arrhenius(
    recheck2_json: Path | None,
    stage4_md_jsons: list[Path],
    out_path: Path,
) -> None:
    rc2 = read_json(recheck2_json)
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=300)

    series_specs: list[tuple[str, str, str, list[float], list[float], list[float], float | None]] = []

    def add_rc2(key: str, label: str, color: str, marker: str) -> None:
        sdata = rc2.get("schemes", {}).get(key)
        if not sdata:
            return
        xs, ys, yerrs = [], [], []
        for tk_str, info in sorted(sdata.get("temps", {}).items(), key=lambda kv: int(kv[0])):
            d = info.get("D_1e5_cm2_s")
            if d is None or d <= 0:
                continue
            std = info.get("subwindow_std_1e5") or 0.0
            tk = float(tk_str)
            xs.append(1000.0 / tk)
            ys.append(math.log(d))
            yerrs.append(min(std / d, 1.5))
        if xs:
            ea = None
            if len(xs) >= 2:
                slope, _ = np.polyfit(np.array(xs) / (1000.0 * KB_EV_K), np.array(ys), 1)
                ea = float(-slope)
            series_specs.append((label, color, marker, xs, ys, yerrs, ea))

    add_rc2("orb_v3_single_100ps__host", "ORB-v3 单模型 (100 ps, 截断至50 ps)", C_SKY, "o")
    add_rc2("committee_3m_50ps__host", "三模型组合反面消融 (50 ps, host扣漂移)", C_VERMILION, "s")

    for i, jp in enumerate(stage4_md_jsons):
        s4 = read_json(jp)
        if not s4:
            continue
        xs, ys, yerrs = [], [], []
        for tk_str, info in sorted(s4.get("temp_summary", {}).items(), key=lambda kv: int(kv[0])):
            d = info.get("D_mean_1e5_cm2_s")
            if d is None or d <= 0:
                continue
            std = info.get("D_std_1e5_cm2_s") or 0.0
            tk = float(tk_str)
            xs.append(1000.0 / tk)
            ys.append(math.log(d))
            yerrs.append(min(std / d, 1.5))
        if xs:
            ea = s4.get("arrhenius", {}).get("Ea_eV")
            tag = s4.get("run_tag", jp.stem)
            col = C_BLUE if i == 0 else C_PURPLE
            mk = "^" if i == 0 else "D"
            series_specs.append((f"Stage 4: {tag}", col, mk, xs, ys, yerrs, ea))

    all_x, all_y = [], []
    for label, color, marker, xs, ys, yerrs, ea in series_specs:
        ea_txt = f" (Ea={ea:.3f} eV)" if ea is not None else ""
        ax.errorbar(xs, ys, yerr=yerrs, color=color, marker=marker, markersize=6.5, linewidth=1.8, capsize=3.5, label=label + ea_txt)
        all_x.extend(xs)
        all_y.extend(ys)

    if all_x:
        x_grid = np.linspace(min(all_x) - 0.04, max(all_x) + 0.04, 50)
        x_ref = min(all_x)
        # Anchor slope reference band near highest-temperature mean ln(D)
        high_t_ys = [y for x, y in zip(all_x, all_y) if abs(x - x_ref) < 0.08]
        y_anchor = float(np.mean(high_t_ys)) if high_t_ys else float(np.mean(all_y))
        y_low = y_anchor - (0.24 / (1000.0 * KB_EV_K)) * (x_grid - x_ref)
        y_high = y_anchor - (0.17 / (1000.0 * KB_EV_K)) * (x_grid - x_ref)
        ax.fill_between(x_grid, y_low, y_high, color=C_AMBER, alpha=0.18, label="文献 AIMD 斜率参考带 (Ea=0.17–0.24 eV)")
        ax.plot(x_grid, y_low, color=C_AMBER, linestyle=":", linewidth=1.0)
        ax.plot(x_grid, y_high, color=C_AMBER, linestyle=":", linewidth=1.0)
        # Secondary temperature ticks on top axis
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        t_ticks = [700, 900, 1100, 1300]
        ax_top.set_xticks([1000.0 / t for t in t_ticks])
        ax_top.set_xticklabels([f"{t} K" for t in t_ticks], fontsize=9.0, color=C_NAVY)
        ax_top.spines["right"].set_visible(False)
    else:
        ax.text(0.5, 0.5, "未检测到 recheck_02 或 stage4 MD JSON 数据", ha="center", va="center", transform=ax.transAxes, fontsize=12.5, color=C_GRAY)

    ax.set_xlabel("1000 / T (K$^{-1}$)")
    ax.set_ylabel("ln(D / 10$^{-5}$ cm$^2$·s$^{-1}$)")
    ax.set_title("Arrhenius 扩散行为对比（斜率参考带非同条件真值）", pad=22)
    if series_specs:
        ax.legend(loc="best", fontsize=8.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_equal50ps_inversion(recheck2_json: Path | None, out_path: Path) -> None:
    rc2 = read_json(recheck2_json)
    panels = [
        ("orb_v3_single_100ps__host", "ORB-v3 单模型（截断 50 ps, host扣漂移）"),
        ("committee_3m_50ps__host", "三模型组合（50 ps, host扣漂移）"),
    ]
    win_colors = {
        "[5,25]": C_SKY,
        "[10,35]": C_BLUE,
        "[10,45]": C_VERMILION,
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), dpi=300, sharey=False)
    has_any = False

    for ax, (key, title) in zip(axes, panels):
        sdata = rc2.get("schemes", {}).get(key)
        if not sdata:
            ax.text(0.5, 0.5, f"缺少 {key}", ha="center", va="center", transform=ax.transAxes, color=C_GRAY)
            ax.set_title(title)
            continue

        has_any = True
        temps_dict = sdata.get("temps", {})
        temps = sorted(int(k) for k in temps_dict.keys())
        windows = [w["window_ps"] for w in temps_dict[str(temps[0])].get("sensitivity", [])]

        for win in windows:
            ds = []
            for t in temps:
                sens = temps_dict[str(t)].get("sensitivity", [])
                match = next((x for x in sens if x["window_ps"] == win), None)
                ds.append(match["D_1e5_cm2_s"] if match and match["D_1e5_cm2_s"] is not None else np.nan)
            col = win_colors.get(win, C_PURPLE)
            lw = 2.2 if win == "[10,35]" else 1.5
            ls = "-" if win == "[10,35]" else "--"
            ax.plot(temps, ds, marker="o", markersize=6.0, linewidth=lw, linestyle=ls, color=col, label=f"拟合窗 {win} ps")

        # Highlight 900 -> 1100 K interval and annotate inversion
        ax.axvspan(900, 1100, color=C_AMBER, alpha=0.12, label="900–1100 K 核查区")
        inv_primary = sdata.get("inversion_1100_vs_900", {}).get("[10,35]")
        if inv_primary:
            tag = "倒挂: 1100 K < 900 K" if inv_primary["is_1100K_below_900K"] else "单调: 1100 K ≥ 900 K"
            txt = f"主窗 [10,35] ps\nΔD = {inv_primary['diff_1100_minus_900']:+.3f}\n({tag})"
            box_c = C_VERMILION if inv_primary["is_1100K_below_900K"] else C_BLUE
            ax.text(
                0.04, 0.94, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF9F2", edgecolor=box_c, linewidth=1.0),
                color=C_NAVY,
            )

        ax.set_title(title, fontsize=11.0, pad=10)
        ax.set_xlabel("温度 T (K)")
        ax.set_ylabel("扩散系数 D (10$^{-5}$ cm$^2$·s$^{-1}$)")
        ax.set_xticks(temps)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8.2)

    title_main = "等时长 50 ps 拟合窗敏感性与 1100 K vs 900 K 倒挂分析" if has_any else "等时长 50 ps 敏感性分析（待导入数据）"
    fig.suptitle(title_main, fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3 green-free summary figures for Stage 4.")
    base_dir = Path(__file__).resolve().parent
    helium_dir = base_dir.parent / "helium"
    parser.add_argument("--recheck1-csv", type=Path, default=helium_dir / "out_recheck_01" / "recheck_01_force_rmse.csv")
    parser.add_argument("--recheck2-json", type=Path, default=helium_dir / "out_recheck_02" / "recheck_02_summary.json")
    parser.add_argument("--recheck3-csv", type=Path, default=helium_dir / "out_recheck_03" / "recheck_03_lisips_rmse.csv")
    parser.add_argument("--stage4-force-csv", type=Path, default=base_dir / "out_stage4_eval" / "stage4_force_rmse.csv")
    parser.add_argument("--stage4-md-jsons", type=Path, nargs="*", default=[])
    parser.add_argument("--zs-model", type=str, default="orb_v3_omat_zs")
    parser.add_argument("--old-ft-model", type=str, default="sevenn_ompa_ft")
    parser.add_argument("--new-ft-model", type=str, default="stage4_single_ft")
    parser.add_argument("--out-dir", type=Path, default=base_dir / "figures")
    args = parser.parse_args()

    setup_style()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    f1 = out_dir / "fig1_force_rmse_comparison.png"
    f2 = out_dir / "fig2_arrhenius_diffusion.png"
    f3 = out_dir / "fig3_equal50ps_inversion.png"

    plot_fig1_force_rmse(args.recheck1_csv, args.recheck3_csv, args.stage4_force_csv, args.zs_model, args.old_ft_model, args.new_ft_model, f1)
    plot_fig2_arrhenius(args.recheck2_json, args.stage4_md_jsons, f2)
    plot_fig3_equal50ps_inversion(args.recheck2_json, f3)

    print(f"[STAGE4-PLOT] saved:\n  {f1}\n  {f2}\n  {f3}", flush=True)


if __name__ == "__main__":
    main()
