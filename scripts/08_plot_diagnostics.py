#!/usr/bin/env python3
"""Generate publication-ready Chinese diagnostic plots on CPU."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

DEFAULT_RUNS_DIR = Path("~/mlip_project/runs")
DEFAULT_FIG_DIR = Path("~/mlip_project/figures")

SHORT_LABELS = {
    "orb_v3_omat": "ORB-v3 (#7)",
    "orb_v3": "ORB-v3 (#7)",
    "mace_omat0": "MACE-OMAT0 (#8)",
    "sevenn_ompa": "SevenNet-OMPA (#9)",
    "mace_mpa0": "MACE-MPA0 (#2)",
    "mattersim_1m": "MatterSim-1M (#5)",
    "sevenn_0": "SevenNet-0 (#3)",
    "mace_mp0": "MACE-MP0 (#1)",
    "chgnet": "CHGNet (#4)",
}

TAG_LABELS = {
    "best1_orb3": "单模型 ORB-v3 (#7)",
    "comm_orb3_mpa0": "一代跨代委员会 (#7+#2)",
    "v2_lgps_100ps": "二代同域委员会 (#7+#8)",
    "v2_llzo_100ps": "c-LLZO 二代委员会",
}


def plot_offline_benchmark(models: list[dict], out_path: Path) -> None:
    """Plot Li force RMSE and softening slope in Chinese across evaluated models."""
    names = [SHORT_LABELS.get(m["name"], m["name"]) for m in models]
    rmse_li = [m["rmse_li"] for m in models]
    slopes = [m["slope_li"] for m in models]
    y = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    ax1.axvspan(10, 30, color="#c8e6c9", alpha=0.65, label="专用势参考区间 (10-30)")
    ax1.barh(y, rmse_li, color="#3b82f6", alpha=0.88)
    for i, v in enumerate(rmse_li):
        ax1.text(v + 3, i, f"{v:.1f}", va="center", fontsize=9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.5)
    ax1.set_xlim(0, max(rmse_li) * 1.18)
    ax1.set_ylim(len(names) - 0.35, -1.15)
    ax1.set_xlabel("锂离子受力均方根误差 (meV/Å)")
    ax1.set_title("零样本锂离子受力精度对比")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    ax2.axvline(1.0, color="#16a34a", linestyle="--", linewidth=1.5, label="理想无偏斜率 = 1.00")
    colors = ["#ef4444" if s < 0.90 else "#10b981" for s in slopes]
    ax2.barh(y, slopes, color=colors, alpha=0.88)
    for i, s in enumerate(slopes):
        ax2.text(s + 0.015, i, f"{s:.3f}", va="center", fontsize=9)
    ax2.set_xlim(0.0, 1.22)
    ax2.set_xlabel("锂离子受力线性回归斜率")
    ax2.set_title("势能面软化检验 (斜率越近 1.0 越准)")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_corr_heatmap(summary: dict, out_path: Path) -> None:
    """Plot Pearson correlation heatmap of Li+ force errors in Chinese."""
    order = summary["li_error_corr_order"]
    labels = [SHORT_LABELS.get(n, n) for n in order]
    corr = np.asarray(summary["li_error_corr_matrix"], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(corr, cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr[i, j]
            ax.text(
                j, i, f"{val:.2f}", ha="center", va="center",
                color="white" if val > 0.65 else "black", fontsize=9.5,
            )
    ax.set_title("各模型锂离子受力误差相关性热图")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("皮尔逊相关系数 (越低越互补)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_arrhenius(diff_list: list[dict], out_path: Path) -> None:
    """Plot Arrhenius log10(D) vs 1000/T in Chinese."""
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    palette = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]

    for idx, entry in enumerate(diff_list):
        temps = np.array([e["temp_k"] for e in entry["temperatures"]], dtype=np.float64)
        ds = np.array([e["D_cm2_s"] for e in entry["temperatures"]], dtype=np.float64)
        x_inv = 1000.0 / temps
        y_log = np.log10(ds)
        color = palette[idx % len(palette)]
        tag_zh = TAG_LABELS.get(entry["tag"], entry["tag"])
        label = f"{tag_zh} (激活能 Ea={entry['Ea_eV']:.3f} eV, $R^2$={entry['arrhenius_r2']:.3f})"
        ax.plot(x_inv, y_log, "o-", color=color, linewidth=2.0, markersize=6.5, label=label)

    ax.set_xlabel(r"温度倒数 $1000 / T\ (\mathrm{K}^{-1})$")
    ax.set_ylabel(r"扩散系数对数 $\log_{10}(D\ [\mathrm{cm}^2/\mathrm{s}])$")
    ax.set_title("LGPS 锂离子扩散阿伦尼乌斯拟合 (文献基准 0.19–0.22 eV)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_sigma_vs_jump(traj_path: Path, csv_path: Path, out_path: Path) -> None:
    """Align online committee uncertainty sigma_F_Li(t) with max Li step jump in Chinese."""
    from ase.io import read

    diff_path = Path(__file__).resolve().parent / "05_analyze_diffusion.py"
    spec = importlib.util.spec_from_file_location("diff_mod", diff_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {diff_path}")
    diff_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diff_mod)

    frames = read(str(traj_path), index=":")
    times_ps, _, sigmas = diff_mod.load_diag_csv(csv_path)
    n_min = min(len(frames), len(times_ps))
    li_pos = diff_mod.unwrap_li_positions(frames[:n_min])
    times_ps = times_ps[:n_min]
    sigmas = sigmas[:n_min]

    step_disp = np.linalg.norm(np.diff(li_pos, axis=0), axis=-1)
    max_jump = np.max(step_disp, axis=1)
    t_mid = times_ps[1:]

    fig, ax1 = plt.subplots(figsize=(9.6, 4.4))
    l1, = ax1.plot(times_ps, sigmas, color="#2563eb", linewidth=1.1, alpha=0.88, label="模型受力分歧度 (左轴)")
    ax1.set_xlabel("模拟演化时间 (ps)")
    ax1.set_ylabel("委员会锂离子受力分歧度 (meV/Å)", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    l2, = ax2.plot(t_mid, max_jump, color="#dc2626", linewidth=0.95, alpha=0.68, label="锂离子最大单步跳跃位移 (右轴)")
    ax2.set_ylabel("相邻存盘间隔内锂离子最大位移 (Å)", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")

    ax1.set_title("1100 K 下在线模型分歧度与锂离子跳跃瞬态对应关系")
    ax1.legend(handles=[l1, l2], loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chinese diagnostic plots on CPU.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    runs_dir = args.runs_dir.expanduser().resolve()
    fig_dir = args.fig_dir.expanduser().resolve()
    fig_dir.mkdir(parents=True, exist_ok=True)

    generated: list[str] = []
    skipped: list[str] = []

    v2_json = runs_dir / "v2_eval" / "v2_stacking_summary.json"
    ens_json = runs_dir / "offline_eval" / "ensemble_summary.json"
    if v2_json.exists():
        v2_data = json.loads(v2_json.read_text(encoding="utf-8"))
        p1 = fig_dir / "fig1_offline_benchmark.png"
        plot_offline_benchmark(v2_data["lgps_ranking"], p1)
        generated.append(p1.name)
    elif ens_json.exists():
        summary = json.loads(ens_json.read_text(encoding="utf-8"))
        p1 = fig_dir / "fig1_offline_benchmark.png"
        plot_offline_benchmark(summary["single_models"], p1)
        generated.append(p1.name)
    else:
        skipped.append("fig1_offline_benchmark.png")

    if ens_json.exists():
        summary = json.loads(ens_json.read_text(encoding="utf-8"))
        p2 = fig_dir / "fig2_error_corr_heatmap.png"
        plot_corr_heatmap(summary, p2)
        generated.append(p2.name)
    else:
        skipped.append("fig2_error_corr_heatmap.png")

    diff_json = runs_dir / "md" / "diffusion_summary.json"
    if diff_json.exists():
        diff_list = json.loads(diff_json.read_text(encoding="utf-8"))
        p3 = fig_dir / "fig3_arrhenius_msd.png"
        plot_arrhenius(diff_list, p3)
        generated.append(p3.name)
    else:
        skipped.append("fig3_arrhenius_msd.png")

    traj_1100 = runs_dir / "md" / "comm_orb3_mpa0" / "md_1100K.traj"
    csv_1100 = runs_dir / "md" / "comm_orb3_mpa0" / "diag_1100K.csv"
    if traj_1100.exists() and csv_1100.exists():
        p4 = fig_dir / "fig4_sigma_vs_jump.png"
        plot_sigma_vs_jump(traj_1100, csv_1100, p4)
        generated.append(p4.name)
    else:
        skipped.append("fig4_sigma_vs_jump.png")

    print(f"[PLOT-VERDICT] generated={len(generated)} -> {generated}")
    if skipped:
        print(f"[PLOT-SKIP   ] waiting_for_data -> {skipped}")
    print(f"[OUT         ] dir -> {fig_dir}")


if __name__ == "__main__":
    main()
