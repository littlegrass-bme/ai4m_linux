#!/usr/bin/env python3
"""Generate publication-ready CPU diagnostic plots from completed run outputs."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read


DEFAULT_RUNS_DIR = Path("~/mlip_project/runs")
DEFAULT_FIG_DIR = Path("~/mlip_project/figures")
KB_EV_K = 8.617333262e-5

SHORT_LABELS = {
    "orb_v3": "ORB-v3 (#7)",
    "mace_mpa0": "MACE-MPA0 (#2)",
    "mattersim_1m": "MatterSim (#5)",
    "sevenn_0": "SevenNet-0 (#3)",
    "mace_mp0": "MACE-MP0 (#1)",
    "chgnet": "CHGNet (#4)",
    "matgl_m3gnet": "M3GNet (#6)",
}


def plot_offline_benchmark(summary: dict, out_path: Path) -> None:
    """Plot Li force RMSE and softening slope across evaluated zero-shot models."""
    models = summary["single_models"]
    names = [SHORT_LABELS.get(m["name"], m["name"]) for m in models]
    rmse_li = [m["rmse_li"] for m in models]
    slopes = [m["slope_li"] for m in models]
    y = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    ax1.axvspan(10, 30, color="#c8e6c9", alpha=0.6, label="DeePMD SOTA (10-30)")
    ax1.barh(y, rmse_li, color="#3b82f6", alpha=0.88)
    for i, v in enumerate(rmse_li):
        ax1.text(v + 3, i, f"{v:.1f}", va="center", fontsize=9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Li+ Force RMSE (meV/A)")
    ax1.set_title("Zero-Shot Force Accuracy")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    ax2.axvline(1.0, color="#16a34a", linestyle="--", linewidth=1.5, label="Ideal slope = 1.0")
    colors = ["#ef4444" if s < 0.90 else "#10b981" for s in slopes]
    ax2.barh(y, slopes, color=colors, alpha=0.88)
    for i, s in enumerate(slopes):
        ax2.text(s + 0.015, i, f"{s:.3f}", va="center", fontsize=9)
    ax2.set_xlim(0.0, 1.18)
    ax2.set_xlabel("Li+ Force Regression Slope")
    ax2.set_title("PES Softening Check")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_corr_heatmap(summary: dict, out_path: Path) -> None:
    """Plot Pearson correlation heatmap of Li+ force errors."""
    order = summary["li_error_corr_order"]
    labels = [SHORT_LABELS.get(n, n) for n in order]
    corr = np.asarray(summary["li_error_corr_matrix"], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr[i, j]
            ax.text(
                j, i, f"{val:.2f}", ha="center", va="center",
                color="white" if val > 0.65 else "black", fontsize=9,
            )
    ax.set_title("Li+ Force Error Correlation Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_arrhenius(diff_list: list[dict], out_path: Path) -> None:
    """Plot Arrhenius ln(D) vs 1000/T comparing MD runs against PBE-AIMD band."""
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    palette = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]

    for idx, entry in enumerate(diff_list):
        temps = np.array([e["temp_k"] for e in entry["temperatures"]], dtype=np.float64)
        ds = np.array([e["D_cm2_s"] for e in entry["temperatures"]], dtype=np.float64)
        x_inv = 1000.0 / temps
        y_log = np.log10(ds)
        color = palette[idx % len(palette)]
        label = f"{entry['tag']} (Ea={entry['Ea_eV']:.3f} eV, R2={entry['arrhenius_r2']:.3f})"
        ax.plot(x_inv, y_log, "o-", color=color, linewidth=1.8, markersize=6, label=label)

    ax.set_xlabel("1000 / T (K^-1)")
    ax.set_ylabel("log10(D [cm^2/s])")
    ax.set_title("LGPS Li+ Diffusion Arrhenius Plot (PBE-AIMD Ref: 0.19-0.22 eV)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_sigma_vs_jump(traj_path: Path, csv_path: Path, out_path: Path) -> None:
    """Align online committee uncertainty sigma_F_Li(t) with max Li step jump."""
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

    fig, ax1 = plt.subplots(figsize=(9.5, 4.2))
    ax1.plot(times_ps, sigmas, color="#2563eb", linewidth=1.0, alpha=0.85, label="sigma_F_Li (meV/A)")
    ax1.set_xlabel("Simulation Time (ps)")
    ax1.set_ylabel("Committee Force Disagreement sigma_Li (meV/A)", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(t_mid, max_jump, color="#dc2626", linewidth=0.9, alpha=0.65, label="Max Li Step Jump (A)")
    ax2.set_ylabel("Max Li Displacement per Interval (A)", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")

    ax1.set_title("Online Force Disagreement vs. Li+ Hopping Events (1100 K)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate diagnostic plots on CPU.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    runs_dir = args.runs_dir.expanduser().resolve()
    fig_dir = args.fig_dir.expanduser().resolve()
    fig_dir.mkdir(parents=True, exist_ok=True)

    generated: list[str] = []
    skipped: list[str] = []

    ens_json = runs_dir / "offline_eval" / "ensemble_summary.json"
    if ens_json.exists():
        summary = json.loads(ens_json.read_text(encoding="utf-8"))
        p1 = fig_dir / "fig1_offline_benchmark.png"
        p2 = fig_dir / "fig2_error_corr_heatmap.png"
        plot_offline_benchmark(summary, p1)
        plot_corr_heatmap(summary, p2)
        generated.extend([p1.name, p2.name])
    else:
        skipped.extend(["fig1_offline_benchmark.png", "fig2_error_corr_heatmap.png"])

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
