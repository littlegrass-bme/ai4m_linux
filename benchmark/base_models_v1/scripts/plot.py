#!/usr/bin/env python3
"""Make the five-level base-model benchmark figures from the derived tables."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"MACE-MP-0": "#2f6fb3", "CHGNet": "#dc8b26", "M3GNet": "#3c9d5f", "AIMD": "#555555"}
MODELS = ["MACE-MP-0", "CHGNet", "M3GNet"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--round2-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = args.results

    # Fig 1: static force, all/Li/host
    static = read_csv(res / "static_force.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=False)
    labels = [("all", "all"), ("Li", "Li"), ("host", "host")]
    for ax, size in zip(axes, ("50", "400")):
        rows = [r for r in static if r["size_atoms"] == size]
        x = np.arange(len(MODELS))
        width = 0.26
        for j, (key, label) in enumerate(labels):
            vals = []
            lo = []
            hi = []
            for model in MODELS:
                r = next(r for r in rows if r["model"] == model)
                vals.append(float(r[f"rmse_{key}_meV_A"]))
                lo.append(max(0.0, float(r[f"rmse_{key}_meV_A"]) - float(r[f"ci95_{key}_low"])))
                hi.append(max(0.0, float(r[f"ci95_{key}_high"]) - float(r[f"rmse_{key}_meV_A"])))
            ax.bar(x + (j - 1) * width, vals, width, yerr=[lo, hi], capsize=2.5, label=label)
        ax.set_xticks(x, MODELS, rotation=15)
        ax.set_title(f"LiGePS, {size}-atom set")
        ax.set_ylabel("force-component RMSE (meV/$\\AA$)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        n = rows[0]["n_frames"] if rows else "?"
        ng = rows[0]["n_groups"] if rows else "?"
        ax.text(0.02, 0.98, f"frames={n}, groups={ng}", transform=ax.transAxes, va="top", fontsize=8)
    fig.suptitle("Level I  Static force (95% group-bootstrap CI)")
    fig.tight_layout()
    fig.savefig(args.out / "fig1_static_force.png", dpi=180)
    plt.close(fig)

    # Fig 2: MD stability
    md = read_csv(res / "md_stability.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    conds = [("qi_zig2_650K_supplement", "650 K supp."), ("qi_zig2_700K", "700 K"), ("qi_zig2_800K", "800 K")]
    for ax, (scope, title) in zip(axes, [("primary", "LGPS Qi Zig_2"), ("all", "All 99 trajectories")]):
        if scope == "primary":
            rows = [r for r in md if r["scope"] in {s for s, _ in conds}]
            labels_ = [s for s, _ in conds]
            names = [t for _, t in conds]
        else:
            rows = [r for r in md if r["scope"] == "all_main_plus_650_99"]
            labels_ = ["all_main_plus_650_99"]
            names = ["all 99"]
        x = np.arange(len(labels_))
        width = 0.25
        for j, model in enumerate(MODELS):
            vals, lo, hi = [], [], []
            for scope_name in labels_:
                r = next(r for r in rows if r["scope"] == scope_name and r["model"] == model)
                p = float(r["pass_rate"])
                vals.append(p)
                lo.append(max(0.0, p - float(r["wilson95_low"])))
                hi.append(max(0.0, float(r["wilson95_high"]) - p))
            ax.bar(x + (j - 1) * width, vals, width, yerr=[lo, hi], capsize=2.5, label=model, color=COLORS[model])
        ax.set_xticks(x, names, rotation=10)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("accepted / planned")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Level II  MD structural/diffusion QC (Wilson 95% CI; 3 seeds per condition)")
    fig.tight_layout()
    fig.savefig(args.out / "fig2_md_stability.png", dpi=180)
    plt.close(fig)

    # Fig 3: RDF
    rdf = read_csv(args.round2_root / "results" / "post_physics" / "rdf.csv")
    by = defaultdict(dict)
    for r in rdf:
        by[(r["element"], r["source"])][float(r["r_A"])] = float(r["g"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
    for ax, element in zip(axes, ("Li", "P", "Ge")):
        for source in ["AIMD", "MACE-MP-0", "CHGNet", "M3GNet"]:
            key = "aimd" if source == "AIMD" else source.lower().replace("-mp-0", "")
            if source == "MACE-MP-0":
                key = "mace"
            elif source == "CHGNet":
                key = "chgnet"
            elif source == "M3GNet":
                key = "m3gnet"
            curve = by[(element, key)]
            xs = sorted(curve)
            ax.plot(xs, [curve[x] for x in xs], label=source, color=COLORS[source], lw=1.5)
        ax.set_title(f"{element}-S")
        ax.set_xlabel("r ($\\AA$)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("g(r)")
    fig.suptitle("Level III  650 K CrySF-matched RDF (3.99 ps window, 134 frames, one curve per model)", y=1.02)
    fig.tight_layout()
    fig.savefig(args.out / "fig3_rdf.png", dpi=180)
    plt.close(fig)

    # Fig 4: direction and D(T)
    direction = read_csv(res / "direction_dynamics.csv")
    transport = read_csv(res / "transport_DT.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for model in ["MACE-MP-0", "CHGNet"]:
        rows = [r for r in direction if r["model"] == model]
        rows.sort(key=lambda r: int(r["temperature_K"]))
        x = [int(r["temperature_K"]) for r in rows]
        y = [float(r["anisotropy_ratio_mean_Dc_over_Dperp"]) for r in rows]
        ylo = [v - float(r["anisotropy_ratio_min"]) for v, r in zip(y, rows)]
        yhi = [float(r["anisotropy_ratio_max"]) - v for v, r in zip(y, rows)]
        axes[0].errorbar(x, y, yerr=[ylo, yhi], marker="o", capsize=3, label=model, color=COLORS[model])
    axes[0].axhline(1.0, color="k", lw=0.8, ls="--")
    axes[0].set_xlabel("temperature (K)")
    axes[0].set_ylabel("D$_c$ / D$_{\\perp}$ (seed range)")
    axes[0].set_title("Level IV  anisotropy")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)

    for model in ["MACE-MP-0", "CHGNet"]:
        rows = [r for r in transport if r["model"] == model and r["scope"] == "main" and int(r["n_seeds"]) >= 2]
        rows.sort(key=lambda r: int(r["temperature_K"]))
        x = [1000 / int(r["temperature_K"]) for r in rows]
        y = [float(r["D_geom_cm2_s"]) for r in rows]
        ylo = [v - float(r["D_seed_min_cm2_s"]) for v, r in zip(y, rows)]
        yhi = [float(r["D_seed_max_cm2_s"]) - v for v, r in zip(y, rows)]
        axes[1].errorbar(x, y, yerr=[ylo, yhi], marker="o", capsize=3, label=model, color=COLORS[model])
    # AIMD reference: one row per temperature, taken from any model row.
    ref_by_temp = {
        int(r["temperature_K"]): r
        for r in transport
        if r["scope"] == "main" and r["model"] in {"MACE-MP-0", "CHGNet"}
    }
    refrows = [ref_by_temp[t] for t in sorted(ref_by_temp)]
    if refrows:
        xr = [1000 / int(r["temperature_K"]) for r in refrows]
        yr = [float(r["reference_D_cm2_s"]) for r in refrows]
        ylo = [v - float(r["reference_low_cm2_s"]) for v, r in zip(yr, refrows)]
        yhi = [float(r["reference_high_cm2_s"]) - v for v, r in zip(yr, refrows)]
        axes[1].errorbar(xr, yr, yerr=[ylo, yhi], fmt="s", capsize=2, label="Qi AIMD", color=COLORS["AIMD"])
    axes[1].set_yscale("log")
    axes[1].set_xlabel("1000 / T (K$^{-1}$)")
    axes[1].set_ylabel("D (cm$^2$/s)")
    axes[1].set_title("Level V  tracer D(T)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2, which="both")
    fig.suptitle("Levels IV-V  Direction (650-800 K) and main-production D(T), n>=2; M3GNet 0 accepted")
    fig.tight_layout()
    fig.savefig(args.out / "fig4_direction_transport.png", dpi=180)
    plt.close(fig)

    # Fig 5: Li/host MSD
    elements = read_csv(res / "li_host_msd.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(len(elements))
    width = 0.36
    for j, (key, label) in enumerate([("Li_ratio_vs_AIMD", "Li"), ("framework_ratio_vs_AIMD", "host framework")]):
        vals = [float(r[key]) for r in elements]
        ax.bar(x + (j - 0.5) * width, vals, width, label=label)
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xticks(x, [r["source"] for r in elements], rotation=15)
    ax.set_ylabel("MSD(model) / MSD(AIMD)")
    ax.set_title("Level IV  Li vs host MSD at 650 K, 1.32 ps (90 time origins)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out / "fig5_li_host_msd.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
