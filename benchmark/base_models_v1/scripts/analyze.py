#!/usr/bin/env python3
"""Analyse the wh_project base-model (MACE-MP-0, CHGNet, M3GNet) five-level evidence.

Inputs are the public wh_project branches:
  * experiment/round2          (stage90 production, 650 K supplement, RDF, directions)
  * experiment/ensemble-audit  (static-force per-frame Gram matrices for LiGePS)

The script writes derived CSV/JSON tables. It deliberately marks unavailable
uncertainty rather than manufacturing an error bar.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import linregress

MODELS = ["mace", "chgnet", "m3gnet"]
MODEL_LABEL = {
    "mace": "MACE-MP-0",
    "chgnet": "CHGNet",
    "m3gnet": "M3GNet",
}
STATIC_MODEL_INDEX = {"mace": 0, "chgnet": 1, "m3gnet": 2}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def gmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.exp(np.log(arr).mean()))


def static_metrics(ensemble_root: Path, out: Path) -> list[dict]:
    rows: list[dict] = []
    rng = np.random.default_rng(1729)
    n_boot = 3000
    for size in (50, 400):
        data = np.load(ensemble_root / f"gram{size}.npz", allow_pickle=True)
        gram = data["G"]
        groups = np.asarray(data["group"])
        ids = data["ids"]
        group_names = sorted(set(groups.tolist()))
        group_count = len(group_names)
        n_atoms = size
        n_li = int(round(0.4 * size))
        n_host = n_atoms - n_li
        ref = 6

        for model in MODELS:
            idx = STATIC_MODEL_INDEX[model]
            all_mse = gram[:, 0, idx, idx] + gram[:, 0, ref, ref] + 2 * gram[:, 0, idx, ref]
            li_mse = gram[:, 1, idx, idx] + gram[:, 1, ref, ref] + 2 * gram[:, 1, idx, ref]
            host_mse = (n_atoms * all_mse - n_li * li_mse) / n_host
            if host_mse.min() < -1e-8:
                raise ValueError(f"negative host MSE: {model} {size} {host_mse.min()}")
            host_mse = np.maximum(host_mse, 0.0)

            def ci(metric: np.ndarray) -> list[float]:
                values = []
                for _ in range(n_boot):
                    sampled = rng.choice(group_names, size=group_count, replace=True)
                    take = np.concatenate(
                        [np.where(groups == name)[0] for name in sampled]
                    )
                    values.append(float(np.sqrt(metric[take].mean()) * 1000))
                return [float(x) for x in np.quantile(values, [0.025, 0.975])]

            slope_all = -gram[:, 0, idx, ref] / gram[:, 0, ref, ref]
            slope_li = -gram[:, 1, idx, ref] / gram[:, 1, ref, ref]

            def slope_ci(values: np.ndarray) -> list[float]:
                draws = []
                for _ in range(n_boot):
                    sampled = rng.choice(group_names, size=group_count, replace=True)
                    take = np.concatenate(
                        [np.where(groups == name)[0] for name in sampled]
                    )
                    draws.append(float(values[take].mean()))
                return [float(x) for x in np.quantile(draws, [0.025, 0.975])]

            all_ci = ci(all_mse)
            li_ci = ci(li_mse)
            host_ci = ci(host_mse)
            slope_all_ci = slope_ci(slope_all)
            slope_li_ci = slope_ci(slope_li)
            rows.append(
                {
                    "size_atoms": size,
                    "n_frames": int(len(ids)),
                    "n_groups": group_count,
                    "model": MODEL_LABEL[model],
                    "rmse_all_meV_A": float(np.sqrt(all_mse.mean()) * 1000),
                    "ci95_all_low": all_ci[0],
                    "ci95_all_high": all_ci[1],
                    "rmse_Li_meV_A": float(np.sqrt(li_mse.mean()) * 1000),
                    "ci95_Li_low": li_ci[0],
                    "ci95_Li_high": li_ci[1],
                    "rmse_host_meV_A": float(np.sqrt(host_mse.mean()) * 1000),
                    "ci95_host_low": host_ci[0],
                    "ci95_host_high": host_ci[1],
                    "slope_all": float(slope_all.mean()),
                    "slope_all_low": slope_all_ci[0],
                    "slope_all_high": slope_all_ci[1],
                    "slope_Li": float(slope_li.mean()),
                    "slope_Li_low": slope_li_ci[0],
                    "slope_Li_high": slope_li_ci[1],
                    "li_fraction": n_li / n_atoms,
                    "ci_method": "9/10-group cluster bootstrap; 3000 draws; 2.5-97.5%",
                    "top10_atom_available": "false - per-atom force predictions not archived",
                }
            )
    write_csv(out / "static_force.csv", rows)
    return rows


def nve_metrics(round2: Path, out: Path) -> list[dict]:
    rows: list[dict] = []
    for model in MODELS:
        source = read_csv(round2 / "results" / "pilot" / "nve" / f"{model}.csv")
        for dt in sorted({float(r["dt_fs"]) for r in source}):
            sub = [r for r in source if float(r["dt_fs"]) == dt]
            sub.sort(key=lambda r: float(r["time_fs"]))
            time = np.asarray([float(r["time_fs"]) for r in sub])
            energy = np.asarray([float(r["total_eV_per_atom"]) for r in sub])
            temp = np.asarray([float(r["temperature_K"]) for r in sub])
            fit = linregress(time, energy)
            rows.append(
                {
                    "model": MODEL_LABEL[model],
                    "dt_fs": dt,
                    "n_points": len(sub),
                    "span_fs": float(time[-1] - time[0]),
                    "start_T_K": float(temp[0]),
                    "end_T_K": float(temp[-1]),
                    "mean_T_K": float(temp.mean()),
                    "sd_T_K": float(temp.std(ddof=1)),
                    "drift_meV_atom_ps": float(fit.slope * 1000 * 1000),
                    "drift_SE_meV_atom_ps": float(fit.stderr * 1000 * 1000),
                    "R2": float(fit.rvalue**2),
                    "n_independent_trajectories": 1,
                    "note": "50 fs pilot; 0.5/1.0/2.0 fs are one set, not independent seeds; temperature not fixed in NVE",
                }
            )
    write_csv(out / "nve_pilot.csv", rows)
    return rows


def md_stability(round2: Path, out: Path) -> list[dict]:
    main = read_csv(round2 / "results" / "stage90" / "diffusion_results.csv")
    directions = read_csv(
        round2 / "results" / "recheck" / "zig650" / "mechanism90" / "directions.csv"
    )
    accepted650 = defaultdict(int)
    for row in directions:
        if str(row.get("T_K")) == "650":
            accepted650[row["model"]] += 1

    rows: list[dict] = []
    # Qi Zig_2 per-temperature rows (main stage90 + 650K supplement)
    qi_main_temps = sorted(
        {
            int(r["temperature_K"])
            for r in main
            if r["reference_id"] == "qi_zig2"
        }
    )
    for temp in qi_main_temps + [650]:
        for model in MODELS:
            if temp == 650:
                sub = []
                accepted = accepted650.get(model, 0)
                total = 3
                note = "650 K supplement; acceptance from directions.csv; 3 seeds planned"
            else:
                sub = [
                    r
                    for r in main
                    if r["reference_id"] == "qi_zig2"
                    and r["model"] == model
                    and int(r["temperature_K"]) == temp
                ]
                accepted = sum(r["status"] == "released_per_seed" for r in sub)
                total = len(sub)
                note = "stage90 main production; status == released_per_seed"
            lo, hi = wilson(accepted, total)
            rows.append(
                {
                    "material": "LGPS (Qi Zig_2)",
                    "scope": f"qi_zig2_{temp}K" if temp != 650 else "qi_zig2_650K_supplement",
                    "temperature_K": temp,
                    "model": MODEL_LABEL[model],
                    "accepted": accepted,
                    "total": total,
                    "pass_rate": accepted / total if total else math.nan,
                    "wilson95_low": lo,
                    "wilson95_high": hi,
                    "structural_review": sum(
                        r["status"] == "structural_review_required" for r in sub
                    )
                    if temp != 650
                    else "not tabulated",
                    "note": note,
                }
            )

    # beta-Li3PS4 main production
    beta_temps = sorted(
        {
            int(r["temperature_K"])
            for r in main
            if r["reference_id"] == "prx_li3ps4"
        }
    )
    for temp in beta_temps:
        for model in MODELS:
            sub = [
                r
                for r in main
                if r["reference_id"] == "prx_li3ps4"
                and r["model"] == model
                and int(r["temperature_K"]) == temp
            ]
            accepted = sum(r["status"] == "released_per_seed" for r in sub)
            lo, hi = wilson(accepted, len(sub))
            rows.append(
                {
                    "material": "beta-Li3PS4",
                    "scope": f"beta_{temp}K",
                    "temperature_K": temp,
                    "model": MODEL_LABEL[model],
                    "accepted": accepted,
                    "total": len(sub),
                    "pass_rate": accepted / len(sub) if sub else math.nan,
                    "wilson95_low": lo,
                    "wilson95_high": hi,
                    "structural_review": sum(
                        r["status"] == "structural_review_required" for r in sub
                    ),
                    "note": "stage90 main production",
                }
            )

    # Aggregate scopes. Counts are always computed from the condition rows above;
    # 650 K supplement acceptance comes from directions.csv.
    qi_main = [r for r in main if r["reference_id"] == "qi_zig2"]
    beta_main = [r for r in main if r["reference_id"] == "prx_li3ps4"]
    qi_condition_rows = [
        r
        for r in rows
        if r["material"] == "LGPS (Qi Zig_2)"
        and r["temperature_K"] != ""
    ]

    def add_aggregate(
        material: str,
        scope: str,
        selected: list[dict],
        note: str,
        extra_accepted: dict[str, int] | None = None,
        extra_total: int = 0,
    ) -> None:
        for model in MODELS:
            sub = [
                r
                for r in selected
                if MODEL_LABEL.get(r["model"], r["model"]) == MODEL_LABEL[model]
            ]
            accepted = sum(r["status"] == "released_per_seed" for r in sub)
            total = len(sub)
            if extra_accepted is not None:
                accepted += extra_accepted.get(model, 0)
                total += extra_total
            lo, hi = wilson(accepted, total)
            rows.append(
                {
                    "material": material,
                    "scope": scope,
                    "temperature_K": "",
                    "model": MODEL_LABEL[model],
                    "accepted": accepted,
                    "total": total,
                    "pass_rate": accepted / total if total else math.nan,
                    "wilson95_low": lo,
                    "wilson95_high": hi,
                    "structural_review": sum(
                        r["status"] == "structural_review_required" for r in sub
                    ),
                    "note": note,
                }
            )

    add_aggregate(
        "LGPS (Qi Zig_2)",
        "qi_zig2_main_15",
        qi_main,
        "stage90 main, 5 temperatures (500-900 K), 3 seeds each",
    )
    for model in MODELS:
        accepted = sum(
            int(r["accepted"])
            for r in qi_condition_rows
            if r["model"] == MODEL_LABEL[model]
        )
        total = sum(
            int(r["total"])
            for r in qi_condition_rows
            if r["model"] == MODEL_LABEL[model]
        )
        lo, hi = wilson(accepted, total)
        rows.append(
            {
                "material": "LGPS (Qi Zig_2)",
                "scope": "qi_zig2_main_plus_650",
                "temperature_K": "",
                "model": MODEL_LABEL[model],
                "accepted": accepted,
                "total": total,
                "pass_rate": accepted / total if total else math.nan,
                "wilson95_low": lo,
                "wilson95_high": hi,
                "structural_review": sum(
                    r["status"] == "structural_review_required" for r in qi_main if r["model"] == model
                ),
                "note": "Qi main 500-900 K plus 650 K supplement; 18 trajectories per model",
            }
        )
    add_aggregate(
        "beta-Li3PS4",
        "beta_main",
        beta_main,
        "stage90 main, 5 temperatures, 3 seeds each",
    )
    add_aggregate("all materials", "all_main_90", main, "90 main stage90 trajectories")
    for model in MODELS:
        total = len([r for r in main if r["model"] == model]) + 3
        accepted = sum(
            r["status"] == "released_per_seed" for r in main if r["model"] == model
        ) + accepted650.get(model, 0)
        lo, hi = wilson(accepted, total)
        rows.append(
            {
                "material": "all materials",
                "scope": "all_main_plus_650_99",
                "temperature_K": "",
                "model": MODEL_LABEL[model],
                "accepted": accepted,
                "total": total,
                "pass_rate": accepted / total if total else math.nan,
                "wilson95_low": lo,
                "wilson95_high": hi,
                "structural_review": sum(
                    r["status"] == "structural_review_required"
                    for r in main
                    if r["model"] == model
                ),
                "note": "90 main plus 9 x 650 K supplement (33 trajectories per model)",
            }
        )

    write_csv(out / "md_stability.csv", rows)
    return rows


def rdf_metrics(round2: Path, out: Path) -> tuple[list[dict], list[dict]]:
    rdf = read_csv(round2 / "results" / "post_physics" / "rdf.csv")
    curves: dict[tuple[str, str], dict[float, float]] = defaultdict(dict)
    for row in rdf:
        curves[(row["element"], row["source"])][float(row["r_A"])] = float(row["g"])
    rows: list[dict] = []
    for element in ("Li", "P", "Ge"):
        ref = curves[(element, "aimd")]
        for model in MODELS:
            cur = curves[(element, model)]
            bins = sorted(set(ref) & set(cur))
            delta = np.asarray([cur[b] - ref[b] for b in bins])
            rows.append(
                {
                    "RDF_pair": f"{element}-S",
                    "element": element,
                    "model": MODEL_LABEL[model],
                    "n_radial_bins": len(bins),
                    "r_min_A": min(bins),
                    "r_max_A": max(bins),
                    "L1_mean_abs_delta_g": float(np.abs(delta).mean()),
                    "L2_RMSE_delta_g": float(np.sqrt((delta**2).mean())),
                    "max_abs_delta_g": float(np.abs(delta).max()),
                    "mean_signed_delta_g": float(delta.mean()),
                    "window_ps": 3.99,
                    "frames_per_curve": 134,
                    "model_seeds": 1,
                    "ci_available": "false - only one RDF curve per model in the archived evidence",
                }
            )
    write_csv(out / "rdf_metrics.csv", rows)

    peaks = read_csv(round2 / "results" / "post_physics" / "peaks.csv")
    peak_rows = [
        r
        for r in peaks
        if abs(float(r["bin_A"]) - 0.05) < 1e-9
    ]
    write_csv(out / "rdf_peaks_bin0.05.csv", peak_rows)
    return rows, peak_rows


def direction_metrics(round2: Path, out: Path) -> list[dict]:
    source = read_csv(
        round2 / "results" / "recheck" / "zig650" / "mechanism90" / "directions.csv"
    )
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in source:
        grouped[(row["model"], row["T_K"])].append(row)
    rows: list[dict] = []
    for (model, temp), group in sorted(
        grouped.items(), key=lambda kv: (kv[0][0], int(kv[0][1]))
    ):
        d = [float(r["D"]) for r in group]
        dc = [float(r["Dc"]) for r in group]
        dp = [float(r["Dperp"]) for r in group]
        ratio = [float(r["ratio"]) for r in group]
        ac = [float(r["alpha_c"]) for r in group]
        ap = [float(r["alpha_perp"]) for r in group]
        rows.append(
            {
                "model": MODEL_LABEL[model],
                "temperature_K": int(temp),
                "n_seeds": len(group),
                "production_ps": "/".join(
                    str(int(x))
                    for x in sorted({float(r["production_ps"]) for r in group})
                ),
                "D_geom_cm2_s": gmean(d),
                "D_seed_min_cm2_s": min(d),
                "D_seed_max_cm2_s": max(d),
                "Dc_geom_cm2_s": gmean(dc),
                "Dc_seed_min_cm2_s": min(dc),
                "Dc_seed_max_cm2_s": max(dc),
                "Dperp_geom_cm2_s": gmean(dp),
                "Dperp_seed_min_cm2_s": min(dp),
                "Dperp_seed_max_cm2_s": max(dp),
                "anisotropy_ratio_mean_Dc_over_Dperp": float(np.mean(ratio)),
                "anisotropy_ratio_min": min(ratio),
                "anisotropy_ratio_max": max(ratio),
                "alpha_c_mean": float(np.mean(ac)),
                "alpha_perp_mean": float(np.mean(ap)),
                "note": "seed range; 650 K is the 100 ps supplement, 700/800 K are 200 ps",
            }
        )
    write_csv(out / "direction_dynamics.csv", rows)
    return rows


def elements_metrics(round2: Path, out: Path) -> list[dict]:
    rows = read_csv(round2 / "results" / "post_physics" / "elements.csv")
    selected = [r for r in rows if r["system"] == "CrySF" and abs(float(r["lag_ps"]) - 1.32) < 1e-8]
    ref = next(r for r in selected if r["source"] == "aimd")
    result: list[dict] = []
    for r in selected:
        result.append(
            {
                "system": "LGPS (CrySF)",
                "temperature_K": 650,
                "window_ps": float(r["lag_ps"]),
                "n_time_origins": int(r["origins"]),
                "source": "AIMD" if r["source"] == "aimd" else MODEL_LABEL[r["source"]],
                "Li_MSD_A2": float(r["Li"]),
                "framework_MSD_A2": float(r["framework"]),
                "S_MSD_A2": float(r["S"]),
                "P_MSD_A2": float(r["P"]),
                "Ge_MSD_A2": float(r["Ge"]),
                "Li_ratio_vs_AIMD": float(r["Li"]) / float(ref["Li"]),
                "framework_ratio_vs_AIMD": float(r["framework"]) / float(ref["framework"]),
                "ci_available": "false - 1 trajectory; 90 time origins are not independent seeds",
            }
        )
    write_csv(out / "li_host_msd.csv", result)
    return result


def transport_metrics(round2: Path, out: Path) -> list[dict]:
    diffusion = read_csv(round2 / "results" / "stage90" / "diffusion_results.csv")
    published = read_csv(round2 / "results" / "stage90" / "published_diffusion.csv")
    reference = {
        int(float(r["temperature_K"])): r for r in published if r["reference"] == "qi_zig2"
    }
    directions = read_csv(
        round2 / "results" / "recheck" / "zig650" / "mechanism90" / "directions.csv"
    )
    rows: list[dict] = []
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in diffusion:
        if r["reference_id"] == "qi_zig2" and r["status"] == "released_per_seed" and r["D_cm2_s"]:
            grouped[(r["model"], int(r["temperature_K"]))].append(r)

    for (model, temp), group in sorted(grouped.items()):
        d = [float(r["D_cm2_s"]) for r in group]
        ref = reference[temp]
        ref_d = float(ref["D_cm2_s"])
        rows.append(
            {
                "reference": "Qi Zig_2",
                "scope": "main",
                "model": MODEL_LABEL[model],
                "temperature_K": temp,
                "n_seeds": len(group),
                "D_geom_cm2_s": gmean(d),
                "D_seed_min_cm2_s": min(d),
                "D_seed_max_cm2_s": max(d),
                "reference_D_cm2_s": ref_d,
                "reference_low_cm2_s": float(ref["display_low"]),
                "reference_high_cm2_s": float(ref["display_high"]),
                "log10_error": math.log10(gmean(d) / ref_d),
                "used_in_pre_registered_Ea_fit": (
                    model == "chgnet" and temp in {500, 600, 700, 800, 900}
                )
                or (model == "mace" and temp in {700, 800}),
                "note": "n>=2 group; n=1 rows are retained for transparency",
            }
        )

    # 650K supplement: accepted 650K direction rows identify the qualified seeds.
    for model in ("mace", "chgnet"):
        d = [
            float(r["D"])
            for r in directions
            if r["model"] == model and str(r["T_K"]) == "650"
        ]
        if not d:
            continue
        ref = reference[650]
        rows.append(
            {
                "reference": "Qi Zig_2",
                "scope": "650K supplement",
                "model": MODEL_LABEL[model],
                "temperature_K": 650,
                "n_seeds": len(d),
                "D_geom_cm2_s": gmean(d),
                "D_seed_min_cm2_s": min(d),
                "D_seed_max_cm2_s": max(d),
                "reference_D_cm2_s": float(ref["D_cm2_s"]),
                "reference_low_cm2_s": float(ref["display_low"]),
                "reference_high_cm2_s": float(ref["display_high"]),
                "log10_error": math.log10(gmean(d) / float(ref["D_cm2_s"])),
                "used_in_pre_registered_Ea_fit": False,
                "note": "650K supplement; 100 ps trajectories; not used in the pre-registered Ea comparison",
            }
        )
    write_csv(out / "transport_DT.csv", rows)
    return rows


def activation_table(round2: Path, out: Path) -> list[dict]:
    rows = read_csv(round2 / "results" / "stage90" / "activation_energy.csv")
    selected = [r for r in rows if r["scope"] == "single_model"]
    write_csv(out / "activation_energy.csv", selected)
    return selected


def coverage(out: Path) -> list[dict]:
    rows = [
        ("I", "Static force RMSE: all/Li/host", "MACE/CHGNet/M3GNet", "46 and 54 frames; 9 and 10 groups", "95% group-bootstrap CI", "available"),
        ("I", "Static force Top-10% high-force atoms", "MACE/CHGNet/M3GNet", "not archived", "not estimable", "missing per-atom predictions; do not substitute frame-level metric"),
        ("II", "MD success / structural QC", "MACE/CHGNet/M3GNet", "3 seeds per condition; 90 main + 9 supplement", "Wilson 95% CI", "available; M3GNet 0 accepted"),
        ("II", "NVE stability", "MACE/CHGNet/M3GNet", "3 dt x 1 trajectory; 50 fs", "OLS drift SE; no independent seeds", "pilot only; not a production NVE gate"),
        ("III", "650 K CrySF RDF Li-S/P-S/Ge-S", "MACE/CHGNet/M3GNet", "1 RDF curve per model; 134 frames", "point estimates only; no CI", "missing seed/window replicate RDF; no error bar"),
        ("IV", "Li MSD / direction D_c, D_perp", "MACE/CHGNet", "650: 3/2 seeds; 700: 3/3; 800: 3/2", "seed range; n seeds", "M3GNet has 0 accepted runs"),
        ("IV", "Li vs host MSD", "MACE/CHGNet/M3GNet", "90 time origins; 1.32 ps", "point estimates; not independent seeds", "no block/bootstrap error bar archived"),
        ("V", "D(T) vs Qi Zig_2 AIMD", "MACE/CHGNet", "n=1-3 seeds per temperature", "seed range; reference +/- digitisation interval", "M3GNet has no accepted D; MACE has 2>=2-seed temperatures"),
        ("V", "Ea vs Qi AIMD", "CHGNet only", "5 temperatures", "slope SE and reference SE", "MACE insufficient common temperatures; M3GNet none"),
        ("cross", "Single-cohort five-level chain", "all", "LiGePS static; CrySF RDF; Qi transport; beta MD", "not applicable", "levels use different LGPS structures/cohorts; not a single matched ladder"),
    ]
    records = [
        {
            "level": level,
            "metric": metric,
            "models": models,
            "sample": sample,
            "uncertainty": uncertainty,
            "status": status,
        }
        for level, metric, models, sample, uncertainty, status in rows
    ]
    write_csv(out / "coverage.csv", records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round2-root", type=Path, required=True)
    parser.add_argument("--ensemble-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    static = static_metrics(args.ensemble_root, args.out)
    nve = nve_metrics(args.round2_root, args.out)
    md = md_stability(args.round2_root, args.out)
    rdf, peaks = rdf_metrics(args.round2_root, args.out)
    direction = direction_metrics(args.round2_root, args.out)
    elements = elements_metrics(args.round2_root, args.out)
    transport = transport_metrics(args.round2_root, args.out)
    activation = activation_table(args.round2_root, args.out)
    coverage_rows = coverage(args.out)

    summary = {
        "models": {k: v for k, v in MODEL_LABEL.items()},
        "static_rows": len(static),
        "nve_rows": len(nve),
        "md_rows": len(md),
        "rdf_rows": len(rdf),
        "direction_rows": len(direction),
        "element_rows": len(elements),
        "transport_rows": len(transport),
        "activation_rows": len(activation),
        "coverage_rows": len(coverage_rows),
        "source_commits": {
            "round2": "3155da5",
            "ensemble_audit": "cbae3af",
        },
        "principle": "No imputed error bars. Unavailable uncertainty is marked in coverage.csv.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
