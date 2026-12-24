#!/usr/bin/env python3
"""Recheck 02: Equal 50 ps MSD/D recomputation for ORB-v3 single (100 ps) vs 3-model committee (50 ps).

Strictly read-only on upstream trajectories under --project-root (default ~/dmy).
Does NOT compute diffusion accuracy (no matched reference exists).
All outputs are written to <script_dir>/out_recheck_02.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from ase.io import read

TEMPS_K = (700, 900, 1100, 1300)
SENSITIVITY_WINDOWS_PS = ((5.0, 25.0), (10.0, 35.0), (10.0, 45.0))
PRIMARY_WINDOW_PS = (10.0, 35.0)
SUBWINDOW_COUNT = 3
SUBWINDOW_FIT_PS = (2.0, 10.0)


def load_times_ps(diag_csv: Path, n_frames: int, fallback_dt_ps: float = 0.05) -> tuple[np.ndarray, str]:
    if diag_csv.exists():
        times = []
        with diag_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                times.append(float(row["time_ps"]))
        arr = np.asarray(times, dtype=np.float64)
        if len(arr) >= n_frames:
            return arr[:n_frames], "diag_csv"
        if len(arr) > 1:
            dt = float(np.median(np.diff(arr)))
            return np.arange(n_frames, dtype=np.float64) * dt, f"diag_dt_extrapolated({dt:.5f}ps)"
    return np.arange(n_frames, dtype=np.float64) * fallback_dt_ps, f"fallback({fallback_dt_ps:.5f}ps)"


def unwrap_positions(frames: list[Any]) -> np.ndarray:
    """Minimum-image unwrap for all atoms in Cartesian coordinates: (T, N, 3)."""
    pos_raw = np.array([at.get_positions() for at in frames], dtype=np.float64)
    cells = np.array([at.cell.array for at in frames], dtype=np.float64)
    unwrapped = np.empty_like(pos_raw)
    unwrapped[0] = pos_raw[0]
    for i in range(1, len(frames)):
        delta = pos_raw[i] - pos_raw[i - 1]
        cell = cells[i]
        if abs(float(np.linalg.det(cell))) > 1e-8:
            frac = np.linalg.solve(cell.T, delta.T).T
            frac -= np.round(frac)
            delta = frac @ cell
        unwrapped[i] = unwrapped[i - 1] + delta
    return unwrapped


def apply_drift_correction(unwrapped: np.ndarray, atomic_numbers: np.ndarray, masses: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return unwrapped
    if mode == "host":
        host_mask = atomic_numbers != 3
        drift = np.mean(unwrapped[:, host_mask, :] - unwrapped[0:1, host_mask, :], axis=1, keepdims=True)
        return unwrapped - drift
    if mode == "com":
        w = masses / np.sum(masses)
        com = np.tensordot(unwrapped, w, axes=(1, 0))[:, None, :]
        drift = com - com[0:1]
        return unwrapped - drift
    raise ValueError(f"Unsupported drift mode: {mode}")


def multi_origin_msd(pos: np.ndarray) -> np.ndarray:
    """Exact time-averaged MSD over all origins for shape (T, N_li, 3) -> (T,)."""
    t_len = pos.shape[0]
    msd = np.zeros(t_len, dtype=np.float64)
    for lag in range(1, t_len):
        diff = pos[lag:] - pos[:-lag]
        msd[lag] = float(np.mean(np.sum(diff ** 2, axis=-1)))
    return msd


def fit_d_cm2_s(lag_ps: np.ndarray, msd_a2: np.ndarray, w_start_ps: float, w_end_ps: float) -> dict[str, Any]:
    mask = (lag_ps >= w_start_ps) & (lag_ps <= w_end_ps)
    n_pts = int(np.sum(mask))
    if n_pts < 5:
        return {
            "window_ps": f"[{w_start_ps:g},{w_end_ps:g}]",
            "n_points": n_pts,
            "D_1e5_cm2_s": None,
            "r2": None,
            "slope_a2_ps": None,
            "intercept_a2": None,
        }
    x = lag_ps[mask]
    y = msd_a2[mask]
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    # 1 A^2 = 1e-16 cm^2, 1 ps = 1e-12 s -> 1 A^2/ps = 1e-4 cm^2/s
    d_cm2_s = (slope / 6.0) * 1e-4
    return {
        "window_ps": f"[{w_start_ps:g},{w_end_ps:g}]",
        "n_points": n_pts,
        "D_cm2_s": float(d_cm2_s),
        "D_1e5_cm2_s": float(d_cm2_s * 1e5),
        "r2": float(r2),
        "slope_a2_ps": float(slope),
        "intercept_a2": float(intercept),
    }


def subwindow_uncertainty(prod_li: np.ndarray, dt_ps: float) -> dict[str, Any]:
    chunks = np.array_split(np.arange(prod_li.shape[0]), SUBWINDOW_COUNT)
    d_vals = []
    for idx in chunks:
        if len(idx) < 20:
            continue
        sub_pos = prod_li[idx]
        sub_lag = np.arange(len(idx), dtype=np.float64) * dt_ps
        max_lag = float(sub_lag[-1])
        w0 = min(SUBWINDOW_FIT_PS[0], max_lag * 0.15)
        w1 = min(SUBWINDOW_FIT_PS[1], max_lag * 0.70)
        fit = fit_d_cm2_s(sub_lag, multi_origin_msd(sub_pos), w0, w1)
        if fit["D_1e5_cm2_s"] is not None:
            d_vals.append(fit["D_1e5_cm2_s"])
    if len(d_vals) < 2:
        return {"n_sub": len(d_vals), "d_sub_1e5": d_vals, "std_1e5": None, "cv_pct": None}
    arr = np.asarray(d_vals, dtype=np.float64)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=0))
    cv_pct = (std_v / abs(mean_v) * 100.0) if abs(mean_v) > 1e-12 else None
    return {
        "n_sub": len(d_vals),
        "d_sub_1e5": [round(float(v), 4) for v in arr],
        "std_1e5": round(std_v, 4),
        "cv_pct": round(cv_pct, 2) if cv_pct is not None else None,
    }


def analyze_scheme(
    scheme_name: str,
    traj_dir: Path,
    truncate_ps: float,
    equil_ps: float,
    drift_mode: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    scheme_res: dict[str, Any] = {"traj_dir": str(traj_dir), "drift_mode": drift_mode, "temps": {}}
    main_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []

    for tk in TEMPS_K:
        traj_path = traj_dir / f"md_{tk}K.traj"
        diag_path = traj_dir / f"diag_{tk}K.csv"
        if not traj_path.exists():
            raise FileNotFoundError(f"Missing trajectory: {traj_path}")

        frames_full = read(str(traj_path), index=":")
        n_full = len(frames_full)
        times_full, time_src = load_times_ps(diag_path, n_full)
        keep_idx = np.where(times_full <= truncate_ps + 1e-9)[0]
        frames = [frames_full[int(i)] for i in keep_idx]
        times = times_full[keep_idx]
        dt_ps = float(np.median(np.diff(times)))

        z = frames[0].get_atomic_numbers().astype(np.int32)
        masses = frames[0].get_masses().astype(np.float64)
        li_mask = z == 3
        n_atoms = int(len(z))
        n_li = int(np.sum(li_mask))

        unwrapped = unwrap_positions(frames)
        corrected = apply_drift_correction(unwrapped, z, masses, drift_mode)
        li_pos = corrected[:, li_mask, :]

        eq_mask = times >= equil_ps - 1e-9
        prod_li = li_pos[eq_mask]
        prod_t = times[eq_mask]
        eff_ps = float(prod_t[-1] - prod_t[0])
        lag_ps = prod_t - prod_t[0]
        msd = multi_origin_msd(prod_li)

        # Primary fit + sensitivity windows
        primary = fit_d_cm2_s(lag_ps, msd, PRIMARY_WINDOW_PS[0], PRIMARY_WINDOW_PS[1])
        sens_list = []
        d_sens_vals = []
        for w0, w1 in SENSITIVITY_WINDOWS_PS:
            fit = fit_d_cm2_s(lag_ps, msd, w0, w1)
            sens_list.append(fit)
            if fit["D_1e5_cm2_s"] is not None:
                d_sens_vals.append(fit["D_1e5_cm2_s"])
            sens_rows.append(
                {
                    "scheme": scheme_name,
                    "drift_mode": drift_mode,
                    "temp_k": tk,
                    "window_ps": fit["window_ps"],
                    "D_1e5_cm2_s": round(fit["D_1e5_cm2_s"], 4) if fit["D_1e5_cm2_s"] is not None else None,
                    "r2": round(fit["r2"], 6) if fit["r2"] is not None else None,
                    "n_points": fit["n_points"],
                    "eff_ps": round(eff_ps, 3),
                }
            )

        unc = subwindow_uncertainty(prod_li, dt_ps)
        d_min = min(d_sens_vals) if d_sens_vals else None
        d_max = max(d_sens_vals) if d_sens_vals else None

        t_entry = {
            "traj_path": str(traj_path),
            "time_source": time_src,
            "n_atoms": n_atoms,
            "n_li": n_li,
            "n_frames_full": n_full,
            "total_ps_full": round(float(times_full[-1]), 3),
            "n_frames_trunc": int(len(frames)),
            "trunc_ps": round(float(times[-1]), 3),
            "dt_ps": round(dt_ps, 5),
            "equil_ps": equil_ps,
            "effective_prod_ps": round(eff_ps, 3),
            "primary_window_ps": primary["window_ps"],
            "D_1e5_cm2_s": round(primary["D_1e5_cm2_s"], 4) if primary["D_1e5_cm2_s"] is not None else None,
            "r2": round(primary["r2"], 6) if primary["r2"] is not None else None,
            "sens_min_1e5": round(d_min, 4) if d_min is not None else None,
            "sens_max_1e5": round(d_max, 4) if d_max is not None else None,
            "subwindow_std_1e5": unc["std_1e5"],
            "subwindow_cv_pct": unc["cv_pct"],
            "subwindow_d_1e5": unc["d_sub_1e5"],
            "sensitivity": sens_list,
        }
        scheme_res["temps"][str(tk)] = t_entry
        main_rows.append(
            {
                "scheme": scheme_name,
                "drift_mode": drift_mode,
                "temp_k": tk,
                "n_atoms": n_atoms,
                "total_ps_full": t_entry["total_ps_full"],
                "trunc_ps": t_entry["trunc_ps"],
                "eff_ps": t_entry["effective_prod_ps"],
                "dt_ps": t_entry["dt_ps"],
                "primary_window_ps": t_entry["primary_window_ps"],
                "D_1e5_cm2_s": t_entry["D_1e5_cm2_s"],
                "r2": t_entry["r2"],
                "sens_range_1e5": f"[{t_entry['sens_min_1e5']}, {t_entry['sens_max_1e5']}]",
                "sub_std_1e5": t_entry["subwindow_std_1e5"],
                "sub_cv_pct": t_entry["subwindow_cv_pct"],
            }
        )

    # Check 1100 K vs 900 K inversion per window
    inversions: dict[str, Any] = {}
    for w0, w1 in SENSITIVITY_WINDOWS_PS:
        wkey = f"[{w0:g},{w1:g}]"
        d900 = next(r["D_1e5_cm2_s"] for r in sens_rows if r["temp_k"] == 900 and r["window_ps"] == wkey)
        d1100 = next(r["D_1e5_cm2_s"] for r in sens_rows if r["temp_k"] == 1100 and r["window_ps"] == wkey)
        if d900 is not None and d1100 is not None:
            inversions[wkey] = {
                "D_900K_1e5": d900,
                "D_1100K_1e5": d1100,
                "diff_1100_minus_900": round(d1100 - d900, 4),
                "is_1100K_below_900K": bool(d1100 < d900),
            }
    scheme_res["inversion_1100_vs_900"] = inversions
    return scheme_res, main_rows, sens_rows


def build_markdown(summary: dict[str, Any], main_rows: list[dict[str, Any]], sens_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Recheck 02: Equal 50 ps MSD & D Recomputation",
        "",
        f"- Truncated duration: `{summary['truncate_ps']} ps`",
        f"- Equilibration discarded: `{summary['equil_ps']} ps`",
        f"- Primary MSD fit window (lag tau): `{summary['primary_window_ps']} ps` (multi-origin time-averaged MSD)",
        f"- Drift correction primary mode: `{summary['primary_drift_mode']}` (host = non-Li skeleton mean displacement removed)",
        "- Note: No diffusion accuracy is reported because no matched DFT/reference D exists for this configuration.",
        "",
        "## Primary Summary Table (Units: D in 10^-5 cm^2/s)",
        "| Scheme | Drift | T (K) | N_atoms | Full (ps) | Trunc (ps) | Eff (ps) | dt (ps) | D (10^-5 cm^2/s) | R^2 | Sens Range [5-25,10-35,10-45] | Sub std | Sub CV% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in main_rows:
        lines.append(
            f"| {r['scheme']} | {r['drift_mode']} | {r['temp_k']} | {r['n_atoms']} | {r['total_ps_full']} | "
            f"{r['trunc_ps']} | {r['eff_ps']} | {r['dt_ps']} | {r['D_1e5_cm2_s']} | {r['r2']} | "
            f"{r['sens_range_1e5']} | {r['sub_std_1e5']} | {r['sub_cv_pct']} |"
        )
    lines += [
        "",
        "## 1100 K vs 900 K Inversion Check",
        "| Scheme | Drift | Window (ps) | D(900K) | D(1100K) | D(1100)-D(900) | 1100K < 900K? |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for key, sdata in summary["schemes"].items():
        for wkey, inv in sdata["inversion_1100_vs_900"].items():
            lines.append(
                f"| {key} | {sdata['drift_mode']} | {wkey} | {inv['D_900K_1e5']} | {inv['D_1100K_1e5']} | "
                f"{inv['diff_1100_minus_900']} | {inv['is_1100K_below_900K']} |"
            )
    lines += [
        "",
        "## Sensitivity Detail (all fit windows)",
        "| Scheme | Drift | T (K) | Window (ps) | n_pts | D (10^-5 cm^2/s) | R^2 |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for r in sens_rows:
        lines.append(
            f"| {r['scheme']} | {r['drift_mode']} | {r['temp_k']} | {r['window_ps']} | {r['n_points']} | "
            f"{r['D_1e5_cm2_s']} | {r['r2']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Recheck 02: Equal 50 ps MSD/D recomputation.")
    parser.add_argument("--project-root", type=Path, default=Path.home() / "dmy")
    parser.add_argument("--truncate-ps", type=float, default=50.0)
    parser.add_argument("--equil-ps", type=float, default=5.0)
    parser.add_argument("--drift-mode", choices=("host", "com", "none"), default="host")
    parser.add_argument("--also-none-drift", action="store_true", default=True)
    args = parser.parse_args()

    project_root = args.project_root.expanduser().resolve()
    out_dir = Path(__file__).resolve().parent / "out_recheck_02"
    out_dir.mkdir(parents=True, exist_ok=True)

    scheme_dirs = {
        "orb_v3_single_100ps": project_root / "runs" / "stage3_ft" / "md" / "s3_ft_single",
        "committee_3m_50ps": project_root / "runs" / "stage3_ft" / "md" / "s3_ft_committee",
    }

    modes = [args.drift_mode]
    if args.also_none_drift and "none" not in modes:
        modes.append("none")

    schemes_out: dict[str, Any] = {}
    all_main_rows: list[dict[str, Any]] = []
    all_sens_rows: list[dict[str, Any]] = []

    for mode in modes:
        for s_name, s_dir in scheme_dirs.items():
            key = f"{s_name}__{mode}"
            res, m_rows, s_rows = analyze_scheme(s_name, s_dir, args.truncate_ps, args.equil_ps, mode)
            schemes_out[key] = res
            all_main_rows.extend(m_rows)
            all_sens_rows.extend(s_rows)

    summary = {
        "project_root": str(project_root),
        "truncate_ps": args.truncate_ps,
        "equil_ps": args.equil_ps,
        "primary_window_ps": f"[{PRIMARY_WINDOW_PS[0]:g},{PRIMARY_WINDOW_PS[1]:g}]",
        "primary_drift_mode": args.drift_mode,
        "schemes": schemes_out,
    }

    (out_dir / "recheck_02_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with (out_dir / "recheck_02_msd_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_main_rows[0].keys()))
        w.writeheader()
        w.writerows(all_main_rows)

    with (out_dir / "recheck_02_sensitivity.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_sens_rows[0].keys()))
        w.writeheader()
        w.writerows(all_sens_rows)

    md_text = build_markdown(summary, all_main_rows, all_sens_rows)
    (out_dir / "recheck_02_report.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)
    print(f"[RECHECK-02] outputs written -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
