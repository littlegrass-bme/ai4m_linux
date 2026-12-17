#!/usr/bin/env python3
"""Compute Li+ MSD, diffusion coefficients D(T), and Arrhenius Ea from MD trajectories."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from ase.io import read


DEFAULT_MD_DIR = Path("~/mlip_project/runs/md")
DEFAULT_OUT_JSON = Path("~/mlip_project/runs/md/diffusion_summary.json")
KB_EV_K = 8.617333262e-5
REF_EA_MID = 0.205  # PBE-AIMD LGPS literature range: 0.19 - 0.22 eV


def unwrap_li_positions(frames: list[Any]) -> np.ndarray:
    """Unwrap PBC trajectories, remove total COM drift, and return Li coordinates (F, N_Li, 3)."""
    n_frames = len(frames)
    n_atoms = len(frames[0])
    atomic_nums = frames[0].get_atomic_numbers()
    li_mask = atomic_nums == 3
    masses = frames[0].get_masses()

    cell = frames[0].cell.array
    inv_cell = np.linalg.inv(cell)

    frac = np.empty((n_frames, n_atoms, 3), dtype=np.float64)
    for idx, atoms in enumerate(frames):
        frac[idx] = atoms.get_positions() @ inv_cell

    unwrapped_frac = np.empty_like(frac)
    unwrapped_frac[0] = frac[0]
    for idx in range(1, n_frames):
        df = frac[idx] - frac[idx - 1]
        df -= np.round(df)
        unwrapped_frac[idx] = unwrapped_frac[idx - 1] + df

    pos_unwrapped = unwrapped_frac @ cell
    com = np.average(pos_unwrapped, axis=1, weights=masses)[:, None, :]
    pos_corr = pos_unwrapped - (com - com[0:1])
    return pos_corr[:, li_mask, :]


def load_diag_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read time_ps, temp_K, and sigma_f_li_mev_a from diagnostic CSV."""
    times, temps, sigmas = [], [], []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            times.append(float(row["time_ps"]))
            temps.append(float(row["temp_K"]))
            sigmas.append(float(row["sigma_f_li_mev_a"]))
    return np.asarray(times), np.asarray(temps), np.asarray(sigmas)


def compute_msd_and_d(
    li_pos: np.ndarray,
    times_ps: np.ndarray,
    equil_frac: float,
) -> tuple[float, float, float]:
    """Compute multi-origin MSD slope and diffusion coefficient D (cm^2/s)."""
    start_idx = int(len(li_pos) * equil_frac)
    prod_pos = li_pos[start_idx:]
    prod_times = times_ps[start_idx:]
    n_prod = len(prod_pos)
    if n_prod < 20:
        raise ValueError(f"Too few production frames ({n_prod}) after equilibration.")

    dt_frame = float(np.median(np.diff(prod_times)))
    max_lag = int(n_prod * 0.8)
    lags = np.arange(1, max_lag + 1)
    msd = np.empty(len(lags), dtype=np.float64)

    for i, lag in enumerate(lags):
        disp = prod_pos[lag:] - prod_pos[:-lag]
        msd[i] = float(np.mean(np.sum(disp ** 2, axis=-1)))

    lag_times = lags * dt_frame
    fit_lo = int(len(lags) * 0.2)
    fit_hi = int(len(lags) * 0.8)
    slope, _ = np.polyfit(lag_times[fit_lo:fit_hi], msd[fit_lo:fit_hi], 1)
    r_mat = np.corrcoef(lag_times[fit_lo:fit_hi], msd[fit_lo:fit_hi])
    msd_r2 = float(r_mat[0, 1] ** 2)
    d_cm2_s = float((slope / 6.0) * 1e-4)  # 1 A^2/ps = 1e-4 cm^2/s
    return d_cm2_s, msd_r2, float(msd[-1])


def analyze_tag(tag_dir: Path, equil_frac: float) -> dict[str, Any]:
    """Analyze all temperature trajectories inside one run tag directory."""
    traj_files = sorted(tag_dir.glob("md_*K.traj"))
    if not traj_files:
        raise FileNotFoundError(f"No md_*K.traj found in {tag_dir}")

    temp_entries: list[dict[str, Any]] = []
    for tpath in traj_files:
        match = re.search(r"md_(\d+)K\.traj$", tpath.name)
        if not match:
            continue
        temp_k = int(match.group(1))
        csv_path = tag_dir / f"diag_{temp_k}K.csv"
        frames = read(str(tpath), index=":")
        times_ps, temps_log, sigmas_log = load_diag_csv(csv_path)

        n_min = min(len(frames), len(times_ps))
        frames = frames[:n_min]
        times_ps = times_ps[:n_min]
        temps_log = temps_log[:n_min]
        sigmas_log = sigmas_log[:n_min]

        li_pos = unwrap_li_positions(frames)
        d_cm2_s, msd_r2, msd_end = compute_msd_and_d(li_pos, times_ps, equil_frac)
        eq_idx = int(n_min * equil_frac)

        temp_entries.append(
            {
                "temp_k": temp_k,
                "n_frames": n_min,
                "total_ps": float(times_ps[-1] - times_ps[0]),
                "temp_mean_k": float(np.mean(temps_log[eq_idx:])),
                "sigma_li_mean_mev_a": float(np.mean(sigmas_log[eq_idx:])),
                "D_cm2_s": d_cm2_s,
                "msd_r2": msd_r2,
                "msd_end_a2": msd_end,
            }
        )

    temp_entries.sort(key=lambda x: x["temp_k"])
    t_arr = np.array([e["temp_k"] for e in temp_entries], dtype=np.float64)
    d_arr = np.array([e["D_cm2_s"] for e in temp_entries], dtype=np.float64)

    valid = d_arr > 0
    if np.sum(valid) < 2:
        raise ValueError(f"Tag {tag_dir.name}: need >=2 positive D(T) points for Arrhenius fit.")

    x = 1.0 / (KB_EV_K * t_arr[valid])
    y = np.log(d_arr[valid])
    neg_ea, ln_d0 = np.polyfit(x, y, 1)
    ea_ev = float(-neg_ea)
    r2_arrh = float(np.corrcoef(x, y)[0, 1] ** 2)
    d0_cm2_s = float(np.exp(ln_d0))

    return {
        "tag": tag_dir.name,
        "Ea_eV": ea_ev,
        "abs_err_vs_ref_mid_eV": abs(ea_ev - REF_EA_MID),
        "D0_cm2_s": d0_cm2_s,
        "arrhenius_r2": r2_arrh,
        "sigma_li_overall_mev_a": float(np.mean([e["sigma_li_mean_mev_a"] for e in temp_entries])),
        "temperatures": temp_entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze LGPS Li+ diffusion and Arrhenius Ea.")
    parser.add_argument("--md-dir", type=Path, default=DEFAULT_MD_DIR)
    parser.add_argument("--tags", nargs="+", default=[])
    parser.add_argument("--equil-frac", type=float, default=0.2)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    md_dir = args.md_dir.expanduser().resolve()
    if args.tags:
        tag_dirs = [md_dir / t for t in args.tags]
    else:
        tag_dirs = sorted(p for p in md_dir.iterdir() if p.is_dir() and list(p.glob("md_*K.traj")))

    if not tag_dirs:
        raise FileNotFoundError(f"No MD run directories with md_*K.traj found under {md_dir}")

    results: list[dict[str, Any]] = []
    for tdir in tag_dirs:
        results.append(analyze_tag(tdir, args.equil_frac))

    print(f"[DIFF-REF] LGPS PBE-AIMD benchmark Ea = 0.19 - 0.22 eV (mid {REF_EA_MID:.3f} eV)")
    print(f"[DIFF-SUM] {'Tag':<14} {'Ea(eV)':>7} {'|dEa|':>7} {'Arrh_R2':>8} {'sig_Li':>7} {'Status':>7}")
    for res in results:
        dea = res["abs_err_vs_ref_mid_eV"]
        status = "PASS" if (dea <= 0.05 and res["arrhenius_r2"] >= 0.90) else "CHECK"
        print(
            f"           {res['tag']:<14} {res['Ea_eV']:7.4f} {dea:7.4f} "
            f"{res['arrhenius_r2']:8.4f} {res['sigma_li_overall_mev_a']:7.1f} {status:>7}"
        )

    print(f"[DIFF-DT ] {'Tag':<14} {'T(K)':>5} {'D(cm2/s)':>11} {'MSD_R2':>7} {'MSD_end(A2)':>11} {'sig_Li':>7}")
    for res in results:
        for e in res["temperatures"]:
            print(
                f"           {res['tag']:<14} {e['temp_k']:5d} {e['D_cm2_s']:11.3e} "
                f"{e['msd_r2']:7.4f} {e['msd_end_a2']:11.2f} {e['sigma_li_mean_mev_a']:7.1f}"
            )

    out_json = args.out_json.expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[OUT     ] saved -> {out_json}")


if __name__ == "__main__":
    main()
