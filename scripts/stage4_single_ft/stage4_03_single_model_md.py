#!/usr/bin/env python3
"""Stage 4 Day 3: Single-model 100 ps x multi-seed NVT Langevin MD and MSD/Arrhenius summary.

Clean, standalone script (no password, no weight download, no overwrite of upstream files).
Supports resume by frame count, host-drift-corrected multi-origin MSD, sensitivity windows,
Arrhenius fit (Ea, R^2), and 1300 K minimum interatomic distance lower bound (r_min).
Does NOT compute diffusion accuracy because no matched AIMD reference is assumed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

KB_EV_K = 8.617333262e-5


def parse_csv_floats(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_csv_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_windows(text: str) -> list[tuple[float, float]]:
    wins: list[tuple[float, float]] = []
    for item in text.split(","):
        s = item.strip()
        if not s:
            continue
        a, b = s.split(":")
        wins.append((float(a), float(b)))
    return wins


def load_calculator(model_type: str, ckpt: str, device: str) -> Any:
    if model_type == "orb_v3_omat":
        import torch
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.calculator import ORBCalculator

        orb_ret = pretrained.orb_v3_conservative_inf_omat(device=device, precision="float32-high", compile=False)
        orbff = orb_ret[0] if isinstance(orb_ret, tuple) else orb_ret
        if ckpt:
            sd = torch.load(ckpt, map_location=device)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            orbff.load_state_dict(sd, strict=True)
        orbff.eval()
        return ORBCalculator(orbff, device=device)

    if model_type == "mace":
        from mace.calculators import MACECalculator

        if not ckpt:
            raise ValueError("mace requires --ckpt pointing to a local .model file")
        return MACECalculator(model_paths=ckpt, default_dtype="float32", device=device)

    if model_type == "sevenn":
        import torch
        from sevenn.calculator import SevenNetCalculator

        calc = SevenNetCalculator(model="7net-l3i5", device=device)
        if ckpt:
            sd = torch.load(ckpt, map_location=device)
            if isinstance(sd, dict) and "model_state_dict" in sd:
                sd = sd["model_state_dict"]
            calc.model.load_state_dict(sd, strict=True)
        calc.model.eval()
        return calc

    if model_type == "pet_omat_s":
        from upet.calculator import UPETCalculator

        if ckpt:
            return UPETCalculator(checkpoint_path=ckpt, device=device)
        return UPETCalculator(model="pet-omat-s", version="1.0.0", device=device)

    raise ValueError(f"Unsupported --model-type: {model_type}")


def count_traj_frames(traj_path: Path) -> int:
    if not traj_path.exists():
        return 0
    from ase.io import Trajectory

    tr = Trajectory(str(traj_path), "r")
    try:
        return len(tr)
    finally:
        tr.close()


def run_single_md(
    init_atoms: Any,
    calc: Any,
    temp_k: float,
    seed: int,
    dt_fs: float,
    steps: int,
    interval: int,
    friction_per_fs: float,
    traj_path: Path,
    diag_path: Path,
) -> float:
    from ase import units
    from ase.io import Trajectory
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    atoms = init_atoms.copy()
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp_k, rng=rng)
    Stationary(atoms)
    atoms.calc = calc

    dyn = Langevin(
        atoms,
        timestep=dt_fs * units.fs,
        temperature_K=temp_k,
        friction=friction_per_fs / units.fs,
        rng=rng,
    )

    t0 = time.time()
    traj = Trajectory(str(traj_path), "w", atoms)
    f_csv = diag_path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(f_csv)
    writer.writerow(["step", "time_ps", "temp_K", "epot_eV", "ekin_eV", "etot_eV"])

    def record(step_idx: int) -> None:
        traj.write(atoms)
        ep = float(atoms.get_potential_energy())
        ek = float(atoms.get_kinetic_energy())
        tk = float(atoms.get_temperature())
        tps = step_idx * dt_fs / 1000.0
        writer.writerow([step_idx, f"{tps:.4f}", f"{tk:.2f}", f"{ep:.6f}", f"{ek:.6f}", f"{ep + ek:.6f}"])

    try:
        record(0)
        done = 0
        while done < steps:
            chunk = min(interval, steps - done)
            dyn.run(chunk)
            done += chunk
            record(done)
    finally:
        traj.close()
        f_csv.close()

    return time.time() - t0


def load_times_ps(diag_path: Path, n_frames: int, fallback_dt_ps: float) -> np.ndarray:
    if diag_path.exists():
        vals: list[float] = []
        with diag_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                vals.append(float(row["time_ps"]))
        if len(vals) >= n_frames:
            return np.asarray(vals[:n_frames], dtype=np.float64)
    return np.arange(n_frames, dtype=np.float64) * fallback_dt_ps


def unwrap_positions(frames: list[Atoms]) -> np.ndarray:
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


def host_drift_correct(unwrapped: np.ndarray, atomic_numbers: np.ndarray) -> np.ndarray:
    host_mask = atomic_numbers != 3
    drift = np.mean(unwrapped[:, host_mask, :] - unwrapped[0:1, host_mask, :], axis=1, keepdims=True)
    return unwrapped - drift


def multi_origin_msd(pos_li: np.ndarray) -> np.ndarray:
    t_len = pos_li.shape[0]
    msd = np.zeros(t_len, dtype=np.float64)
    for lag in range(1, t_len):
        diff = pos_li[lag:] - pos_li[:-lag]
        msd[lag] = float(np.mean(np.sum(diff ** 2, axis=-1)))
    return msd


def fit_d_window(lag_ps: np.ndarray, msd_a2: np.ndarray, w0: float, w1: float) -> dict[str, Any]:
    mask = (lag_ps >= w0) & (lag_ps <= w1)
    n_pts = int(np.sum(mask))
    if n_pts < 5:
        return {"window_ps": f"[{w0:g},{w1:g}]", "n_points": n_pts, "D_1e5_cm2_s": None, "r2": None}
    x = lag_ps[mask]
    y = msd_a2[mask]
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    d_1e5 = (slope / 6.0) * 10.0  # 1 A^2/ps = 1e-4 cm^2/s = 10 * 1e-5 cm^2/s
    return {
        "window_ps": f"[{w0:g},{w1:g}]",
        "n_points": n_pts,
        "D_1e5_cm2_s": float(d_1e5),
        "r2": float(r2),
        "slope_a2_ps": float(slope),
    }


def compute_r_min_lower_bound(frames: list[Atoms], max_samples: int = 120) -> float:
    stride = max(1, len(frames) // max_samples)
    mins: list[float] = []
    for at in frames[::stride]:
        dmat = at.get_all_distances(mic=True)
        np.fill_diagonal(dmat, np.inf)
        mins.append(float(np.min(dmat)))
    return float(np.min(mins))


def analyze_run(
    traj_path: Path,
    diag_path: Path,
    equil_ps: float,
    primary_win: tuple[float, float],
    sens_wins: list[tuple[float, float]],
    fallback_dt_ps: float,
) -> dict[str, Any]:
    from ase.io import read

    frames = read(str(traj_path), index=":")
    times = load_times_ps(diag_path, len(frames), fallback_dt_ps)
    z = frames[0].get_atomic_numbers().astype(np.int32)
    li_mask = z == 3

    unwrapped = unwrap_positions(frames)
    corrected = host_drift_correct(unwrapped, z)
    eq_mask = times >= equil_ps - 1e-9
    prod_li = corrected[eq_mask][:, li_mask, :]
    lag_ps = times[eq_mask] - times[eq_mask][0]
    msd = multi_origin_msd(prod_li)

    primary = fit_d_window(lag_ps, msd, primary_win[0], primary_win[1])
    sensitivity = [fit_d_window(lag_ps, msd, w0, w1) for w0, w1 in sens_wins]
    d_vals = [s["D_1e5_cm2_s"] for s in sensitivity if s["D_1e5_cm2_s"] is not None]

    return {
        "n_atoms": int(len(z)),
        "n_li": int(np.sum(li_mask)),
        "n_frames": len(frames),
        "total_ps": round(float(times[-1]), 3),
        "equil_ps": equil_ps,
        "eff_prod_ps": round(float(lag_ps[-1]), 3),
        "primary_window_ps": primary["window_ps"],
        "D_1e5_cm2_s": round(primary["D_1e5_cm2_s"], 5) if primary["D_1e5_cm2_s"] is not None else None,
        "r2": round(primary["r2"], 6) if primary["r2"] is not None else None,
        "sens_min_1e5": round(min(d_vals), 5) if d_vals else None,
        "sens_max_1e5": round(max(d_vals), 5) if d_vals else None,
        "sensitivity": sensitivity,
        "r_min_a": round(compute_r_min_lower_bound(frames), 4),
    }


def fit_arrhenius(temp_means: list[tuple[float, float]]) -> dict[str, Any]:
    valid = [(t, d) for t, d in temp_means if d is not None and d > 0.0]
    if len(valid) < 2:
        return {"Ea_eV": None, "D0_1e5_cm2_s": None, "r2": None, "n_temps": len(valid)}
    inv_kt = np.array([1.0 / (KB_EV_K * t) for t, _ in valid], dtype=np.float64)
    ln_d = np.array([math.log(d) for _, d in valid], dtype=np.float64)
    slope, intercept = np.polyfit(inv_kt, ln_d, 1)
    y_hat = slope * inv_kt + intercept
    ss_res = float(np.sum((ln_d - y_hat) ** 2))
    ss_tot = float(np.sum((ln_d - np.mean(ln_d)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "Ea_eV": round(float(-slope), 5),
        "D0_1e5_cm2_s": round(float(math.exp(intercept)), 5),
        "r2": round(float(r2), 6),
        "n_temps": len(valid),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 single-model 100 ps x multi-seed NVT Langevin MD.")
    parser.add_argument("--model-type", choices=("orb_v3_omat", "mace", "sevenn", "pet_omat_s"), required=True)
    parser.add_argument("--ckpt", type=str, default="", help="Local checkpoint path (empty = pretrained zero-shot).")
    parser.add_argument("--run-tag", type=str, default="", help="Output tag name under out_stage4_md.")
    parser.add_argument("--project-root", type=Path, default=Path.home() / "dmy")
    parser.add_argument("--struct", type=Path, default=None, help="Initial structure CIF/POSCAR/XYZ (default: lgps_md_100.cif).")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--temps", type=str, default="700,900,1100,1300")
    parser.add_argument("--seeds", type=str, default="42,100")
    parser.add_argument("--duration-ps", type=float, default=100.0)
    parser.add_argument("--dt-fs", type=float, default=2.0)
    parser.add_argument("--interval", type=int, default=25)
    parser.add_argument("--friction", type=float, default=0.02, help="Langevin friction in 1/fs.")
    parser.add_argument("--equil-ps", type=float, default=10.0)
    parser.add_argument("--fit-window", type=str, default="15.0:65.0")
    parser.add_argument("--sens-windows", type=str, default="10.0:50.0,15.0:65.0,20.0:80.0")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    project_root = args.project_root.expanduser().resolve()
    struct_path = (args.struct.expanduser().resolve() if args.struct else project_root / "data" / "processed" / "lgps_md_100.cif")
    run_tag = args.run_tag or (f"{args.model_type}_ft" if args.ckpt else f"{args.model_type}_zs")
    out_dir = (args.out_dir.expanduser().resolve() if args.out_dir else Path(__file__).resolve().parent / "out_stage4_md" / run_tag)

    temps = parse_csv_floats(args.temps)
    seeds = parse_csv_ints(args.seeds)
    steps = int(round((args.duration_ps * 1000.0) / args.dt_fs))
    target_frames = steps // args.interval + 1
    dt_frame_ps = args.dt_fs * args.interval / 1000.0
    primary_win = parse_windows(args.fit_window)[0]
    sens_wins = parse_windows(args.sens_windows)

    if args.dry_run:
        plan = {
            "run_tag": run_tag,
            "model_type": args.model_type,
            "ckpt": args.ckpt or "(pretrained zero-shot)",
            "struct": str(struct_path),
            "out_dir": str(out_dir),
            "temps_K": temps,
            "seeds": seeds,
            "n_runs": len(temps) * len(seeds),
            "duration_ps": args.duration_ps,
            "dt_fs": args.dt_fs,
            "interval": args.interval,
            "ps_per_frame": dt_frame_ps,
            "steps_per_run": steps,
            "target_frames_per_run": target_frames,
            "total_frames_all_runs": target_frames * len(temps) * len(seeds),
            "equil_ps": args.equil_ps,
            "primary_window_ps": list(primary_win),
            "sens_windows_ps": [list(w) for w in sens_wins],
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    if not struct_path.exists():
        raise FileNotFoundError(f"Structure not found: {struct_path}")
    from ase.io import read

    out_dir.mkdir(parents=True, exist_ok=True)
    init_atoms = read(str(struct_path))

    # Resume check before loading model
    pending: list[tuple[float, int, Path, Path]] = []
    all_jobs: list[tuple[float, int, Path, Path]] = []
    for tk in temps:
        for seed in seeds:
            tr = out_dir / f"md_{int(tk)}K_seed{seed}.traj"
            dg = out_dir / f"diag_{int(tk)}K_seed{seed}.csv"
            all_jobs.append((tk, seed, tr, dg))
            if count_traj_frames(tr) < target_frames:
                pending.append((tk, seed, tr, dg))

    if pending:
        calc = load_calculator(args.model_type, args.ckpt, args.device)
        for tk, seed, tr, dg in pending:
            elapsed = run_single_md(
                init_atoms=init_atoms,
                calc=calc,
                temp_k=tk,
                seed=seed,
                dt_fs=args.dt_fs,
                steps=steps,
                interval=args.interval,
                friction_per_fs=args.friction,
                traj_path=tr,
                diag_path=dg,
            )
            ms_per_step = (elapsed / max(steps, 1)) * 1000.0
            est_100ps_min = (ms_per_step * 50000.0) / 60000.0
            print(
                f"[STAGE4-MD] {run_tag} T={int(tk)}K seed={seed} done in {elapsed:.1f}s "
                f"({ms_per_step:.2f} ms/step, est 100ps={est_100ps_min:.1f} min, 8x100ps={est_100ps_min * 8:.1f} min) -> {tr.name}",
                flush=True,
            )
    else:
        print(f"[STAGE4-MD] {run_tag} all {len(all_jobs)} trajectories already >= {target_frames} frames, skipping MD.", flush=True)

    run_rows: list[dict[str, Any]] = []
    by_temp: dict[int, list[dict[str, Any]]] = {int(t): [] for t in temps}
    for tk, seed, tr, dg in all_jobs:
        res = analyze_run(tr, dg, args.equil_ps, primary_win, sens_wins, dt_frame_ps)
        row = {
            "run_tag": run_tag,
            "model_type": args.model_type,
            "temp_k": int(tk),
            "seed": seed,
            "n_atoms": res["n_atoms"],
            "n_li": res["n_li"],
            "n_frames": res["n_frames"],
            "total_ps": res["total_ps"],
            "eff_prod_ps": res["eff_prod_ps"],
            "primary_window_ps": res["primary_window_ps"],
            "D_1e5_cm2_s": res["D_1e5_cm2_s"],
            "r2": res["r2"],
            "sens_min_1e5": res["sens_min_1e5"],
            "sens_max_1e5": res["sens_max_1e5"],
            "r_min_a": res["r_min_a"],
        }
        run_rows.append(row)
        by_temp[int(tk)].append(res)

    temp_summary: dict[str, Any] = {}
    arr_points: list[tuple[float, float]] = []
    for tk in temps:
        ti = int(tk)
        ds = [r["D_1e5_cm2_s"] for r in by_temp[ti] if r["D_1e5_cm2_s"] is not None]
        rmins = [r["r_min_a"] for r in by_temp[ti]]
        mean_d = float(np.mean(ds)) if ds else None
        std_d = float(np.std(ds, ddof=0)) if len(ds) >= 2 else 0.0
        temp_summary[str(ti)] = {
            "n_seeds": len(by_temp[ti]),
            "D_mean_1e5_cm2_s": round(mean_d, 5) if mean_d is not None else None,
            "D_std_1e5_cm2_s": round(std_d, 5) if mean_d is not None else None,
            "r_min_lower_bound_a": round(float(np.min(rmins)), 4) if rmins else None,
        }
        if mean_d is not None:
            arr_points.append((float(ti), mean_d))

    arrhenius = fit_arrhenius(arr_points)
    max_t = str(int(max(temps)))
    summary = {
        "run_tag": run_tag,
        "model_type": args.model_type,
        "ckpt": args.ckpt,
        "struct": str(struct_path),
        "temps_K": [int(t) for t in temps],
        "seeds": seeds,
        "duration_ps": args.duration_ps,
        "dt_fs": args.dt_fs,
        "interval": args.interval,
        "equil_ps": args.equil_ps,
        "drift_mode": "host",
        "primary_window_ps": f"[{primary_win[0]:g},{primary_win[1]:g}]",
        "note": "No matched AIMD reference D exists; diffusion accuracy is intentionally not reported.",
        "temp_summary": temp_summary,
        "arrhenius": arrhenius,
        f"r_min_{max_t}K_lower_bound_a": temp_summary[max_t]["r_min_lower_bound_a"],
        "runs": run_rows,
    }

    with (out_dir / "stage4_md_runs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(run_rows[0].keys()))
        w.writeheader()
        w.writerows(run_rows)
    (out_dir / "stage4_md_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[STAGE4-MD-SUMMARY] {run_tag} | Ea={arrhenius['Ea_eV']} eV (R^2={arrhenius['r2']}) | "
        f"r_min({max_t}K)={summary[f'r_min_{max_t}K_lower_bound_a']} A -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
