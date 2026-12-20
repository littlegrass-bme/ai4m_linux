#!/usr/bin/env python3
"""Accelerated Stage 3 3-model committee 100 ps MD runner (4-T parallel + ThreadPool(3)).

Preserves existing valid s3_ft_single 100 ps trajectories, executes 700/900/1100/1300 K
in parallel subprocesses (each evaluating ORB-v3 / MACE-OMAT-0 FT / SevenNet FT concurrently),
then computes NVE conservation + 4-metric anti-shake summary + Stage 3 Chinese plots.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.io import Trajectory, read
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_config as cfg


def _load_mod(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ParallelCommitteeCalculator(Calculator):
    """ThreadPool-parallel heterogeneous MLIP committee calculator (energy + forces + sigma_Li)."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, calcs: list[Calculator], weights: list[float], max_workers: int | None = None) -> None:
        super().__init__()
        if len(calcs) != len(weights) or not calcs:
            raise ValueError("calcs and weights must be non-empty and same length")
        w = np.asarray(weights, dtype=np.float64)
        self.weights = w / np.sum(w)
        self.calcs = calcs
        self.last_sigma_f_li = 0.0
        self._pool = ThreadPoolExecutor(max_workers=max_workers or len(calcs))

    def _eval_one(self, idx: int, atoms_base: Atoms) -> tuple[float, np.ndarray]:
        aa = atoms_base.copy()
        aa.calc = self.calcs[idx]
        e = float(aa.get_potential_energy())
        f = np.asarray(aa.get_forces(), dtype=np.float64)
        return e, f

    def calculate(self, atoms: Atoms | None = None, properties=None, system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        assert atoms is not None
        base = atoms.copy()
        base.calc = None
        if len(self.calcs) == 1:
            e, f = self._eval_one(0, base)
            self.last_sigma_f_li = 0.0
            self.results = {"energy": e, "free_energy": e, "forces": f}
            return

        futures = [self._pool.submit(self._eval_one, i, base) for i in range(len(self.calcs))]
        res = [ft.result() for ft in futures]
        energies = np.array([r[0] for r in res], dtype=np.float64)
        forces_stack = np.stack([r[1] for r in res], axis=0)  # (K, N, 3)

        e_mix = float(np.sum(self.weights * energies))
        f_mix = np.tensordot(self.weights, forces_stack, axes=(0, 0))

        li_mask = atoms.get_atomic_numbers() == 3
        if np.any(li_mask):
            f_li = forces_stack[:, li_mask, :] * 1000.0  # meV/A
            self.last_sigma_f_li = float(np.sqrt(np.mean(np.std(f_li, axis=0, ddof=0) ** 2)))
        else:
            self.last_sigma_f_li = 0.0
        self.results = {"energy": e_mix, "free_energy": e_mix, "forces": f_mix}


def enable_torch_fast_flags() -> None:
    import torch

    torch.set_default_dtype(torch.float32)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def run_temp_worker(temp_k: float, duration_ps: float, dt_fs: float, interval: int, out_dir: Path) -> None:
    enable_torch_fast_flags()
    s305 = _load_mod("s305_mod", cfg.S3_SCRIPTS_DIR / "s3_05_run_md_antishake.py")
    stack_data = json.loads((cfg.S3_RUNS_DIR / "stacking" / "s3_stacking_summary.json").read_text(encoding="utf-8"))
    train_data = json.loads((cfg.S3_MODELS_DIR / "train_summary.json").read_text(encoding="utf-8"))

    def resolve_ckpt(tag: str) -> str:
        if tag.endswith("_zs"):
            return ""
        base = tag[:-3] if tag.endswith("_ft") else tag
        return str(train_data.get(base, {}).get("checkpoint", ""))

    comm_info = stack_data["selected_md_committee"]
    comm_tags: list[str] = comm_info["models"]
    comm_weights: list[float] = [float(comm_info["weights"][t]) for t in comm_tags]

    calcs = [s305.load_stage3_ase_calculator(t, resolve_ckpt(t), "cuda") for t in comm_tags]
    comm_calc = ParallelCommitteeCalculator(calcs, comm_weights, max_workers=len(calcs))

    atoms = read(str(cfg.MD_LGPS_100))
    rng = np.random.default_rng(42 + int(temp_k))
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp_k, rng=rng)
    Stationary(atoms)
    atoms.calc = comm_calc

    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / f"md_{int(temp_k)}K.traj"
    csv_path = out_dir / f"diag_{int(temp_k)}K.csv"
    steps = int(round((duration_ps * 1000.0) / dt_fs))

    dyn = Langevin(atoms, timestep=dt_fs * units.fs, temperature_K=temp_k, friction=0.02 / units.fs)
    traj = Trajectory(str(traj_path), "w", atoms)
    csv_f = csv_path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    writer.writerow(["step", "time_ps", "temp_K", "epot_eV", "ekin_eV", "etot_eV", "sigma_f_li_mev_a"])

    t_list: list[float] = []
    t_start = time.perf_counter()

    def record(step_i: int) -> None:
        ep = float(atoms.get_potential_energy())
        ek = float(atoms.get_kinetic_energy())
        tk = float(atoms.get_temperature())
        sig = float(comm_calc.last_sigma_f_li)
        t_list.append(tk)
        traj.write(atoms)
        writer.writerow([step_i, f"{step_i * dt_fs / 1000.0:.4f}", f"{tk:.2f}", f"{ep:.5f}", f"{ek:.5f}", f"{ep + ek:.5f}", f"{sig:.3f}"])
        if step_i % 500 == 0:
            csv_f.flush()

    record(0)
    chunk = 2500 if steps >= 2500 else max(interval, steps)
    done = 0
    try:
        while done < steps:
            n_run = min(chunk, steps - done)
            for _ in range(0, n_run, interval):
                sub = min(interval, steps - done)
                dyn.run(sub)
                done += sub
                record(done)
            elapsed = time.perf_counter() - t_start
            ms_step = elapsed / max(done, 1) * 1000.0
            eta_min = ms_step * (steps - done) / 60000.0
            t_avg = float(np.mean(t_list[-20:])) if t_list else 0.0
            print(
                f"[PAR-{int(temp_k)}K] step={done}/{steps} ({done / steps * 100:.0f}%) "
                f"| T_avg={t_avg:.1f}K | sig={comm_calc.last_sigma_f_li:.1f} | {ms_step:.1f} ms/st | ETA={eta_min:.1f}m",
                flush=True,
            )
    finally:
        traj.close()
        csv_f.close()
        comm_calc._pool.shutdown(wait=False)
    print(f"[PAR-{int(temp_k)}K] DONE in {(time.perf_counter() - t_start) / 60.0:.1f} min -> {traj_path}", flush=True)


def run_finalize(nve_ps: float) -> None:
    enable_torch_fast_flags()
    s305 = _load_mod("s305_mod", cfg.S3_SCRIPTS_DIR / "s3_05_run_md_antishake.py")
    stack_data = json.loads((cfg.S3_RUNS_DIR / "stacking" / "s3_stacking_summary.json").read_text(encoding="utf-8"))
    train_data = json.loads((cfg.S3_MODELS_DIR / "train_summary.json").read_text(encoding="utf-8"))

    def resolve_ckpt(tag: str) -> str:
        if tag.endswith("_zs"):
            return ""
        base = tag[:-3] if tag.endswith("_ft") else tag
        return str(train_data.get(base, {}).get("checkpoint", ""))

    init_atoms = read(str(cfg.MD_LGPS_100))
    best_single_tag = stack_data["best_single_online"]["tag"]
    comm_info = stack_data["selected_md_committee"]
    comm_tags: list[str] = comm_info["models"]
    comm_weights: list[float] = [float(comm_info["weights"][t]) for t in comm_tags]

    single_raw = s305.load_stage3_ase_calculator(best_single_tag, resolve_ckpt(best_single_tag), "cuda")
    single_calc = ParallelCommitteeCalculator([single_raw], [1.0], max_workers=1)
    comm_calcs = [s305.load_stage3_ase_calculator(t, resolve_ckpt(t), "cuda") for t in comm_tags]
    comm_calc = ParallelCommitteeCalculator(comm_calcs, comm_weights, max_workers=len(comm_calcs))

    nve_single_2 = s305.run_nve_conservation_bench(init_atoms, single_calc, dt_fs=2.0, nve_ps=nve_ps)
    nve_comm_2 = s305.run_nve_conservation_bench(init_atoms, comm_calc, dt_fs=2.0, nve_ps=nve_ps)

    anti_single = s305.compute_structure_and_macro_antishake(cfg.S3_RUNS_DIR / "md" / "s3_ft_single")
    anti_comm = s305.compute_structure_and_macro_antishake(cfg.S3_RUNS_DIR / "md" / "s3_ft_committee")

    out_payload = {
        "nve_1300k": {
            "single_2fs": nve_single_2,
            "committee_2fs": nve_comm_2,
        },
        "antishake": {
            "s3_ft_single": anti_single,
            "s3_ft_committee": anti_comm,
        },
    }
    out_json = cfg.S3_RUNS_DIR / "antishake" / "antishake_summary.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"[S3-FINAL] Single Ea={anti_single['arrhenius']['Ea_eV']:.4f}eV CV_D={anti_single['mean_cv_d_900_1300k_pct']}% | "
        f"Comm Ea={anti_comm['arrhenius']['Ea_eV']:.4f}eV CV_D={anti_comm['mean_cv_d_900_1300k_pct']}% | "
        f"r_min={anti_comm['r_min_1300k_lower_bound_a']}A",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel 4-T + ThreadPool(3) Stage 3 committee MD.")
    parser.add_argument("--worker-temp", type=float, default=0.0)
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--duration-ps", type=float, default=100.0)
    parser.add_argument("--dt-fs", type=float, default=2.0)
    parser.add_argument("--interval", type=int, default=25)
    parser.add_argument("--nve-ps", type=float, default=10.0)
    parser.add_argument("--temps", default="700,900,1100,1300")
    args = parser.parse_args()

    cfg.ensure_s3_dirs()
    out_dir = cfg.S3_RUNS_DIR / "md" / "s3_ft_committee"

    if args.worker_temp > 0:
        run_temp_worker(args.worker_temp, args.duration_ps, args.dt_fs, args.interval, out_dir)
        return
    if args.finalize_only:
        run_finalize(args.nve_ps)
        return

    temps = [float(x) for x in args.temps.split(",") if x.strip()]
    env = cfg.build_env_vars("mlip_ts")
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    t0 = time.perf_counter()
    print(f"[PAR-LAUNCH] Launching {len(temps)} parallel committee workers: {temps} | {args.duration_ps} ps", flush=True)
    procs = []
    for tk in temps:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-temp", str(tk),
            "--duration-ps", str(args.duration_ps),
            "--dt-fs", str(args.dt_fs),
            "--interval", str(args.interval),
        ]
        procs.append((tk, subprocess.Popen(cmd, env=env)))

    failed = []
    for tk, p in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((tk, rc))
    if failed:
        raise RuntimeError(f"Parallel workers failed: {failed}")
    print(f"[PAR-ALL-DONE] {len(temps)} temps x {args.duration_ps} ps in {(time.perf_counter() - t0) / 60.0:.1f} min", flush=True)

    run_finalize(args.nve_ps)


if __name__ == "__main__":
    main()
