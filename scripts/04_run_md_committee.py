#!/usr/bin/env python3
"""Run conservative MLIP committee benchmark or multi-temperature NVT MD."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.io import Trajectory, read
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary


torch.set_default_dtype(torch.float32)

DEFAULT_STRUCTURE = Path("~/mlip_project/data/processed/lgps_md_100.cif")
DEFAULT_SUMMARY = Path("~/mlip_project/runs/offline_eval/ensemble_summary.json")
DEFAULT_MD_DIR = Path("~/mlip_project/runs/md")
L20_USABLE_VRAM_MIB = 6800.0
MIN_VRAM_MARGIN_MIB = 1024.0


def _import_load_calculator():
    """Load load_calculator from sibling 02_eval_offline.py without duplication."""
    mod_path = Path(__file__).resolve().parent / "02_eval_offline.py"
    spec = importlib.util.spec_from_file_location("eval_offline_mod", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_calculator


class ConservativeCommitteeCalculator(Calculator):
    """Fixed-weight energy/force ensemble preserving F_ens = -grad(E_ens)."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, calculators: list[Calculator], weights: list[float]) -> None:
        super().__init__()
        if len(calculators) == 0 or len(calculators) != len(weights):
            raise ValueError("calculators and weights must be non-empty and same length.")
        w = np.asarray(weights, dtype=np.float64)
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative with positive sum.")
        w = w / w.sum()
        w.setflags(write=False)

        self.calculators = list(calculators)
        self.weights = w
        self.last_sigma_f_li = 0.0

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | tuple[str, ...] = ("energy", "forces"),
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, list(properties), system_changes)
        assert self.atoms is not None

        energies: list[float] = []
        forces_list: list[np.ndarray] = []
        for calc in self.calculators:
            f_i = np.asarray(calc.get_forces(self.atoms), dtype=np.float64)
            e_i = float(calc.get_potential_energy(self.atoms))
            energies.append(e_i)
            forces_list.append(f_i)

        f_stack = np.stack(forces_list, axis=0)  # (M, N, 3)
        e_ens = float(np.dot(self.weights, np.asarray(energies, dtype=np.float64)))
        f_ens = np.tensordot(self.weights, f_stack, axes=(0, 0))

        li_mask = self.atoms.get_atomic_numbers() == 3
        if len(self.calculators) > 1 and np.any(li_mask):
            f_li = f_stack[:, li_mask, :] * 1000.0  # meV/A
            std_comp = np.std(f_li, axis=0, ddof=0)
            self.last_sigma_f_li = float(np.sqrt(np.mean(std_comp ** 2)))
        else:
            self.last_sigma_f_li = 0.0

        self.results["energy"] = e_ens
        self.results["forces"] = f_ens


def resolve_models_and_weights(args: argparse.Namespace) -> tuple[list[str], list[float]]:
    """Resolve model list and constant weights from CLI args or ensemble_summary.json."""
    if args.from_summary:
        summary_path = args.summary.expanduser().resolve()
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        ensembles: dict[str, Any] = data["ensembles"]
        if args.from_summary not in ensembles:
            raise KeyError(
                f"Strategy '{args.from_summary}' not found. Available: {list(ensembles.keys())}"
            )
        w_dict: dict[str, float] = ensembles[args.from_summary]["weights"]
        return list(w_dict.keys()), [float(v) for v in w_dict.values()]

    if not args.models:
        raise ValueError("Provide either --from-summary or --models.")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.weights:
        weights = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
    else:
        weights = [1.0 / len(models)] * len(models)
    return models, weights


def min_interatomic_distance(atoms: Atoms) -> float:
    """Return minimum pairwise PBC distance (Angstrom)."""
    dists = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dists, np.inf)
    return float(np.min(dists))


def run_single_temperature(
    init_atoms: Atoms,
    calc: ConservativeCommitteeCalculator,
    temp_k: float,
    dt_fs: float,
    steps: int,
    interval: int,
    out_dir: Path,
    bench_mode: bool,
    seed: int,
) -> dict[str, Any]:
    """Run Langevin NVT MD at one temperature and return diagnostic verdict."""
    atoms = init_atoms.copy()
    rng = np.random.default_rng(seed + int(temp_k))
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp_k, rng=rng)
    Stationary(atoms)
    atoms.calc = calc

    dyn = Langevin(
        atoms,
        timestep=dt_fs * units.fs,
        temperature_K=temp_k,
        friction=0.01 / units.fs,
    )

    traj_path = out_dir / f"md_{int(temp_k)}K.traj"
    csv_path = out_dir / f"diag_{int(temp_k)}K.csv"
    traj = None if bench_mode else Trajectory(str(traj_path), "w", atoms)
    csv_file = None if bench_mode else csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file) if csv_file is not None else None
    if csv_writer is not None:
        csv_writer.writerow(
            ["step", "time_ps", "temp_K", "epot_eV", "ekin_eV", "etot_eV", "sigma_f_li_mev_a"]
        )

    temps_log: list[float] = []
    sigmas_log: list[float] = []
    fail_reason = ""
    warmup_steps = min(10, max(1, steps // 10)) if bench_mode else 0
    t_timed_start = time.perf_counter()

    def record_step(step_idx: int) -> None:
        nonlocal fail_reason, t_timed_start
        if bench_mode and step_idx == warmup_steps:
            t_timed_start = time.perf_counter()

        if step_idx % interval != 0 and step_idx != steps:
            return

        epot = float(atoms.get_potential_energy())
        ekin = float(atoms.get_kinetic_energy())
        forces = atoms.get_forces()
        temp_inst = float(atoms.get_temperature())
        sigma_li = float(calc.last_sigma_f_li)
        d_min = min_interatomic_distance(atoms)

        if not (np.isfinite(epot) and np.isfinite(ekin) and np.isfinite(forces).all()):
            fail_reason = f"nan_inf_at_step_{step_idx}"
            raise RuntimeError(fail_reason)
        if d_min < 1.0:
            fail_reason = f"atom_collapse_dmin={d_min:.2f}A_step_{step_idx}"
            raise RuntimeError(fail_reason)

        temps_log.append(temp_inst)
        sigmas_log.append(sigma_li)

        if traj is not None:
            traj.write(atoms)
        if csv_writer is not None:
            time_ps = step_idx * dt_fs / 1000.0
            csv_writer.writerow(
                [step_idx, f"{time_ps:.4f}", f"{temp_inst:.2f}", f"{epot:.5f}", f"{ekin:.5f}", f"{epot + ekin:.5f}", f"{sigma_li:.3f}"]
            )

    t0 = time.perf_counter()
    try:
        record_step(0)
        for s in range(1, steps + 1):
            dyn.run(1)
            record_step(s)
    except RuntimeError:
        pass
    finally:
        if traj is not None:
            traj.close()
        if csv_file is not None:
            csv_file.close()

    total_elapsed = time.perf_counter() - t0
    timed_elapsed = time.perf_counter() - t_timed_start
    timed_steps = max(1, steps - warmup_steps) if bench_mode else max(1, steps)
    ms_per_step = (timed_elapsed / timed_steps) * 1000.0

    return {
        "temp_k": int(temp_k),
        "status": "FAIL" if fail_reason else "PASS",
        "fail_reason": fail_reason,
        "steps_done": steps if not fail_reason else len(temps_log) * interval,
        "temp_mean": float(np.mean(temps_log)) if temps_log else 0.0,
        "temp_std": float(np.std(temps_log)) if temps_log else 0.0,
        "sigma_li_mean": float(np.mean(sigmas_log)) if sigmas_log else 0.0,
        "ms_per_step": ms_per_step,
        "elapsed_sec": total_elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Conservative MLIP committee MD runner.")
    parser.add_argument("--mode", choices=("bench", "md"), required=True)
    parser.add_argument("--tag", default="committee")
    parser.add_argument("--models", default="", help="Comma-separated model names.")
    parser.add_argument("--weights", default="", help="Comma-separated constant weights.")
    parser.add_argument("--from-summary", default="", help="Strategy name in ensemble_summary.json.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--structure", type=Path, default=DEFAULT_STRUCTURE)
    parser.add_argument("--md-dir", type=Path, default=DEFAULT_MD_DIR)
    parser.add_argument("--temps", type=float, nargs="+", default=[700.0, 900.0, 1100.0, 1300.0])
    parser.add_argument("--dt", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=0, help="0 -> 1000 for bench, 25000 for md.")
    parser.add_argument("--interval", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    models, weights = resolve_models_and_weights(args)
    if "mattersim_1m" in models:
        print(
            "[ERROR] mattersim_1m belongs to 'mattersim2' env and cannot run inside 'mlip_ens' committee.",
            file=sys.stderr,
        )
        sys.exit(2)

    steps = args.steps if args.steps > 0 else (1000 if args.mode == "bench" else 25000)
    struct_path = args.structure.expanduser().resolve()
    init_atoms = read(struct_path)

    out_dir = (args.md_dir.expanduser().resolve() / args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    load_calculator = _import_load_calculator()
    calcs = [load_calculator(m, device) for m in models]
    committee = ConservativeCommitteeCalculator(calcs, weights)

    w_str = ", ".join(f"{m}:{w:.3f}" for m, w in zip(models, committee.weights))
    print(f"[INIT ] tag={args.tag} mode={args.mode} natoms={len(init_atoms)} dt={args.dt}fs steps={steps}")
    print(f"[INIT ] weights=({w_str})")

    if args.mode == "bench":
        res = run_single_temperature(
            init_atoms=init_atoms,
            calc=committee,
            temp_k=args.temps[0],
            dt_fs=args.dt,
            steps=steps,
            interval=max(1, min(args.interval, 50)),
            out_dir=out_dir,
            bench_mode=True,
            seed=args.seed,
        )
        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            if device.startswith("cuda")
            else 0.0
        )
        margin_mib = L20_USABLE_VRAM_MIB - peak_vram
        vram_ok = (margin_mib >= MIN_VRAM_MARGIN_MIB) or (device == "cpu")
        verdict = "PASS" if (res["status"] == "PASS" and vram_ok) else "FAIL"
        est_50ps_min = (res["ms_per_step"] * 25000.0) / 60000.0
        est_4t_hr = (est_50ps_min * 4.0) / 60.0

        print(
            f"[BENCH-VERDICT] status={verdict} | {res['ms_per_step']:.2f} ms/step | "
            f"T={res['temp_mean']:.1f}+/-{res['temp_std']:.1f}K | sigma_Li={res['sigma_li_mean']:.1f} meV/A"
        )
        print(
            f"[BENCH-VRAM   ] peak={peak_vram:.1f} MiB | usable_margin={margin_mib:.1f} MiB "
            f"(req>={MIN_VRAM_MARGIN_MIB:.0f}) | est_50ps={est_50ps_min:.1f} min/T (~{est_4t_hr:.2f} h for 4T)"
        )
        if verdict != "PASS":
            print(f"[BENCH-REASON ] fail_reason={res['fail_reason'] or 'vram_margin_low'}")
            sys.exit(1)
        return

    # Multi-temperature MD mode
    results: list[dict[str, Any]] = []
    all_pass = True
    for temp_k in args.temps:
        traj_path = out_dir / f"md_{int(temp_k)}K.traj"
        csv_path = out_dir / f"diag_{int(temp_k)}K.csv"
        if args.skip_existing and traj_path.exists() and csv_path.exists():
            print(f"[MD-SKIP] T={int(temp_k)}K already exists, skipping.")
            continue

        res = run_single_temperature(
            init_atoms=init_atoms,
            calc=committee,
            temp_k=temp_k,
            dt_fs=args.dt,
            steps=steps,
            interval=args.interval,
            out_dir=out_dir,
            bench_mode=False,
            seed=args.seed,
        )
        results.append(res)
        if res["status"] != "PASS":
            all_pass = False
        print(
            f"[MD-VERDICT] T={res['temp_k']:4d}K | status={res['status']} | "
            f"T_avg={res['temp_mean']:6.1f}+/-{res['temp_std']:4.1f}K | "
            f"sigma_Li={res['sigma_li_mean']:5.1f} meV/A | {res['ms_per_step']:.1f} ms/step | "
            f"{res['elapsed_sec']/60.0:.1f} min"
            + (f" ({res['fail_reason']})" if res["fail_reason"] else "")
        )

    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        if device.startswith("cuda")
        else 0.0
    )
    meta = {
        "tag": args.tag,
        "models": models,
        "weights": committee.weights.tolist(),
        "dt_fs": args.dt,
        "steps": steps,
        "interval": args.interval,
        "peak_vram_mib": peak_vram,
        "runs": results,
    }
    (out_dir / "md_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[RUN-VERDICT] tag={args.tag} overall={'PASS' if all_pass else 'FAIL'} | peak_VRAM={peak_vram:.1f} MiB | out={out_dir}")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
