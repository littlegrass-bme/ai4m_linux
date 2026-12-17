#!/usr/bin/env python3
"""High-throughput 4-temperature Batch Committee MD with TorchSim (+ 1300K NVE dt gate & ASE fallback)."""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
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
from ase.md.verlet import VelocityVerlet


torch.set_default_dtype(torch.float32)

DEFAULT_STACKING_JSON = Path("~/mlip_project/runs/v2_eval/v2_stacking_summary.json")
DEFAULT_MD_DIR = Path("~/mlip_project/runs/md")


def _load_mod(alias: str, filename: str):
    mod_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(alias, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class V2ASECommitteeCalculator(Calculator):
    """Accelerated ASE fallback committee calculator with constant weights & compute_stress=False."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, calculators: list[Calculator], weights: list[float]) -> None:
        super().__init__()
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)
        w.setflags(write=False)
        self.calculators = calculators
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

        e_list: list[float] = []
        f_list: list[np.ndarray] = []
        for calc in self.calculators:
            f_i = np.asarray(calc.get_forces(self.atoms), dtype=np.float64)
            e_i = float(calc.get_potential_energy(self.atoms))
            e_list.append(e_i)
            f_list.append(f_i)

        f_stack = np.stack(f_list, axis=0)
        self.results["energy"] = float(np.dot(self.weights, np.asarray(e_list)))
        self.results["forces"] = np.tensordot(self.weights, f_stack, axes=(0, 0))

        li_mask = self.atoms.get_atomic_numbers() == 3
        if len(self.calculators) > 1 and np.any(li_mask):
            std_li = np.std(f_stack[:, li_mask, :] * 1000.0, axis=0, ddof=0)
            self.last_sigma_f_li = float(np.sqrt(np.mean(std_li ** 2)))
        else:
            self.last_sigma_f_li = 0.0


def resolve_v2_committee(args: argparse.Namespace) -> tuple[list[str], list[float]]:
    """Resolve V2 committee models and constant weights from CLI or v2_stacking_summary.json."""
    if args.models:
        ms = [m.strip() for m in args.models.split(",") if m.strip()]
        ws = (
            [float(x.strip()) for x in args.weights.split(",") if x.strip()]
            if args.weights
            else [1.0 / len(ms)] * len(ms)
        )
        return ms, ws

    s_path = args.stacking_json.expanduser().resolve()
    if s_path.exists():
        data = json.loads(s_path.read_text(encoding="utf-8"))
        ens = data.get("lgps_ensembles", {})
        key = "MD-3Paradigm-CS" if "MD-3Paradigm-CS" in ens else "HyMES-Stacking"
        if key in ens:
            w_map = {
                m: float(w)
                for m, w in ens[key]["weights"].items()
                if float(w) >= 0.01 and m in ("orb_v3_omat", "mace_omat0", "sevenn_ompa")
            }
            if w_map:
                return list(w_map.keys()), list(w_map.values())

    return ["orb_v3_omat", "mace_omat0", "sevenn_ompa"], [0.40, 0.35, 0.25]


def build_ase_committee(models: list[str], weights: list[float], device: str) -> V2ASECommitteeCalculator:
    v2_mod = _load_mod("v2_eval_mod", "10_eval_v2_omat.py")
    calcs = [v2_mod.load_v2_calculator(m, device) for m in models]
    return V2ASECommitteeCalculator(calcs, weights)


def run_nve_dt_gate(
    init_atoms: Atoms,
    ase_comm: V2ASECommitteeCalculator,
    candidate_dt_fs: float = 3.0,
) -> float:
    """Run short 1300 K NVT warmup + 3 ps NVE check to validate candidate_dt_fs conservation."""
    atoms = init_atoms.copy()
    rng = np.random.default_rng(123)
    MaxwellBoltzmannDistribution(atoms, temperature_K=1300.0, rng=rng)
    Stationary(atoms)
    atoms.calc = ase_comm

    warm = Langevin(atoms, timestep=2.0 * units.fs, temperature_K=1300.0, friction=0.02 / units.fs)
    warm.run(250)  # 0.5 ps thermalization

    nve_steps = int(round(3000.0 / candidate_dt_fs))  # 3.0 ps NVE check
    nve = VelocityVerlet(atoms, timestep=candidate_dt_fs * units.fs)
    e0 = (float(atoms.get_potential_energy()) + float(atoms.get_kinetic_energy())) / len(atoms)

    li_mask = atoms.get_atomic_numbers() == 3
    host_mask = ~li_mask
    t_diffs: list[float] = []

    try:
        for step in range(1, nve_steps + 1):
            nve.run(1)
            if step % 50 == 0:
                vel = atoms.get_velocities()
                masses = atoms.get_masses()[:, None]
                ke_atom = 0.5 * masses * (vel ** 2)
                t_li = float(np.sum(ke_atom[li_mask]) / (1.5 * units.kB * max(1, int(np.sum(li_mask)))))
                t_host = float(np.sum(ke_atom[host_mask]) / (1.5 * units.kB * max(1, int(np.sum(host_mask)))))
                t_diffs.append(abs(t_li - t_host))
        e1 = (float(atoms.get_potential_energy()) + float(atoms.get_kinetic_energy())) / len(atoms)
        drift_mev_ps = abs(e1 - e0) * 1000.0 / 3.0
        mean_tdiff = float(np.mean(t_diffs)) if t_diffs else 0.0
        passed = np.isfinite(drift_mev_ps) and (drift_mev_ps < 0.25) and (mean_tdiff < 80.0)
        chosen_dt = candidate_dt_fs if passed else 2.0
        print(
            f"[NVE-GATE] test_dt={candidate_dt_fs:.1f}fs | drift={drift_mev_ps:.4f} meV/atom/ps "
            f"| |T_Li-T_host|={mean_tdiff:.1f}K -> selected_dt={chosen_dt:.1f}fs",
            flush=True,
        )
        return chosen_dt
    except Exception as exc:
        print(f"[NVE-GATE] {candidate_dt_fs:.1f}fs unstable ({exc}) -> fallback selected_dt=2.0fs", flush=True)
        return 2.0


def try_run_torchsim_batch(
    init_atoms: Atoms,
    models: list[str],
    weights: list[float],
    temps: list[float],
    dt_fs: float,
    steps: int,
    interval: int,
    out_dir: Path,
    device: str,
) -> dict[str, Any]:
    """Run 4-temperature synchronous GPU Batch MD via TorchSim with serial graph detach."""
    import torch_sim as ts
    from torch_sim.integrators import nvt_langevin_init, nvt_langevin_step
    from torch_sim.models.interface import ModelInterface
    from torch_sim.units import MetalUnits

    ts_models: list[ModelInterface] = []
    for m_name in models:
        if m_name == "orb_v3_omat":
            from orb_models.forcefield import pretrained as orb_pretrained
            from torch_sim.models.orb import OrbModel

            orb_ret = orb_pretrained.orb_v3_conservative_inf_omat(
                device=device, precision="float32-high", compile=False
            )
            orbff = orb_ret[0] if isinstance(orb_ret, tuple) else orb_ret
            ts_models.append(OrbModel(model=orbff, device=device, compute_forces=True, compute_stress=False))
        elif m_name == "mace_omat0":
            from mace.calculators import mace_mp
            from torch_sim.models.mace import MaceModel

            raw_mace = mace_mp(
                model="medium-omat-0",
                device=device,
                default_dtype="float32",
                enable_cueq=True,
                return_raw_model=True,
            )
            ts_models.append(
                MaceModel(
                    model=raw_mace,
                    device=device,
                    dtype=torch.float32,
                    compute_forces=True,
                    compute_stress=False,
                )
            )
        elif m_name == "sevenn_ompa":
            try:
                from torch_sim.models.sevennet import SevenNetModel
            except ImportError:
                from sevenn.torchsim import SevenNetModel

            ts_models.append(
                SevenNetModel(
                    model="7net-mf-ompa",
                    modal="omat24",
                    device=device,
                    compute_forces=True,
                    compute_stress=False,
                )
            )
        else:
            raise ValueError(f"Model {m_name} has no native TorchSim wrapper.")

    class SerialDetachCommittee(ModelInterface):
        def __init__(self, sub_models: list[ModelInterface], sub_weights: list[float]) -> None:
            super().__init__()
            w_sum = sum(sub_weights)
            self.sub_models = sub_models
            self.sub_weights = [w / w_sum for w in sub_weights]
            self._device = torch.device(device)
            self._dtype = torch.float32
            self._compute_forces = True
            self._compute_stress = False
            self.last_member_forces: torch.Tensor | None = None

        def forward(self, state: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            e_ens = None
            f_ens = None
            f_members = []
            for mod, w in zip(self.sub_models, self.sub_weights):
                out = mod(state)
                e_k = out["energy"].detach()
                f_k = out["forces"].detach()
                e_ens = w * e_k if e_ens is None else e_ens + w * e_k
                f_ens = w * f_k if f_ens is None else f_ens + w * f_k
                f_members.append(f_k)
                del out
            self.last_member_forces = torch.stack(f_members, dim=0)
            assert e_ens is not None and f_ens is not None
            return {"energy": e_ens, "forces": f_ens}

    committee = SerialDetachCommittee(ts_models, weights)
    n_sys = len(temps)
    n_atoms = len(init_atoms)
    atoms_batch = [copy.deepcopy(init_atoms) for _ in temps]
    state = ts.initialize_state(atoms_batch, device=torch.device(device), dtype=torch.float32)

    kT = torch.tensor(temps, device=device, dtype=torch.float32) * MetalUnits.temperature
    dt_ps = torch.tensor(dt_fs / 1000.0, device=device, dtype=torch.float32)
    gamma = torch.tensor(10.0, device=device, dtype=torch.float32)  # 0.01 fs^-1 = 10 ps^-1

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    state = nvt_langevin_init(state=state, model=committee, kT=kT)

    trajs = [Trajectory(str(out_dir / f"md_{int(t)}K.traj"), "w") for t in temps]
    csv_files = [(out_dir / f"diag_{int(t)}K.csv").open("w", newline="", encoding="utf-8") for t in temps]
    writers = [csv.writer(f) for f in csv_files]
    for w in writers:
        w.writerow(["step", "time_ps", "temp_K", "epot_eV", "ekin_eV", "etot_eV", "sigma_f_li_mev_a"])

    li_mask_single = init_atoms.get_atomic_numbers() == 3
    t0 = time.perf_counter()

    try:
        for step in range(steps + 1):
            if step > 0:
                state = nvt_langevin_step(state=state, model=committee, dt=dt_ps, kT=kT, gamma=gamma)

            if step % interval == 0 or step == steps:
                atoms_list = state.to_atoms() if hasattr(state, "to_atoms") else ts.io.state_to_atoms(state)
                f_mem = committee.last_member_forces  # (K, n_sys * n_atoms, 3)
                e_vec = state.energy.detach().cpu().numpy() if hasattr(state, "energy") else np.zeros(n_sys)
                time_ps = step * dt_fs / 1000.0

                for sys_i, a_i in enumerate(atoms_list):
                    trajs[sys_i].write(a_i)
                    ekin_i = float(a_i.get_kinetic_energy())
                    temp_i = float(a_i.get_temperature())
                    epot_i = float(e_vec[sys_i]) if len(e_vec) > sys_i else 0.0
                    sig_i = 0.0
                    if f_mem is not None and len(models) > 1:
                        sl = slice(sys_i * n_atoms, (sys_i + 1) * n_atoms)
                        f_sub = f_mem[:, sl, :][:, li_mask_single, :].cpu().numpy() * 1000.0
                        sig_i = float(np.sqrt(np.mean(np.std(f_sub, axis=0, ddof=0) ** 2)))
                    writers[sys_i].writerow(
                        [step, f"{time_ps:.4f}", f"{temp_i:.2f}", f"{epot_i:.5f}", f"{ekin_i:.5f}", f"{epot_i + ekin_i:.5f}", f"{sig_i:.3f}"]
                    )

                if step > 0 and (step % 2500 == 0 or step == steps):
                    el = time.perf_counter() - t0
                    eta_m = ((steps - step) / (step / max(el, 1e-6))) / 60.0
                    print(
                        f"[TS-PROG ] step={step}/{steps} ({100.0*step/steps:.0f}%) | "
                        f"t={time_ps:.1f}ps x {n_sys}T | elapsed={el/60.0:.1f}m | ETA={eta_m:.1f}m",
                        flush=True,
                    )
    finally:
        for tr in trajs:
            tr.close()
        for cf in csv_files:
            cf.close()

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.startswith("cuda") else 0.0
    eff_ms_per_temp_step = (elapsed / max(1, steps * n_sys)) * 1000.0
    print(
        f"[TS-VERDICT] engine=TorchSim-Batch | status=PASS | eff={eff_ms_per_temp_step:.2f} ms/(step*T) "
        f"| total={elapsed/60.0:.1f} min | peak_VRAM={peak_vram:.1f} MiB",
        flush=True,
    )
    return {
        "engine": "TorchSim-Batch",
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak_vram,
        "eff_ms_per_temp_step": eff_ms_per_temp_step,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V2 TorchSim 4-temp batch committee MD.")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--models", default="")
    parser.add_argument("--weights", default="")
    parser.add_argument("--stacking-json", type=Path, default=DEFAULT_STACKING_JSON)
    parser.add_argument("--md-dir", type=Path, default=DEFAULT_MD_DIR)
    parser.add_argument("--temps", type=float, nargs="+", default=[700.0, 900.0, 1100.0, 1300.0])
    parser.add_argument("--duration-ps", type=float, default=100.0)
    parser.add_argument("--dt", type=float, default=3.0, help="Candidate dt (fs), verified by 1300K NVE gate.")
    parser.add_argument("--skip-nve-gate", action="store_true")
    parser.add_argument("--interval", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    init_atoms = read(args.structure.expanduser().resolve())
    models, weights = resolve_v2_committee(args)
    out_dir = args.md_dir.expanduser().resolve() / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[V2-MD-INIT] tag={args.tag} natoms={len(init_atoms)} models={models} weights={[round(w,3) for w in weights]}", flush=True)

    if args.skip_nve_gate:
        chosen_dt = args.dt
    else:
        ase_comm = build_ase_committee(models, weights, device)
        chosen_dt = run_nve_dt_gate(init_atoms, ase_comm, candidate_dt_fs=args.dt)
        del ase_comm
        torch.cuda.empty_cache()

    steps = int(round((args.duration_ps * 1000.0) / chosen_dt))

    try:
        meta_perf = try_run_torchsim_batch(
            init_atoms=init_atoms,
            models=models,
            weights=weights,
            temps=args.temps,
            dt_fs=chosen_dt,
            steps=steps,
            interval=args.interval,
            out_dir=out_dir,
            device=device,
        )
    except Exception as exc:
        print(f"[WARN] TorchSim batch unavailable ({type(exc).__name__}: {exc}), falling back to accelerated ASE.", flush=True)
        md_v1 = _load_mod("md_v1_mod", "04_run_md_committee.py")
        ase_comm = build_ase_committee(models, weights, device)
        runs = []
        t0 = time.perf_counter()
        for temp_k in args.temps:
            r = md_v1.run_single_temperature(
                init_atoms=init_atoms,
                calc=ase_comm,
                temp_k=temp_k,
                dt_fs=chosen_dt,
                steps=steps,
                interval=args.interval,
                out_dir=out_dir,
                bench_mode=False,
                seed=42,
            )
            runs.append(r)
            print(f"[ASE-FALLBACK] T={int(temp_k)}K status={r['status']} {r['ms_per_step']:.1f} ms/step", flush=True)
        meta_perf = {
            "engine": "ASE-Accelerated-Fallback",
            "elapsed_sec": time.perf_counter() - t0,
            "runs": runs,
        }

    meta = {
        "tag": args.tag,
        "models": models,
        "weights": weights,
        "dt_fs": chosen_dt,
        "duration_ps": args.duration_ps,
        "steps": steps,
        "interval": args.interval,
        **meta_perf,
    }
    (out_dir / "md_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[V2-MD-DONE] tag={args.tag} dt={chosen_dt}fs steps={steps} out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
