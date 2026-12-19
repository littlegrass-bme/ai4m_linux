#!/usr/bin/env python3
"""Stage 3 NVE conservation test, 100 ps TorchSim MD, and 4-metric anti-shake quantification."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.io import Trajectory, read
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_config as cfg


def _load_mod(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_stage3_ase_calculator(tag: str, ckpt_path: str, device: str):
    """Load an ASE calculator for either a zero-shot anchor or fine-tuned Stage 3 model."""
    if not ckpt_path:
        v2_mod = _load_mod("v2_mod", cfg.SCRIPTS_ROOT / "10_eval_v2_omat.py")
        base = tag.replace("_zs", "")
        return v2_mod.load_v2_calculator(base, device)

    if "mace" in tag:
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=ckpt_path, default_dtype="float32", device=device)

    if "sevenn" in tag:
        import torch
        from sevenn.calculator import SevenNetCalculator
        calc = SevenNetCalculator(model="7net-l3i5", device=device)
        calc.model.load_state_dict(torch.load(ckpt_path, map_location=device))
        calc.model.eval()
        return calc

    raise ValueError(f"Unsupported Stage 3 MD member: {tag}")


def run_nve_conservation_bench(
    init_atoms: Atoms,
    ase_calc: object,
    dt_fs: float,
    nve_ps: float = 10.0,
) -> dict[str, float]:
    """Run 1 ps 1300K NVT warmup + 10 ps NVE conservation & equipartition check."""
    atoms = init_atoms.copy()
    rng = np.random.default_rng(77)
    MaxwellBoltzmannDistribution(atoms, temperature_K=1300.0, rng=rng)
    Stationary(atoms)
    atoms.calc = ase_calc

    warm = Langevin(atoms, timestep=2.0 * units.fs, temperature_K=1300.0, friction=0.02 / units.fs)
    warm.run(500)

    nve_steps = int(round((nve_ps * 1000.0) / dt_fs))
    nve = VelocityVerlet(atoms, timestep=dt_fs * units.fs)
    li_mask = atoms.get_atomic_numbers() == 3
    host_mask = ~li_mask

    times_ps, etot_atom, t_diff_list = [], [], []
    e0 = (float(atoms.get_potential_energy()) + float(atoms.get_kinetic_energy())) / len(atoms)
    times_ps.append(0.0)
    etot_atom.append(0.0)

    for s in range(1, nve_steps + 1):
        nve.run(1)
        if s % 25 == 0:
            et = (float(atoms.get_potential_energy()) + float(atoms.get_kinetic_energy())) / len(atoms)
            vel = atoms.get_velocities()
            masses = atoms.get_masses()[:, None]
            ke = 0.5 * masses * (vel ** 2)
            t_li = float(np.sum(ke[li_mask]) / (1.5 * units.kB * max(1, int(np.sum(li_mask)))))
            t_host = float(np.sum(ke[host_mask]) / (1.5 * units.kB * max(1, int(np.sum(host_mask)))))
            times_ps.append(s * dt_fs / 1000.0)
            etot_atom.append((et - e0) * 1000.0)  # meV/atom
            t_diff_list.append(abs(t_li - t_host))

    slope, _ = np.polyfit(np.asarray(times_ps), np.asarray(etot_atom), 1)
    return {
        "dt_fs": dt_fs,
        "drift_mev_atom_ps": float(abs(slope)),
        "etot_std_mev_atom": float(np.std(etot_atom)),
        "mean_abs_t_li_host_k": float(np.mean(t_diff_list)) if t_diff_list else 0.0,
        "times_ps": times_ps,
        "etot_rel_mev_atom": etot_atom,
        "abs_t_diff_series": t_diff_list,
    }


def compute_structure_and_macro_antishake(tag_dir: Path) -> dict[str, Any]:
    """Compute r_min(t), skeleton RDF fidelity, and 900-1300K sub-window CV_D (700K flagged)."""
    diff_mod = _load_mod("diff_mod", cfg.SCRIPTS_ROOT / "05_analyze_diffusion.py")
    summary = diff_mod.analyze_tag(tag_dir, equil_frac=0.2)

    # 1) Sub-window CV_D across 3 production chunks (~26.7 ps each for 100 ps)
    subwindow_cv: dict[int, dict[str, Any]] = {}
    for entry in summary["temperatures"]:
        tk = int(entry["temp_k"])
        frames = read(str(tag_dir / f"md_{tk}K.traj"), index=":")
        times_ps, _, _ = diff_mod.load_diag_csv(tag_dir / f"diag_{tk}K.csv")
        n_min = min(len(frames), len(times_ps))
        li_pos = diff_mod.unwrap_li_positions(frames[:n_min])
        eq_i = int(n_min * 0.2)
        prod_pos = li_pos[eq_i:]
        prod_t = times_ps[eq_i:]
        chunks = np.array_split(np.arange(len(prod_pos)), 3)
        d_sub = []
        for idx_arr in chunks:
            if len(idx_arr) < 20:
                continue
            d_val, _, _ = diff_mod.compute_msd_and_d(prod_pos[idx_arr], prod_t[idx_arr], equil_frac=0.0)
            d_sub.append(d_val)
        cv_pct = float(np.std(d_sub) / max(np.mean(d_sub), 1e-12) * 100.0) if len(d_sub) >= 2 else 0.0
        subwindow_cv[tk] = {
            "cv_d_pct": round(cv_pct, 2),
            "is_primary_evidence": tk >= 900,
            "note": "primary_900_1300K" if tk >= 900 else "finite_sampling_reference_700K",
        }

    # 2) Structural anti-shake at 1300K & 700K baseline RDF
    def radial_hist(frames_list, pair_a: int, pair_b: int) -> np.ndarray:
        bins = np.linspace(1.2, 5.0, 77)
        hist = np.zeros(len(bins) - 1, dtype=np.float64)
        sample_f = frames_list[::max(1, len(frames_list) // 40)]
        for at in sample_f:
            z = at.get_atomic_numbers()
            ia = np.where(z == pair_a)[0]
            ib = np.where(z == pair_b)[0]
            dists = at.get_distances(ia[:, None], ib[None, :], mic=True).ravel()
            h, _ = np.histogram(dists, bins=bins)
            hist += h
        return hist / max(np.sum(hist), 1.0)

    r_min_1300 = []
    f_1300 = read(str(tag_dir / "md_1300K.traj"), index=":")
    for at in f_1300[::max(1, len(f_1300) // 100)]:
        dmat = at.get_all_distances(mic=True)
        np.fill_diagonal(dmat, np.inf)
        r_min_1300.append(float(np.min(dmat)))

    f_700 = read(str(tag_dir / "md_700K.traj"), index=":")
    rdf_ps_700 = radial_hist(f_700, 15, 16)
    rdf_ps_1300 = radial_hist(f_1300, 15, 16)
    rdf_l1_ps = float(np.sum(np.abs(rdf_ps_1300 - rdf_ps_700)))

    primary_cvs = [v["cv_d_pct"] for k, v in subwindow_cv.items() if k >= 900]
    return {
        "arrhenius": summary,
        "subwindow_cv_d": subwindow_cv,
        "mean_cv_d_900_1300k_pct": round(float(np.mean(primary_cvs)), 2) if primary_cvs else 0.0,
        "r_min_1300k_lower_bound_a": round(float(np.min(r_min_1300)), 3),
        "r_min_1300k_series": r_min_1300,
        "ps4_rdf_l1_drift_1300_vs_700": round(rdf_l1_ps, 4),
    }


def run_worker_md(args: argparse.Namespace) -> None:
    """Execute Stage 3 MD + NVE bench inside mlip_ts."""
    md12 = _load_mod("md12_mod", cfg.SCRIPTS_ROOT / "12_run_md_torchsim.py")
    md04 = _load_mod("md04_mod", cfg.SCRIPTS_ROOT / "04_run_md_committee.py")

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

    # Run NVE conservation test on both single & committee at 2.0 fs (and 3.0 fs)
    single_raw = load_stage3_ase_calculator(best_single_tag, resolve_ckpt(best_single_tag), "cuda")
    single_calc = md12.V2ASECommitteeCalculator([single_raw], [1.0])
    comm_calcs = [load_stage3_ase_calculator(t, resolve_ckpt(t), "cuda") for t in comm_tags]
    comm_ase = md12.V2ASECommitteeCalculator(comm_calcs, comm_weights)

    nve_single_2 = run_nve_conservation_bench(init_atoms, single_calc, dt_fs=2.0, nve_ps=args.nve_ps)
    nve_comm_2 = run_nve_conservation_bench(init_atoms, comm_ase, dt_fs=2.0, nve_ps=args.nve_ps)

    # 100 ps 4-temperature MD: prefer TorchSim batch if supported, else accelerated ASE fallback
    steps = int(round((args.duration_ps * 1000.0) / 2.0))
    temps = [700.0, 900.0, 1100.0, 1300.0]

    def run_md_group(run_tag: str, tags: list[str], weights: list[float], ase_obj: object) -> None:
        tag_dir = cfg.S3_RUNS_DIR / "md" / run_tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        if args.skip_existing and all((tag_dir / f"md_{int(tk)}K.traj").exists() for tk in temps):
            return
        # Try TorchSim batch when all members are ORB zero-shot or MACE .model checkpoints
        try:
            import copy
            import torch
            import torch_sim as ts
            from torch_sim.integrators import nvt_langevin_init, nvt_langevin_step
            from torch_sim.models.interface import ModelInterface
            from torch_sim.units import MetalUnits

            ts_mods: list[ModelInterface] = []
            for t in tags:
                ck = resolve_ckpt(t)
                if t.startswith("orb_v3"):
                    from orb_models.forcefield import pretrained as orb_pre
                    from torch_sim.models.orb import OrbModel
                    orb_ret = orb_pre.orb_v3_conservative_inf_omat(device="cuda", precision="float32-high", compile=False)
                    orbff = orb_ret[0] if isinstance(orb_ret, tuple) else orb_ret
                    ts_mods.append(OrbModel(model=orbff, device="cuda", compute_forces=True, compute_stress=False))
                elif "mace" in t and ck:
                    from mace.calculators import MACECalculator
                    from torch_sim.models.mace import MaceModel
                    mc = MACECalculator(model_paths=ck, default_dtype="float32", device="cuda")
                    ts_mods.append(MaceModel(model=mc.models[0], device="cuda", dtype=torch.float32, compute_forces=True, compute_stress=False))
                else:
                    raise RuntimeError(f"No TorchSim FT wrapper for {t}")

            class _DetachComm(ModelInterface):
                def __init__(self, ms, ws):
                    super().__init__()
                    s = sum(ws)
                    self.ms, self.ws = ms, [w / s for w in ws]
                    self._device, self._dtype = torch.device("cuda"), torch.float32
                    self._compute_forces, self._compute_stress = True, False
                    self.last_f = None

                def forward(self, st, **kw):
                    ee = fe = None
                    fl = []
                    for m, w in zip(self.ms, self.ws):
                        out = m(st)
                        ek, fk = out["energy"].detach(), out["forces"].detach()
                        ee = w * ek if ee is None else ee + w * ek
                        fe = w * fk if fe is None else fe + w * fk
                        fl.append(fk)
                        del out
                    self.last_f = torch.stack(fl, dim=0)
                    return {"energy": ee, "forces": fe}

            comm_ts = _DetachComm(ts_mods, weights)
            state = ts.initialize_state([copy.deepcopy(init_atoms) for _ in temps], device=torch.device("cuda"), dtype=torch.float32)
            kT = torch.tensor(temps, device="cuda", dtype=torch.float32) * MetalUnits.temperature
            dt_ps = torch.tensor(0.002, device="cuda", dtype=torch.float32)
            gamma = torch.tensor(10.0, device="cuda", dtype=torch.float32)
            state = nvt_langevin_init(state=state, model=comm_ts, kT=kT)
            trajs = [Trajectory(str(tag_dir / f"md_{int(tk)}K.traj"), "w") for tk in temps]
            csvs = [(tag_dir / f"diag_{int(tk)}K.csv").open("w", newline="", encoding="utf-8") for tk in temps]
            import csv as _csv
            writers = [_csv.writer(f) for f in csvs]
            for wr in writers:
                wr.writerow(["step", "time_ps", "temp_K", "epot_eV", "ekin_eV", "etot_eV", "sigma_f_li_mev_a"])
            li_mask_s = init_atoms.get_atomic_numbers() == 3
            n_at = len(init_atoms)
            try:
                for step in range(steps + 1):
                    if step > 0:
                        state = nvt_langevin_step(state=state, model=comm_ts, dt=dt_ps, kT=kT, gamma=gamma)
                    if step % 25 == 0 or step == steps:
                        alist = state.to_atoms() if hasattr(state, "to_atoms") else ts.io.state_to_atoms(state)
                        fm = comm_ts.last_f
                        ev = state.energy.detach().cpu().numpy() if hasattr(state, "energy") else np.zeros(len(temps))
                        tps = step * 2.0 / 1000.0
                        for si, ai in enumerate(alist):
                            trajs[si].write(ai)
                            ek, tk_i = float(ai.get_kinetic_energy()), float(ai.get_temperature())
                            ep = float(ev[si])
                            sig = 0.0
                            if fm is not None and len(tags) > 1:
                                fsub = fm[:, si * n_at:(si + 1) * n_at, :][:, li_mask_s, :].cpu().numpy() * 1000.0
                                sig = float(np.sqrt(np.mean(np.std(fsub, axis=0, ddof=0) ** 2)))
                            writers[si].writerow([step, f"{tps:.4f}", f"{tk_i:.2f}", f"{ep:.5f}", f"{ek:.5f}", f"{ep+ek:.5f}", f"{sig:.3f}"])
            finally:
                for tr in trajs:
                    tr.close()
                for cf in csvs:
                    cf.close()
            print(f"[S3-MD] {run_tag} completed via TorchSim Batch", flush=True)
        except Exception as exc:
            print(f"[S3-MD] {run_tag} TorchSim fallback to ASE ({exc})", flush=True)
            for tk in temps:
                if args.skip_existing and (tag_dir / f"md_{int(tk)}K.traj").exists():
                    continue
                md04.run_single_temperature(
                    init_atoms=init_atoms,
                    calc=ase_obj,
                    temp_k=tk,
                    dt_fs=2.0,
                    steps=steps,
                    interval=25,
                    out_dir=tag_dir,
                    bench_mode=False,
                    seed=42,
                )

    run_md_group("s3_ft_single", [best_single_tag], [1.0], single_calc)
    run_md_group("s3_ft_committee", comm_tags, comm_weights, comm_ase)

    anti_single = compute_structure_and_macro_antishake(cfg.S3_RUNS_DIR / "md" / "s3_ft_single")
    anti_comm = compute_structure_and_macro_antishake(cfg.S3_RUNS_DIR / "md" / "s3_ft_committee")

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
        f"[S3-MD-VERDICT] Single CV_D(900-1300K)={anti_single['mean_cv_d_900_1300k_pct']}% | "
        f"Comm CV_D={anti_comm['mean_cv_d_900_1300k_pct']}% | r_min={anti_comm['r_min_1300k_lower_bound_a']}A",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 NVE + 100 ps MD + 4-metric anti-shake.")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--duration-ps", type=float, default=100.0)
    parser.add_argument("--nve-ps", type=float, default=10.0)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    cfg.ensure_s3_dirs()
    if args.worker:
        run_worker_md(args)
        return

    cfg.run_in_env(
        "mlip_ts",
        [
            str(Path(__file__).resolve()),
            "--worker",
            "--duration-ps", str(args.duration_ps),
            "--nve-ps", str(args.nve_ps),
            *(["--skip-existing"] if args.skip_existing else []),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
