#!/usr/bin/env python3
"""Short warmup-excluded TorchSim throughput & VRAM scaling benchmark."""

from __future__ import annotations

import argparse
import copy
import gc
import time
from pathlib import Path

import torch
from ase.io import read


torch.set_default_dtype(torch.float32)

DEFAULT_STRUCTURE = Path("~/mlip_project/data/processed/lgps_md_100.cif")
L20_USABLE_VRAM_MIB = 6800.0
MIN_MARGIN_MIB = 1024.0


def build_committee(models: list[str], weights: list[float], device: str):
    """Build TorchSim SerialDetachCommittee with operator acceleration."""
    from torch_sim.models.interface import ModelInterface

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

            try:
                raw_mace = mace_mp(
                    model="medium-omat-0",
                    device=device,
                    default_dtype="float32",
                    enable_cueq=True,
                    return_raw_model=True,
                )
            except Exception:
                raw_mace = mace_mp(
                    model="medium-omat-0",
                    device=device,
                    default_dtype="float32",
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
            raise ValueError(f"Unsupported TorchSim bench model: {m_name}")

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

        def forward(self, state, **kwargs):
            e_ens = None
            f_ens = None
            for mod, w in zip(self.sub_models, self.sub_weights):
                out = mod(state)
                e_k = out["energy"].detach()
                f_k = out["forces"].detach()
                e_ens = w * e_k if e_ens is None else e_ens + w * e_k
                f_ens = w * f_k if f_ens is None else f_ens + w * f_k
                del out
            return {"energy": e_ens, "forces": f_ens}

    return SerialDetachCommittee(ts_models, weights)


def bench_one_batch_size(
    init_atoms,
    committee,
    batch_size: int,
    warmup_steps: int,
    bench_steps: int,
    ase_ref_ms: float,
    device: str,
) -> dict[str, float | int | str]:
    """Run warmup_steps (excluded) then timed bench_steps for a given replica count."""
    import torch_sim as ts
    from torch_sim.integrators import nvt_langevin_init, nvt_langevin_step
    from torch_sim.units import MetalUnits

    temps = [700.0 + (i % 4) * 200.0 for i in range(batch_size)]
    atoms_batch = [copy.deepcopy(init_atoms) for _ in range(batch_size)]
    state = ts.initialize_state(atoms_batch, device=torch.device(device), dtype=torch.float32)

    kT = torch.tensor(temps, device=device, dtype=torch.float32) * MetalUnits.temperature
    dt_ps = torch.tensor(0.002, device=device, dtype=torch.float32)
    gamma = torch.tensor(10.0, device=device, dtype=torch.float32)

    state = nvt_langevin_init(state=state, model=committee, kT=kT)
    for _ in range(warmup_steps):
        state = nvt_langevin_step(state=state, model=committee, dt=dt_ps, kT=kT, gamma=gamma)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(bench_steps):
        state = nvt_langevin_step(state=state, model=committee, dt=dt_ps, kT=kT, gamma=gamma)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        if device.startswith("cuda")
        else 0.0
    )
    eff_ms = (elapsed / max(1, bench_steps * batch_size)) * 1000.0
    speedup = ase_ref_ms / max(eff_ms, 1e-6)
    margin = L20_USABLE_VRAM_MIB - peak_vram
    status = "PASS" if (margin >= MIN_MARGIN_MIB or device == "cpu") else "LOW_MEM"

    return {
        "batch_size": batch_size,
        "total_atoms": batch_size * len(init_atoms),
        "eff_ms": eff_ms,
        "speedup_vs_ase": speedup,
        "peak_vram_mib": peak_vram,
        "margin_mib": margin,
        "status": status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cold-start-free TorchSim parallel scaling benchmark.")
    parser.add_argument("--models", default="orb_v3_omat,mace_omat0")
    parser.add_argument("--weights", default="0.980,0.020")
    parser.add_argument("--structure", type=Path, default=DEFAULT_STRUCTURE)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--bench-steps", type=int, default=100)
    parser.add_argument("--ase-ref-ms", type=float, default=62.94)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    weights = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
    init_atoms = read(args.structure.expanduser().resolve())
    committee = build_committee(models, weights, device)

    print(
        f"[TS-BENCH] models={models} natoms={len(init_atoms)} "
        f"warmup={args.warmup_steps} timed={args.bench_steps} ASE_ref={args.ase_ref_ms:.2f} ms/step"
    )
    print(f"           {'Batch':>5} {'Atoms':>6} {'ms/(st*T)':>9} {'Speedup':>8} {'VRAM(MiB)':>10} {'Margin':>9} {'Status':>7}")

    passing: list[dict[str, float | int | str]] = []
    for bs in args.batch_sizes:
        try:
            res = bench_one_batch_size(
                init_atoms=init_atoms,
                committee=committee,
                batch_size=bs,
                warmup_steps=args.warmup_steps,
                bench_steps=args.bench_steps,
                ase_ref_ms=args.ase_ref_ms,
                device=device,
            )
            print(
                f"           {res['batch_size']:5d} {res['total_atoms']:6d} {res['eff_ms']:9.2f} "
                f"{res['speedup_vs_ase']:7.2f}x {res['peak_vram_mib']:10.1f} {res['margin_mib']:9.1f} {res['status']:>7}"
            )
            if res["status"] == "PASS":
                passing.append(res)
        except Exception as exc:
            print(f"           {bs:5d} {bs * len(init_atoms):6d}   FAILED ({type(exc).__name__})")
        finally:
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    if passing:
        best = min(passing, key=lambda r: float(r["eff_ms"]))
        print(
            f"[TS-BENCH-VERDICT] recommended_batch={best['batch_size']} "
            f"({best['speedup_vs_ase']:.2f}x vs ASE, VRAM={best['peak_vram_mib']:.1f} MiB)"
        )
    else:
        print("[TS-BENCH-VERDICT] no batch size passed VRAM margin check")


if __name__ == "__main__":
    main()
