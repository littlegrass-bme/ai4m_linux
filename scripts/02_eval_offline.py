#!/usr/bin/env python3
"""Offline zero-shot force/energy evaluation on LGPS validation set."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.io import read


torch.set_default_dtype(torch.float32)

SUPPORTED_MODELS = (
    "chgnet",
    "mace_mp0",
    "mace_mpa0",
    "sevenn_0",
    "matgl_m3gnet",
    "orb_v3",
    "mattersim_1m",
)

DEFAULT_VAL_PATH = Path("~/mlip_project/data/processed/lgps_val_150.extxyz")
DEFAULT_OUT_DIR = Path("~/mlip_project/runs/offline_eval")


def load_calculator(model_name: str, device: str):
    """Lazily import and instantiate the requested MLIP ASE calculator in float32."""
    if model_name == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator

        return CHGNetCalculator(use_device=device)

    if model_name == "mace_mp0":
        from mace.calculators import mace_mp

        return mace_mp(
            model="medium",
            dispersion=False,
            default_dtype="float32",
            device=device,
        )

    if model_name == "mace_mpa0":
        from mace.calculators import mace_mp

        return mace_mp(
            model="medium-mpa-0",
            dispersion=False,
            default_dtype="float32",
            device=device,
        )

    if model_name == "sevenn_0":
        from sevenn.calculator import SevenNetCalculator

        return SevenNetCalculator(model="7net-0", device=device)

    if model_name == "matgl_m3gnet":
        import matgl
        from matgl.ext.ase import PESCalculator

        if hasattr(matgl, "set_default_dtype"):
            matgl.set_default_dtype("float", 32)
        pot = matgl.load_model("M3GNet-MP-2021.2.8-PES")
        if hasattr(pot, "to"):
            pot = pot.to(device)
        return PESCalculator(pot)

    if model_name == "orb_v3":
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.calculator import ORBCalculator

        orbff = pretrained.orb_v3_conservative_inf_omat(
            device=device,
            precision="float32-highest",
        )
        return ORBCalculator(orbff, device=device)

    if model_name == "mattersim_1m":
        from mattersim.forcefield import MatterSimCalculator

        return MatterSimCalculator(
            load_path="MatterSim-v1.0.0-1M.pth",
            device=device,
        )

    raise ValueError(f"Unsupported model: {model_name}")


def compute_force_metrics(
    ref_f: np.ndarray,
    pred_f: np.ndarray,
) -> tuple[float, float, float]:
    """Return (RMSE_meV_A, MAE_meV_A, linear_slope)."""
    diff_mev = (pred_f - ref_f) * 1000.0
    rmse = float(np.sqrt(np.mean(diff_mev ** 2)))
    mae = float(np.mean(np.abs(diff_mev)))
    slope = float(np.polyfit(ref_f.ravel(), pred_f.ravel(), 1)[0])
    return rmse, mae, slope


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline MLIP evaluation.")
    parser.add_argument("--model", required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--input", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    in_path = args.input.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = read(in_path, index=":")
    if isinstance(frames, Atoms):
        frames = [frames]

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    calc = load_calculator(args.model, device)

    ref_energies: list[float] = []
    pred_energies: list[float] = []
    ref_forces_list: list[np.ndarray] = []
    pred_forces_list: list[np.ndarray] = []
    atomic_numbers_list: list[np.ndarray] = []
    frame_lengths: list[int] = []

    t0 = time.perf_counter()
    for frame in frames:
        ref_e = float(frame.info["REF_energy"])
        ref_f = np.asarray(frame.arrays["REF_forces"], dtype=np.float32)

        atoms = frame.copy()
        atoms.calc = calc
        pred_e = float(atoms.get_potential_energy())
        pred_f = np.asarray(atoms.get_forces(), dtype=np.float32)

        ref_energies.append(ref_e)
        pred_energies.append(pred_e)
        ref_forces_list.append(ref_f)
        pred_forces_list.append(pred_f)
        atomic_numbers_list.append(atoms.get_atomic_numbers().astype(np.int32))
        frame_lengths.append(len(atoms))
    elapsed = time.perf_counter() - t0

    peak_vram_mib = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        if device.startswith("cuda")
        else 0.0
    )

    ref_forces_all = np.concatenate(ref_forces_list, axis=0)
    pred_forces_all = np.concatenate(pred_forces_list, axis=0)
    atomic_numbers_all = np.concatenate(atomic_numbers_list, axis=0)
    li_mask = atomic_numbers_all == 3

    rmse_all, mae_all, slope_all = compute_force_metrics(ref_forces_all, pred_forces_all)
    rmse_li, mae_li, slope_li = compute_force_metrics(
        ref_forces_all[li_mask],
        pred_forces_all[li_mask],
    )

    out_path = out_dir / f"pred_{args.model}.npz"
    np.savez_compressed(
        out_path,
        model=args.model,
        device=device,
        frame_lengths=np.asarray(frame_lengths, dtype=np.int32),
        atomic_numbers=atomic_numbers_all,
        li_mask=li_mask,
        ref_energies=np.asarray(ref_energies, dtype=np.float64),
        pred_energies=np.asarray(pred_energies, dtype=np.float64),
        ref_forces_all=ref_forces_all,
        pred_forces_all=pred_forces_all,
        ref_forces_li=ref_forces_all[li_mask],
        pred_forces_li=pred_forces_all[li_mask],
        elapsed_sec=elapsed,
        peak_vram_mib=peak_vram_mib,
    )

    ms_per_frame = (elapsed / len(frames)) * 1000.0
    print(f"[EVAL] model={args.model} device={device} frames={len(frames)}")
    print(f"[ALL ] RMSE={rmse_all:.2f} meV/A | MAE={mae_all:.2f} meV/A | slope={slope_all:.4f}")
    print(f"[Li  ] RMSE={rmse_li:.2f} meV/A | MAE={mae_li:.2f} meV/A | slope={slope_li:.4f}")
    print(f"[PERF] time={elapsed:.2f}s ({ms_per_frame:.1f} ms/frame) | peak_VRAM={peak_vram_mib:.1f} MiB")
    print(f"[OUT ] saved -> {out_path}")


if __name__ == "__main__":
    main()
