#!/usr/bin/env python3
"""Evaluate V2 OMat24-domain heterogeneous SOTA MLIPs across LGPS, c-LLZO, and Li6PS5Cl."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import time
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.io import read


torch.set_default_dtype(torch.float32)

V2_MODELS = (
    "orb_v3_omat",
    "mace_omat0",
    "sevenn_ompa",
    "pet_omat_s",
    "mattersim_5m",
)

MODEL_ALIASES = {
    "orb_v3": "orb_v3_omat",
    "sevenn_omat": "sevenn_ompa",
}

DATASETS = {
    "lgps": Path("~/mlip_project/data/processed/lgps_val_150.extxyz"),
    "llzo": Path("~/mlip_project/data/raw/FIRE_LLZO/LLZO/soap_test_200.xyz"),
    "lpscl": Path("~/mlip_project/data/raw/FIRE_LPSCl/Li-Li6PS5Cl/soap_selected_200_test.xyz"),
}

DEFAULT_OUT_ROOT = Path("~/mlip_project/runs/v2_eval")


def _load_mod(alias: str, filename: str):
    mod_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(alias, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_v2_calculator(model_name: str, device: str):
    """Instantiate OMat24-aligned SOTA calculators in float32 with operator acceleration."""
    if model_name == "orb_v3_omat":
        from orb_models.forcefield import pretrained
        try:
            from orb_models.forcefield.calculator import ORBCalculator
        except ImportError:
            from orb_models.forcefield.inference.calculator import ORBCalculator

        orb_ret = pretrained.orb_v3_conservative_inf_omat(
            device=device,
            precision="float32-high",
        )
        orbff = orb_ret[0] if isinstance(orb_ret, tuple) else orb_ret
        return ORBCalculator(orbff, device=device)

    if model_name == "mace_omat0":
        from mace.calculators import mace_mp

        try:
            return mace_mp(
                model="medium-omat-0",
                dispersion=False,
                default_dtype="float32",
                device=device,
                enable_cueq=True,
            )
        except Exception as exc:
            print(f"[WARN] mace_omat0 enable_cueq fallback ({exc})", flush=True)
            return mace_mp(
                model="medium-omat-0",
                dispersion=False,
                default_dtype="float32",
                device=device,
            )

    if model_name == "sevenn_ompa":
        from sevenn.calculator import SevenNetCalculator

        last_exc: Exception | None = None
        for cand_name, cand_modal in (
            ("7net-mf-ompa", "omat24"),
            ("SevenNet-MF-ompa", "omat24"),
            ("7net-mf-ompa", "mpa"),
            ("7net-omni", "omat24"),
            ("7net-l3i5", None),
        ):
            try:
                kwargs = {"model": cand_name, "device": device}
                if cand_modal is not None:
                    kwargs["modal"] = cand_modal
                return SevenNetCalculator(**kwargs)
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"All SevenNet candidates failed: {last_exc}")

    if model_name == "pet_omat_s":
        try:
            from upet.ase import UPETCalculator
        except ImportError:
            from upet.calculator import UPETCalculator

        return UPETCalculator(model="pet-omat-s", device=device)

    if model_name == "mattersim_5m":
        from mattersim.forcefield import MatterSimCalculator

        try:
            return MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth", device=device)
        except Exception:
            return MatterSimCalculator(load_path="MatterSim-v1.0.0-5M", device=device)

    raise ValueError(f"Unsupported V2 model: {model_name}")


def load_dataset_frames(path: Path) -> list[Atoms]:
    """Load and normalize reference energy/forces labels to REF_energy / REF_forces."""
    prep_mod = _load_mod("prep_lgps_mod", "01_prepare_lgps.py")
    raw = read(path, index=":")
    if isinstance(raw, Atoms):
        raw = [raw]
    cleaned: list[Atoms] = []
    for atoms in raw:
        ref_e, ref_f = prep_mod.extract_reference_labels(atoms)
        if ref_e is None or ref_f is None:
            continue
        cleaned.append(prep_mod.clean_frame(atoms, ref_e, ref_f))
    return cleaned


def evaluate_one(
    model_name: str,
    ds_name: str,
    frames: list[Atoms],
    calc: object,
    out_dir: Path,
    device: str,
) -> None:
    """Run single-model inference on one dataset and save standard .npz."""
    eval_mod = _load_mod("eval_offline_mod", "02_eval_offline.py")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    ref_e_list: list[float] = []
    pred_e_list: list[float] = []
    ref_f_list: list[np.ndarray] = []
    pred_f_list: list[np.ndarray] = []
    z_list: list[np.ndarray] = []
    lengths: list[int] = []

    t0 = time.perf_counter()
    for frame in frames:
        ref_e = float(frame.info["REF_energy"])
        ref_f = np.asarray(frame.arrays["REF_forces"], dtype=np.float32)

        atoms = frame.copy()
        atoms.calc = calc
        pred_e = float(atoms.get_potential_energy())
        pred_f = np.asarray(atoms.get_forces(), dtype=np.float32)

        ref_e_list.append(ref_e)
        pred_e_list.append(pred_e)
        ref_f_list.append(ref_f)
        pred_f_list.append(pred_f)
        z_list.append(atoms.get_atomic_numbers().astype(np.int32))
        lengths.append(len(atoms))
    elapsed = time.perf_counter() - t0

    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        if device.startswith("cuda")
        else 0.0
    )

    ref_all = np.concatenate(ref_f_list, axis=0)
    pred_all = np.concatenate(pred_f_list, axis=0)
    z_all = np.concatenate(z_list, axis=0)
    li_mask = z_all == 3

    rmse_all, mae_all, slope_all = eval_mod.compute_force_metrics(ref_all, pred_all)
    rmse_li, mae_li, slope_li = eval_mod.compute_force_metrics(ref_all[li_mask], pred_all[li_mask])

    ds_dir = out_dir / ds_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    out_path = ds_dir / f"pred_{model_name}.npz"
    np.savez_compressed(
        out_path,
        model=model_name,
        dataset=ds_name,
        device=device,
        frame_lengths=np.asarray(lengths, dtype=np.int32),
        atomic_numbers=z_all,
        li_mask=li_mask,
        ref_energies=np.asarray(ref_e_list, dtype=np.float64),
        pred_energies=np.asarray(pred_e_list, dtype=np.float64),
        ref_forces_all=ref_all,
        pred_forces_all=pred_all,
        ref_forces_li=ref_all[li_mask],
        pred_forces_li=pred_all[li_mask],
        elapsed_sec=elapsed,
        peak_vram_mib=peak_vram,
    )

    ms_fr = (elapsed / max(len(frames), 1)) * 1000.0
    print(
        f"[V2-EVAL] ds={ds_name:<6} model={model_name:<13} | RMSE_all={rmse_all:6.2f} "
        f"| RMSE_Li={rmse_li:6.2f} | slope_Li={slope_li:6.4f} | {ms_fr:5.1f} ms/fr | {peak_vram:6.1f} MiB",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate V2 OMat24 MLIP models.")
    parser.add_argument(
        "--models",
        default="orb_v3_omat,mace_omat0,sevenn_ompa,pet_omat_s",
        help="Comma-separated model names from V2_MODELS.",
    )
    parser.add_argument("--datasets", default="lgps,llzo,lpscl")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    out_root = args.out_root.expanduser().resolve()
    req_models = [MODEL_ALIASES.get(m.strip(), m.strip()) for m in args.models.split(",") if m.strip()]
    req_ds = [d.strip() for d in args.datasets.split(",") if d.strip()]

    loaded_ds: dict[str, list[Atoms]] = {}
    for d in req_ds:
        p = DATASETS[d].expanduser().resolve()
        if p.exists():
            loaded_ds[d] = load_dataset_frames(p)
            if d == "llzo" and loaded_ds[d]:
                from ase.io import write as ase_write
                llzo_cif = Path("~/mlip_project/data/processed/llzo_md.cif").expanduser().resolve()
                llzo_cif.parent.mkdir(parents=True, exist_ok=True)
                best_llzo = min(loaded_ds[d], key=lambda a: float(a.info["REF_energy"])).copy()
                best_llzo.calc = None
                ase_write(llzo_cif, best_llzo, format="cif")
        else:
            print(f"[WARN] Dataset '{d}' missing at {p}, skipping.", flush=True)

    for m in req_models:
        if m not in V2_MODELS:
            print(f"[WARN] Unknown V2 model '{m}', skipping.", flush=True)
            continue

        pending_ds = [
            d for d in loaded_ds
            if not (args.skip_existing and (out_root / d / f"pred_{m}.npz").exists())
        ]
        if not pending_ds:
            print(f"[SKIP] {m} already evaluated on {list(loaded_ds.keys())}", flush=True)
            continue

        try:
            calc = load_v2_calculator(m, device)
            for d in pending_ds:
                evaluate_one(m, d, loaded_ds[d], calc, out_root, device)
            del calc
        except Exception as exc:
            print(f"[FAIL] model={m} failed: {type(exc).__name__}: {exc}", flush=True)
        finally:
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
