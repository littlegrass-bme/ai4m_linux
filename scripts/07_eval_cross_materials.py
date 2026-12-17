#!/usr/bin/env python3
"""Cross-material zero-shot evaluation on c-LLZO and Li6PS5Cl test sets."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase import Atoms
from ase.io import read


torch.set_default_dtype(torch.float32)

DEFAULT_DATASETS = {
    "c-LLZO": Path("~/mlip_project/data/raw/FIRE_LLZO/LLZO/soap_test_200.xyz"),
    "Li6PS5Cl": Path("~/mlip_project/data/raw/FIRE_LPSCl/Li-Li6PS5Cl/soap_selected_200_test.xyz"),
}
DEFAULT_OUT_JSON = Path("~/mlip_project/runs/cross_eval/cross_summary.json")


def _load_mod(alias: str, filename: str):
    mod_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(alias, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_labeled_frames(path: Path, max_frames: int) -> tuple[list[Atoms], np.ndarray, np.ndarray, np.ndarray]:
    """Load frames with reference forces and return (frames, ref_all, ref_li, li_mask)."""
    prep_mod = _load_mod("prep_lgps_mod", "01_prepare_lgps.py")
    raw_frames = read(path, index=":")
    if isinstance(raw_frames, Atoms):
        raw_frames = [raw_frames]
    if max_frames > 0 and max_frames < len(raw_frames):
        raw_frames = raw_frames[:max_frames]

    cleaned: list[Atoms] = []
    ref_forces_list: list[np.ndarray] = []
    z_list: list[np.ndarray] = []
    for a in raw_frames:
        ref_e, ref_f = prep_mod.extract_reference_labels(a)
        if ref_e is None or ref_f is None:
            continue
        c = prep_mod.clean_frame(a, ref_e, ref_f)
        cleaned.append(c)
        ref_forces_list.append(ref_f.astype(np.float32))
        z_list.append(c.get_atomic_numbers())

    ref_all = np.concatenate(ref_forces_list, axis=0)
    z_all = np.concatenate(z_list, axis=0)
    li_mask = z_all == 3
    return cleaned, ref_all, ref_all[li_mask], li_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-material zero-shot MLIP evaluation.")
    parser.add_argument("--models", default="orb_v3,mace_mpa0,chgnet")
    parser.add_argument("--comm-weights", default="0.939,0.061", help="Weights for first two models.")
    parser.add_argument("--max-frames", type=int, default=200)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    eval_mod = _load_mod("eval_offline_mod", "02_eval_offline.py")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cw = [float(x.strip()) for x in args.comm_weights.split(",") if x.strip()]

    available_sets = {
        name: p.expanduser().resolve()
        for name, p in DEFAULT_DATASETS.items()
        if p.expanduser().resolve().exists()
    }
    if not available_sets:
        raise FileNotFoundError("No cross-material test datasets found under ~/mlip_project/data/raw/")

    loaded_data: dict[str, tuple[list[Atoms], np.ndarray, np.ndarray, np.ndarray]] = {}
    for mat_name, mat_path in available_sets.items():
        loaded_data[mat_name] = load_labeled_frames(mat_path, args.max_frames)

    preds: dict[str, dict[str, tuple[np.ndarray, float]]] = {m: {} for m in available_sets}
    t_total = time.perf_counter()

    for model_name in models:
        calc = eval_mod.load_calculator(model_name, device)
        for mat_name, (frames, _, _, _) in loaded_data.items():
            t0 = time.perf_counter()
            f_list: list[np.ndarray] = []
            for frame in frames:
                atoms = frame.copy()
                atoms.calc = calc
                f_list.append(np.asarray(atoms.get_forces(), dtype=np.float32))
            preds[mat_name][model_name] = (np.concatenate(f_list, axis=0), time.perf_counter() - t0)
        del calc
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    results: dict[str, Any] = {}
    print(f"[CROSS-VERDICT] {'Material':<10} {'Model':<14} {'RMSE_all':>8} {'RMSE_Li':>8} {'MAE_Li':>7} {'Slope_Li':>8} {'Time(s)':>7}")
    for mat_name, (frames, ref_all, ref_li, li_mask) in loaded_data.items():
        mat_res: dict[str, Any] = {"frames": len(frames), "models": {}}
        for model_name in models:
            pred_all, sec = preds[mat_name][model_name]
            pred_li = pred_all[li_mask]
            rmse_all, _, _ = eval_mod.compute_force_metrics(ref_all, pred_all)
            rmse_li, mae_li, slope_li = eval_mod.compute_force_metrics(ref_li, pred_li)
            mat_res["models"][model_name] = {
                "rmse_all": rmse_all,
                "rmse_li": rmse_li,
                "mae_li": mae_li,
                "slope_li": slope_li,
                "elapsed_sec": sec,
            }
            print(
                f"                {mat_name:<10} {model_name:<14} {rmse_all:8.2f} {rmse_li:8.2f} "
                f"{mae_li:7.2f} {slope_li:8.4f} {sec:7.1f}"
            )

        if len(models) >= 2 and len(cw) == 2:
            w = np.asarray(cw, dtype=np.float64)
            w /= w.sum()
            p0 = preds[mat_name][models[0]][0]
            p1 = preds[mat_name][models[1]][0]
            p_comm = w[0] * p0 + w[1] * p1
            rmse_all, _, _ = eval_mod.compute_force_metrics(ref_all, p_comm)
            rmse_li, mae_li, slope_li = eval_mod.compute_force_metrics(ref_li, p_comm[li_mask])
            comm_name = f"comm({w[0]:.2f}/{w[1]:.2f})"
            mat_res["models"][comm_name] = {
                "rmse_all": rmse_all,
                "rmse_li": rmse_li,
                "mae_li": mae_li,
                "slope_li": slope_li,
            }
            print(
                f"                {mat_name:<10} {comm_name:<14} {rmse_all:8.2f} {rmse_li:8.2f} "
                f"{mae_li:7.2f} {slope_li:8.4f} {'-':>7}"
            )
        results[mat_name] = mat_res

    out_json = args.out_json.expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[OUT          ] elapsed={time.perf_counter() - t_total:.1f}s | saved -> {out_json}")


if __name__ == "__main__":
    main()
