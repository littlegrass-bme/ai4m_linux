#!/usr/bin/env python3
"""Fine-tune MACE-MPA-0 on QBC ablation splits (random, all_qbc, li_qbc) and evaluate."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase import Atoms
from ase.io import read


torch.set_default_dtype(torch.float32)

DEFAULT_QBC_DIR = Path("~/mlip_project/data/processed/qbc")
DEFAULT_VAL_PATH = Path("~/mlip_project/data/processed/lgps_val_150.extxyz")
DEFAULT_MODELS_DIR = Path("~/mlip_project/models/mace_ablation")
DEFAULT_OUT_DIR = Path("~/mlip_project/runs/finetune")


def _load_eval_mod():
    mod_path = Path(__file__).resolve().parent / "02_eval_offline.py"
    spec = importlib.util.spec_from_file_location("eval_offline_mod", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_trained_model(model_dir: Path, run_name: str) -> Path:
    """Locate the best saved MACE .model checkpoint produced by mace_run_train."""
    candidates = sorted(
        p for p in model_dir.glob(f"{run_name}*.model")
        if "compiled" not in p.name
    )
    if not candidates:
        candidates = sorted(model_dir.glob(f"{run_name}*.model"))
    if not candidates:
        raise FileNotFoundError(f"No .model file matching '{run_name}*' in {model_dir}")
    for p in candidates:
        if "stagetwo" in p.name:
            return p
    return max(candidates, key=lambda p: p.stat().st_mtime)


def eval_mace_model(
    model_path: Path,
    val_frames: list[Atoms],
    device: str,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate a fine-tuned MACE .model on the unified 150-frame LGPS validation set."""
    from mace.calculators import MACECalculator

    eval_mod = _load_eval_mod()
    calc = MACECalculator(
        model_paths=str(model_path),
        default_dtype="float32",
        device=device,
    )

    ref_forces_list: list[np.ndarray] = []
    pred_forces_list: list[np.ndarray] = []
    z_list: list[np.ndarray] = []

    t0 = time.perf_counter()
    for frame in val_frames:
        ref_forces_list.append(np.asarray(frame.arrays["REF_forces"], dtype=np.float32))
        atoms = frame.copy()
        atoms.calc = calc
        pred_forces_list.append(np.asarray(atoms.get_forces(), dtype=np.float32))
        z_list.append(atoms.get_atomic_numbers())
    elapsed = time.perf_counter() - t0

    del calc
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    ref_all = np.concatenate(ref_forces_list, axis=0)
    pred_all = np.concatenate(pred_forces_list, axis=0)
    li_mask = np.concatenate(z_list, axis=0) == 3

    rmse_all, mae_all, slope_all = eval_mod.compute_force_metrics(ref_all, pred_all)
    rmse_li, mae_li, slope_li = eval_mod.compute_force_metrics(ref_all[li_mask], pred_all[li_mask])
    metrics = {
        "rmse_all": rmse_all,
        "mae_all": mae_all,
        "slope_all": slope_all,
        "rmse_li": rmse_li,
        "mae_li": mae_li,
        "slope_li": slope_li,
        "eval_sec": elapsed,
    }
    return metrics, pred_all, pred_all[li_mask]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MACE-MPA-0 QBC fine-tuning ablation.")
    parser.add_argument("--strategies", nargs="+", default=["random", "all_qbc", "li_qbc"])
    parser.add_argument("--qbc-dir", type=Path, default=DEFAULT_QBC_DIR)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--foundation-model", default="medium-mpa-0")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    qbc_dir = args.qbc_dir.expanduser().resolve()
    val_path = args.val_path.expanduser().resolve()
    models_dir = args.models_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_frames = read(val_path, index=":")
    if isinstance(val_frames, Atoms):
        val_frames = [val_frames]

    results: dict[str, Any] = {}
    for strat in args.strategies:
        tr_file = qbc_dir / f"train_{strat}.extxyz"
        va_file = qbc_dir / f"val_{strat}.extxyz"
        if not tr_file.exists() or not va_file.exists():
            raise FileNotFoundError(f"Missing QBC split files for '{strat}' in {qbc_dir}")

        run_name = f"ft_mpa0_{strat}"
        s_dir = models_dir / strat
        for sub in ("models", "logs", "checkpoints", "results"):
            (s_dir / sub).mkdir(parents=True, exist_ok=True)

        cmd = [
            "mace_run_train",
            f"--name={run_name}",
            f"--train_file={tr_file}",
            f"--valid_file={va_file}",
            f"--foundation_model={args.foundation_model}",
            "--default_dtype=float32",
            "--energy_key=REF_energy",
            "--forces_key=REF_forces",
            "--E0s=average",
            "--lr=0.001",
            f"--batch_size={args.batch_size}",
            f"--valid_batch_size={args.batch_size}",
            f"--max_num_epochs={args.epochs}",
            f"--patience={args.patience}",
            "--ema",
            "--ema_decay=0.99",
            "--amsgrad",
            f"--device={device}",
            f"--seed={args.seed}",
            f"--model_dir={s_dir / 'models'}",
            f"--log_dir={s_dir / 'logs'}",
            f"--checkpoints_dir={s_dir / 'checkpoints'}",
            f"--results_dir={s_dir / 'results'}",
        ]

        print(f"[FT-START] strategy={strat} epochs={args.epochs} batch={args.batch_size}", flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        train_sec = time.perf_counter() - t0

        best_model = find_trained_model(s_dir / "models", run_name)
        metrics, pred_all, pred_li = eval_mace_model(best_model, val_frames, device)
        metrics["train_sec"] = train_sec
        metrics["model_path"] = str(best_model)
        results[strat] = metrics

        np.savez_compressed(
            out_dir / f"pred_{run_name}.npz",
            model=run_name,
            pred_forces_all=pred_all,
            pred_forces_li=pred_li,
        )

    print(f"[FT-VERDICT] {'Strategy':<10} {'RMSE_all':>8} {'RMSE_Li':>8} {'MAE_Li':>7} {'Slope_Li':>8} {'Train(m)':>8}")
    for strat, m in results.items():
        print(
            f"             {strat:<10} {m['rmse_all']:8.2f} {m['rmse_li']:8.2f} "
            f"{m['mae_li']:7.2f} {m['slope_li']:8.4f} {m['train_sec']/60.0:8.1f}"
        )

    out_json = out_dir / "finetune_ablation.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[OUT       ] saved -> {out_json}")


if __name__ == "__main__":
    main()
EOF