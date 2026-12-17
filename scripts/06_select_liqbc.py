#!/usr/bin/env python3
"""Select 150 high-disagreement LGPS frames via Li-QBC and export ablation splits."""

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
from ase.io import read, write


torch.set_default_dtype(torch.float32)

DEFAULT_RAW_DIR = Path("~/mlip_project/data/repos/mace-ft-tutorial/examples/LiGePS-SSE-PBE")
DEFAULT_VAL_PATH = Path("~/mlip_project/data/processed/lgps_val_150.extxyz")
DEFAULT_OUT_DIR = Path("~/mlip_project/data/processed/qbc")
DEFAULT_RUN_JSON = Path("~/mlip_project/runs/finetune/qbc_scores.json")


def _load_mod(alias: str, filename: str):
    mod_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(alias, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_candidate_pool(raw_dir: Path, val_path: Path) -> list[Atoms]:
    """Load deduplicated raw frames excluding the 150-frame validation set."""
    prep_mod = _load_mod("prep_lgps_mod", "01_prepare_lgps.py")

    val_frames = read(val_path, index=":")
    if isinstance(val_frames, Atoms):
        val_frames = [val_frames]
    val_keys = {
        prep_mod.frame_dedup_key(a, float(a.info["REF_energy"]))
        for a in val_frames
    }

    seen_keys = set(val_keys)
    pool: list[Atoms] = []
    for fpath in sorted(raw_dir.rglob("*.extxyz")):
        if fpath.relative_to(raw_dir).as_posix() == "iter.000000/output.extxyz":
            continue
        loaded = read(fpath, index=":")
        if isinstance(loaded, Atoms):
            loaded = [loaded]
        for atoms in loaded:
            ref_e, ref_f = prep_mod.extract_reference_labels(atoms)
            if ref_e is None or ref_f is None:
                continue
            key = prep_mod.frame_dedup_key(atoms, ref_e)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            pool.append(prep_mod.clean_frame(atoms, ref_e, ref_f))
    return pool


def score_model_forces(
    model_name: str,
    pool: list[Atoms],
    device: str,
    batch_log: int,
) -> list[np.ndarray]:
    """Run forward force inference on candidate pool with periodic progress/ETA logs."""
    eval_mod = _load_mod("eval_offline_mod", "02_eval_offline.py")
    calc = eval_mod.load_calculator(model_name, device)
    forces_list: list[np.ndarray] = []
    n_total = len(pool)
    t0 = time.perf_counter()

    for idx, frame in enumerate(pool, start=1):
        atoms = frame.copy()
        atoms.calc = calc
        f = np.asarray(atoms.get_forces(), dtype=np.float32)
        forces_list.append(f)

        if batch_log > 0 and (idx % batch_log == 0 or idx == n_total):
            elapsed = time.perf_counter() - t0
            rate = idx / max(elapsed, 1e-6)
            eta_s = (n_total - idx) / max(rate, 1e-6)
            print(
                f"[QBC-PROG] {model_name}: {idx}/{n_total} ({100.0 * idx / n_total:.1f}%) "
                f"| elapsed={elapsed:.1f}s | ETA={eta_s:.1f}s",
                flush=True,
            )

    del calc
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return forces_list


def export_split(
    name: str,
    indices: np.ndarray,
    pool: list[Atoms],
    out_dir: Path,
    train_frac: float,
    rng: np.random.Generator,
) -> tuple[Path, Path]:
    """Shuffle selected indices and write 8:2 train/val extxyz splits."""
    perm = rng.permutation(indices)
    n_train = int(round(len(perm) * train_frac))
    train_frames = [pool[int(i)] for i in perm[:n_train]]
    val_frames = [pool[int(i)] for i in perm[n_train:]]

    tr_path = out_dir / f"train_{name}.extxyz"
    va_path = out_dir / f"val_{name}.extxyz"
    write(tr_path, train_frames, format="extxyz")
    write(va_path, val_frames, format="extxyz")
    return tr_path, va_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Li-QBC frame selection on LGPS pool.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-json", type=Path, default=DEFAULT_RUN_JSON)
    parser.add_argument("--models", default="orb_v3,mace_mpa0")
    parser.add_argument("--n-select", type=int, default=150)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--max-pool", type=int, default=0, help="0 uses full ~6400 pool.")
    parser.add_argument("--batch-log", type=int, default=500)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    raw_dir = args.raw_dir.expanduser().resolve()
    val_path = args.val_path.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    run_json = args.run_json.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_json.parent.mkdir(parents=True, exist_ok=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if len(models) < 2:
        raise ValueError("Need at least 2 models for QBC disagreement.")

    t_start = time.perf_counter()
    pool = build_candidate_pool(raw_dir, val_path)
    if args.max_pool > 0 and args.max_pool < len(pool):
        sub_idx = np.linspace(0, len(pool) - 1, args.max_pool, dtype=int)
        pool = [pool[int(i)] for i in sub_idx]

    print(f"[QBC-INIT] pool={len(pool)} frames | models={models} | n_select={args.n_select}", flush=True)

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    preds_by_model = {
        m: score_model_forces(m, pool, device, args.batch_log)
        for m in models
    }

    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        if device.startswith("cuda")
        else 0.0
    )

    sigma_all = np.empty(len(pool), dtype=np.float64)
    sigma_li = np.empty(len(pool), dtype=np.float64)
    natoms_arr = np.empty(len(pool), dtype=np.int32)

    for i, frame in enumerate(pool):
        f_stack = np.stack([preds_by_model[m][i] for m in models], axis=0) * 1000.0
        sigma_all[i] = float(np.sqrt(np.mean(np.std(f_stack, axis=0, ddof=0) ** 2)))
        li_mask = frame.get_atomic_numbers() == 3
        sigma_li[i] = float(np.sqrt(np.mean(np.std(f_stack[:, li_mask, :], axis=0, ddof=0) ** 2)))
        natoms_arr[i] = len(frame)

    n_sel = min(args.n_select, len(pool))
    rng = np.random.default_rng(args.seed)
    idx_random = rng.choice(len(pool), size=n_sel, replace=False)
    idx_all_qbc = np.argsort(sigma_all)[::-1][:n_sel]
    idx_li_qbc = np.argsort(sigma_li)[::-1][:n_sel]

    splits = {
        "random": idx_random,
        "all_qbc": idx_all_qbc,
        "li_qbc": idx_li_qbc,
    }

    summary: dict[str, Any] = {
        "pool_size": len(pool),
        "n_select": n_sel,
        "models": models,
        "elapsed_sec": time.perf_counter() - t_start,
        "peak_vram_mib": peak_vram,
        "strategies": {},
    }

    print(f"[QBC-VERDICT] pool={len(pool)} | time={summary['elapsed_sec']:.1f}s | peak_VRAM={peak_vram:.1f} MiB")
    for s_name, s_idx in splits.items():
        tr_p, va_p = export_split(s_name, s_idx, pool, out_dir, args.train_frac, rng)
        mean_sig_li = float(np.mean(sigma_li[s_idx]))
        mean_sig_all = float(np.mean(sigma_all[s_idx]))
        n50_cnt = int(np.sum(natoms_arr[s_idx] == 50))
        n400_cnt = int(np.sum(natoms_arr[s_idx] == 400))
        summary["strategies"][s_name] = {
            "mean_sigma_li_mev_a": mean_sig_li,
            "mean_sigma_all_mev_a": mean_sig_all,
            "n50_count": n50_cnt,
            "n400_count": n400_cnt,
            "train_path": str(tr_p),
            "val_path": str(va_p),
        }
        print(
            f"              {s_name:<8} | sig_Li={mean_sig_li:6.2f} | sig_all={mean_sig_all:6.2f} "
            f"| N50={n50_cnt:3d}, N400={n400_cnt:3d}"
        )

    run_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OUT        ] saved -> {run_json}")


if __name__ == "__main__":
    main()
