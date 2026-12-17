#!/usr/bin/env python3
"""Cross-env Stage 3 offline evaluation on val_liqbc_n50, lgps_val_150, c-LLZO, and Li6PS5Cl."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_config as cfg


def _load_mod(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_tail_metrics(ref_all: np.ndarray, pred_all: np.ndarray, ref_li: np.ndarray, pred_li: np.ndarray) -> dict[str, float]:
    """Compute overall, Li, Top-10%, Top-1%, P99, MaxErr, and slope metrics."""
    rmse_all = float(np.sqrt(np.mean(((pred_all - ref_all) * 1000.0) ** 2)))
    diff_li = (pred_li - ref_li) * 1000.0
    rmse_li = float(np.sqrt(np.mean(diff_li ** 2)))
    mae_li = float(np.mean(np.abs(diff_li)))

    ref_norm = np.linalg.norm(ref_li, axis=-1)
    err_norm = np.linalg.norm(diff_li, axis=-1)
    t10_mask = ref_norm >= float(np.percentile(ref_norm, 90.0))
    t01_mask = ref_norm >= float(np.percentile(ref_norm, 99.0))
    rmse_top10 = float(np.sqrt(np.mean(diff_li[t10_mask] ** 2)))
    rmse_top1 = float(np.sqrt(np.mean(diff_li[t01_mask] ** 2)))
    p99_err = float(np.percentile(err_norm, 99.0))
    max_err = float(np.max(err_norm))
    slope_li = float(np.polyfit(ref_li.ravel(), pred_li.ravel(), 1)[0])
    return {
        "rmse_all": rmse_all,
        "rmse_li": rmse_li,
        "mae_li": mae_li,
        "rmse_li_top10": rmse_top10,
        "rmse_li_top1": rmse_top1,
        "p99_err": p99_err,
        "max_err": max_err,
        "slope_li": slope_li,
    }


def eval_worker(tag: str, base_model: str, ckpt_path: str, ds_items: list[tuple[str, str]], out_root: Path) -> None:
    """Run inference for one model (FT or ZS) across specified datasets inside target env."""
    import torch

    torch.set_default_dtype(torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prep_mod = _load_mod("prep_mod", cfg.SCRIPTS_ROOT / "01_prepare_lgps.py")

    if ckpt_path:
        if base_model in ("mace_omat0", "mace_mpa0", "mace_omat0_rand"):
            from mace.calculators import MACECalculator
            calc = MACECalculator(model_paths=ckpt_path, default_dtype="float32", device=device)
        elif base_model == "sevenn_ompa":
            from sevenn.calculator import SevenNetCalculator
            calc = SevenNetCalculator(model="7net-mf-ompa", modal="omat24", device=device)
            calc.model.load_state_dict(torch.load(ckpt_path, map_location=device))
            calc.model.eval()
        elif base_model == "mattersim_5m":
            from mattersim.forcefield import MatterSimCalculator
            calc = MatterSimCalculator(load_path=ckpt_path, device=device)
        else:
            raise ValueError(f"No FT loader for {base_model}")
    else:
        if base_model in ("orb_v3_omat", "mace_omat0", "sevenn_ompa", "mattersim_5m"):
            v2_mod = _load_mod("v2_mod", cfg.SCRIPTS_ROOT / "10_eval_v2_omat.py")
            calc = v2_mod.load_v2_calculator(base_model, device)
        else:
            v1_mod = _load_mod("v1_mod", cfg.SCRIPTS_ROOT / "02_eval_offline.py")
            calc = v1_mod.load_calculator(base_model, device)

    for ds_name, ds_path in ds_items:
        p = Path(ds_path)
        if not p.exists():
            continue
        raw = read(str(p), index=":")
        if isinstance(raw, Atoms):
            raw = [raw]

        ref_f_list, pred_f_list, z_list, lengths = [], [], [], []
        t0 = time.perf_counter()
        for frame in raw:
            _, ref_f = prep_mod.extract_reference_labels(frame)
            if ref_f is None:
                continue
            aa = frame.copy()
            aa.calc = calc
            pred_f = np.asarray(aa.get_forces(), dtype=np.float32)
            ref_f_list.append(ref_f.astype(np.float32))
            pred_f_list.append(pred_f)
            z_list.append(aa.get_atomic_numbers().astype(np.int32))
            lengths.append(len(aa))

        ref_all = np.concatenate(ref_f_list, axis=0)
        pred_all = np.concatenate(pred_f_list, axis=0)
        z_all = np.concatenate(z_list, axis=0)
        li_mask = z_all == 3

        ds_dir = out_root / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ds_dir / f"pred_{tag}.npz",
            model=tag,
            base_model=base_model,
            dataset=ds_name,
            frame_lengths=np.asarray(lengths, dtype=np.int32),
            atomic_numbers=z_all,
            li_mask=li_mask,
            ref_forces_all=ref_all,
            pred_forces_all=pred_all,
            ref_forces_li=ref_all[li_mask],
            pred_forces_li=pred_all[li_mask],
            elapsed_sec=time.perf_counter() - t0,
        )
        m = compute_tail_metrics(ref_all, pred_all, ref_all[li_mask], pred_all[li_mask])
        print(
            f"[S3-EVAL] ds={ds_name:<7} tag={tag:<18} | RMSE_Li={m['rmse_li']:6.2f} "
            f"| Top10={m['rmse_li_top10']:6.2f} | P99={m['p99_err']:6.1f} | slope={m['slope_li']:6.4f}",
            flush=True,
        )

    del calc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 cross-env offline evaluation.")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--base-model", default="")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--ds-json", default="")
    args = parser.parse_args()

    cfg.ensure_s3_dirs()
    out_root = cfg.S3_RUNS_DIR / "offline_eval"

    if args.worker:
        ds_items = json.loads(args.ds_json)
        eval_worker(args.tag, args.base_model, args.ckpt, ds_items, out_root)
        return

    val_qbc = cfg.S3_DATA_DIR / "val_liqbc_n50.extxyz"
    ds_map: dict[str, Path] = {"val_qbc": val_qbc, **cfg.CROSS_DATASETS}
    ds_items = [(k, str(v)) for k, v in ds_map.items() if v.exists()]

    train_json = cfg.S3_MODELS_DIR / "train_summary.json"
    train_summary = json.loads(train_json.read_text(encoding="utf-8")) if train_json.exists() else {}

    jobs: list[tuple[str, str, str, str]] = []
    # 1) Zero-shot baselines (needed on val_qbc for leakage-free FT-vs-ZS gate; also reuse/eval on cross sets)
    for m_name, info in cfg.TOP5_REGISTRY.items():
        jobs.append((f"{m_name}_zs", m_name, "", info["env"]))

    # 2) Fine-tuned models + random ablation
    for m_name, res in train_summary.items():
        if res.get("status") != "TRAINED":
            continue
        ckpt = res.get("checkpoint", "")
        base = "mace_omat0" if m_name == "mace_omat0_rand" else m_name
        env_name = cfg.TOP5_REGISTRY.get(base, {}).get("env", "mlip_ts")
        tag = f"{m_name}_ft" if m_name != "mace_omat0_rand" else "mace_omat0_rand_ft"
        jobs.append((tag, base, ckpt, env_name))

    for tag, base, ckpt, env_name in jobs:
        # For zero-shot baselines other than orb_v3_omat anchor, only val_qbc is required if V1/V2 already ran on lgps/llzo/lpscl
        cur_ds = ds_items
        if not ckpt and base != "orb_v3_omat":
            # Still evaluate val_qbc plus any missing cross sets
            cur_ds = [(k, p) for k, p in ds_items if k == "val_qbc" or not (cfg.V2_EVAL_DIR / k / f"pred_{base}.npz").exists()]
        cfg.run_in_env(
            env_name,
            [
                str(Path(__file__).resolve()),
                "--worker",
                "--tag", tag,
                "--base-model", base,
                "--ckpt", ckpt,
                "--ds-json", json.dumps(cur_ds),
            ],
            check=False,
        )


if __name__ == "__main__":
    main()
