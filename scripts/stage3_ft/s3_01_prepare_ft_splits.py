#!/usr/bin/env python3
"""Prepare pure N=50 Li-QBC & random splits with dual-format labels and zero-leakage assertions."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_config as cfg


def _load_mod(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def attach_dual_labels(frames: list[Atoms]) -> list[Atoms]:
    """Attach both REF_energy/REF_forces (MACE) and SinglePointCalculator energy/forces (SevenNet/MatterSim)."""
    labeled: list[Atoms] = []
    for frame in frames:
        ref_e = float(frame.info["REF_energy"])
        ref_f = np.asarray(frame.arrays["REF_forces"], dtype=np.float64)
        a = frame.copy()
        a.info["REF_energy"] = ref_e
        a.arrays["REF_forces"] = ref_f
        a.calc = SinglePointCalculator(a, energy=ref_e, forces=ref_f)
        labeled.append(a)
    return labeled


def build_n50_candidate_pool() -> tuple[list[Atoms], set[tuple[Any, ...]]]:
    """Load deduplicated N=50 frames strictly excluding lgps_val_150.extxyz."""
    prep_mod = _load_mod("prep_lgps_mod", cfg.SCRIPTS_ROOT / "01_prepare_lgps.py")

    val_frames = read(str(cfg.VAL_LGPS_150), index=":")
    if isinstance(val_frames, Atoms):
        val_frames = [val_frames]
    val_keys = {
        prep_mod.frame_dedup_key(a, float(a.info["REF_energy"]))
        for a in val_frames
    }

    seen_keys = set(val_keys)
    pool_n50: list[Atoms] = []
    for fpath in sorted(cfg.RAW_LGPS_DIR.rglob("*.extxyz")):
        if fpath.relative_to(cfg.RAW_LGPS_DIR).as_posix() == "iter.000000/output.extxyz":
            continue
        loaded = read(str(fpath), index=":")
        if isinstance(loaded, Atoms):
            loaded = [loaded]
        for atoms in loaded:
            if len(atoms) != 50:
                continue
            ref_e, ref_f = prep_mod.extract_reference_labels(atoms)
            if ref_e is None or ref_f is None:
                continue
            key = prep_mod.frame_dedup_key(atoms, ref_e)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            pool_n50.append(prep_mod.clean_frame(atoms, ref_e, ref_f))

    return pool_n50, val_keys


def verify_zero_leakage(
    train_frames: list[Atoms],
    val_ft_frames: list[Atoms],
    val_150_keys: set[tuple[Any, ...]],
) -> dict[str, Any]:
    """Assert zero overlap with lgps_val_150 and strict N=50 atom count."""
    prep_mod = _load_mod("prep_lgps_mod", cfg.SCRIPTS_ROOT / "01_prepare_lgps.py")
    tr_keys = {prep_mod.frame_dedup_key(a, float(a.info["REF_energy"])) for a in train_frames}
    va_keys = {prep_mod.frame_dedup_key(a, float(a.info["REF_energy"])) for a in val_ft_frames}

    assert len(tr_keys & val_150_keys) == 0, "LEAKAGE: train_ft overlaps lgps_val_150!"
    assert len(va_keys & val_150_keys) == 0, "LEAKAGE: val_ft overlaps lgps_val_150!"
    assert len(tr_keys & va_keys) == 0, "LEAKAGE: train_ft overlaps val_ft!"
    assert all(len(a) == 50 for a in train_frames + val_ft_frames), "Non-N50 frame detected!"

    return {
        "n_train": len(train_frames),
        "n_val_ft": len(val_ft_frames),
        "overlap_with_val150": 0,
        "overlap_train_valft": 0,
        "all_n50": True,
    }


def score_pool_in_mlip_ts(pool_path: Path, scores_npz: Path, batch_log: int) -> None:
    """Compute Li force disagreement sigma_Li across N=50 pool using #7 + #8 in mlip_ts."""
    worker_code = (
        "import importlib.util, numpy as np, torch\n"
        "from ase.io import read\n"
        f"spec = importlib.util.spec_from_file_location('v2m', {repr(str(cfg.SCRIPTS_ROOT / '10_eval_v2_omat.py'))})\n"
        "v2m = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2m)\n"
        "dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        f"frames = read({repr(str(pool_path))}, index=':')\n"
        "preds = {}\n"
        "for mn in ('orb_v3_omat', 'mace_omat0'):\n"
        "    calc = v2m.load_v2_calculator(mn, dev)\n"
        "    fl = []\n"
        "    for idx, f in enumerate(frames, 1):\n"
        "        aa = f.copy(); aa.calc = calc; fl.append(aa.get_forces().astype(np.float32))\n"
        f"        if idx % {batch_log} == 0 or idx == len(frames): print(f'[S3-QBC] {{mn}}: {{idx}}/{{len(frames)}}', flush=True)\n"
        "    preds[mn] = np.stack(fl, axis=0)\n"
        "    del calc; torch.cuda.empty_cache()\n"
        "li_mask = frames[0].get_atomic_numbers() == 3\n"
        "f_st = np.stack([preds['orb_v3_omat'], preds['mace_omat0']], axis=0) * 1000.0\n"
        "sig_li = np.sqrt(np.mean(np.std(f_st[:, :, li_mask, :], axis=0, ddof=0)**2, axis=(1, 2)))\n"
        f"np.savez_compressed({repr(str(scores_npz))}, sigma_li=sig_li)\n"
    )
    cfg.run_in_env("mlip_ts", ["-c", worker_code], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 pure N=50 Li-QBC split & leakage audit.")
    parser.add_argument("--smoke", action="store_true", help="Zero-GPU pool scan + leakage audit only.")
    parser.add_argument("--n-select", type=int, default=150)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--batch-log", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg.ensure_s3_dirs()
    t0 = time.perf_counter()
    pool_n50, val_150_keys = build_n50_candidate_pool()
    print(f"[S3-POOL] N=50 pool={len(pool_n50)} (excluded {len(val_150_keys)} val_150 keys)")

    rng = np.random.default_rng(args.seed)
    n_sel = min(args.n_select, len(pool_n50))
    n_train = int(round(n_sel * args.train_frac))

    rand_idx = rng.choice(len(pool_n50), size=n_sel, replace=False)
    rand_perm = rng.permutation(rand_idx)
    rand_tr = attach_dual_labels([pool_n50[int(i)] for i in rand_perm[:n_train]])
    rand_va = attach_dual_labels([pool_n50[int(i)] for i in rand_perm[n_train:]])
    rand_audit = verify_zero_leakage(rand_tr, rand_va, val_150_keys)

    if args.smoke:
        audit = {"mode": "smoke", "pool_n50": len(pool_n50), "random_n50": rand_audit}
        out_audit = cfg.S3_DATA_DIR / "leakage_audit_smoke.json"
        out_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[S3-SMOKE-OK] Zero-leakage verified in {time.perf_counter()-t0:.1f}s -> {out_audit}")
        return

    pool_cache = cfg.S3_DATA_DIR / "pool_n50_cache.extxyz"
    scores_npz = cfg.S3_DATA_DIR / "pool_n50_scores.npz"
    write(str(pool_cache), pool_n50, format="extxyz")

    if not scores_npz.exists():
        score_pool_in_mlip_ts(pool_cache, scores_npz, args.batch_log)

    sigma_li = np.load(scores_npz)["sigma_li"]
    qbc_idx = np.argsort(sigma_li)[::-1][:n_sel]
    qbc_perm = rng.permutation(qbc_idx)
    qbc_tr = attach_dual_labels([pool_n50[int(i)] for i in qbc_perm[:n_train]])
    qbc_va = attach_dual_labels([pool_n50[int(i)] for i in qbc_perm[n_train:]])
    qbc_audit = verify_zero_leakage(qbc_tr, qbc_va, val_150_keys)

    write(str(cfg.S3_DATA_DIR / "train_liqbc_n50.extxyz"), qbc_tr, format="extxyz")
    write(str(cfg.S3_DATA_DIR / "val_liqbc_n50.extxyz"), qbc_va, format="extxyz")
    write(str(cfg.S3_DATA_DIR / "train_random_n50.extxyz"), rand_tr, format="extxyz")
    write(str(cfg.S3_DATA_DIR / "val_random_n50.extxyz"), rand_va, format="extxyz")

    audit = {
        "mode": "full",
        "pool_n50": len(pool_n50),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "mean_sigma_li_liqbc": round(float(np.mean(sigma_li[qbc_idx])), 2),
        "mean_sigma_li_random": round(float(np.mean(sigma_li[rand_idx])), 2),
        "liqbc_n50": qbc_audit,
        "random_n50": rand_audit,
    }
    audit_path = cfg.S3_DATA_DIR / "leakage_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[S3-SPLIT-OK] liqbc sig_Li={audit['mean_sigma_li_liqbc']} vs random={audit['mean_sigma_li_random']} "
        f"meV/A | dual_labels=OK | zero_leakage=PASS -> {audit_path}"
    )


if __name__ == "__main__":
    main()
