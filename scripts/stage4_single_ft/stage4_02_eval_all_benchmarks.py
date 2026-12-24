#!/usr/bin/env python3
"""Stage 4 (Day 2): Unified single-model evaluation across all 4 ground-truth benchmarks.

Evaluates one specified model/checkpoint on:
  - lgps_50 (75 frames) & lgps_400 (75 frames)        [from lgps_val_150.extxyz]
  - lisips_50 (75 frames) & lisips_400 (75 frames)    [from lisips_val_150.extxyz]
  - lpscl_36 (36 stoichiometric Li6PS5Cl) &
    lpscl_rich_164 (164 Li-rich frames)               [from soap_selected_200_test.xyz]
  - llzo_200 (200 frames)                             [from soap_test_200.xyz]

Metrics per subset (on Li force components, in meV/A):
  - RMSE_meV_A
  - ref_RMS_meV_A
  - relative_RMS_pct
  - P99_meV_A (99th percentile of Li per-atom force vector error norm)

If a model fails on any benchmark (e.g. ValueError: Z is not in list), the exact exception type
and message are recorded verbatim and evaluation continues on the remaining benchmarks.
Outputs CSV, JSON, and Markdown tables to <out-dir>/<tag>/.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_ref_forces(frame: Atoms) -> np.ndarray:
    if "REF_forces" in frame.arrays:
        return np.asarray(frame.arrays["REF_forces"], dtype=np.float64)
    if "forces" in frame.arrays:
        return np.asarray(frame.arrays["forces"], dtype=np.float64)
    if frame.calc is not None:
        return np.asarray(frame.get_forces(), dtype=np.float64)
    raise KeyError("Frame lacks REF_forces / forces array and attached calculator.")


def read_frames(path: Path) -> list[Atoms]:
    raw = read(str(path), index=":")
    return [raw] if isinstance(raw, Atoms) else list(raw)


def label_lgps(frame: Atoms) -> str:
    return f"lgps_{len(frame)}"


def label_lisips(frame: Atoms) -> str:
    return f"lisips_{len(frame)}"


def label_lpscl(frame: Atoms) -> str:
    zs = frame.get_atomic_numbers()
    n_li = int((zs == 3).sum())
    n_p = int((zs == 15).sum())
    n_s = int((zs == 16).sum())
    n_cl = int((zs == 17).sum())
    is_stoich = (n_p > 0) and (n_li == 6 * n_p) and (n_s == 5 * n_p) and (n_cl == n_p) and (len(zs) == 13 * n_p)
    return "lpscl_36" if is_stoich else "lpscl_rich_164"


def label_llzo(_frame: Atoms) -> str:
    return "llzo_200"


def load_calculator(model_type: str, ckpt: Path | None, device: str) -> Any:
    if model_type == "orb_v3_omat_zs":
        from orb_models.forcefield import pretrained
        try:
            from orb_models.forcefield.calculator import ORBCalculator
        except ImportError:
            from orb_models.forcefield.inference.calculator import ORBCalculator
        ret = pretrained.orb_v3_conservative_inf_omat(device=device, precision="float32-high")
        orbff = ret[0] if isinstance(ret, tuple) else ret
        return ORBCalculator(orbff, device=device)

    if model_type in ("mace_omat0_zs", "mace_mpa0_zs"):
        from mace.calculators import mace_mp
        tag = "medium-omat-0" if model_type == "mace_omat0_zs" else "medium-mpa-0"
        return mace_mp(model=tag, dispersion=False, default_dtype="float32", device=device)

    if model_type in ("mace_omat0_ft", "mace_mpa0_ft", "mace_ckpt"):
        if ckpt is None:
            raise ValueError(f"--ckpt is required for model_type={model_type}")
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=str(ckpt), default_dtype="float32", device=device)

    if model_type == "sevenn_l3i5_zs":
        from sevenn.calculator import SevenNetCalculator
        return SevenNetCalculator(model="7net-l3i5", device=device)

    if model_type == "sevenn_ompa_ft":
        if ckpt is None:
            raise ValueError("--ckpt is required for model_type=sevenn_ompa_ft")
        import torch
        from sevenn.calculator import SevenNetCalculator
        calc = SevenNetCalculator(model="7net-l3i5", device=device)
        calc.model.load_state_dict(torch.load(str(ckpt), map_location=device))
        calc.model.eval()
        return calc

    if model_type == "mattersim_5m_zs":
        from mattersim.forcefield import MatterSimCalculator
        return MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth", device=device)

    if model_type == "mattersim_5m_ft":
        if ckpt is None:
            raise ValueError("--ckpt is required for model_type=mattersim_5m_ft")
        from mattersim.forcefield import MatterSimCalculator
        return MatterSimCalculator(load_path=str(ckpt), device=device)

    if model_type == "pet_omat_s":
        # Requires upet installed in the target environment.
        from upet.calculator import UPETCalculator
        if ckpt is not None:
            return UPETCalculator(checkpoint_path=str(ckpt), device=device)
        return UPETCalculator(model="pet-omat-s", version="1.0.0", device=device)

    raise ValueError(f"Unsupported --model-type: {model_type}")


def inspect_mace_z_table(ckpt: Path | None) -> dict[str, Any] | None:
    if ckpt is None or not ckpt.exists() or ckpt.suffix not in (".model", ".pt", ".pth"):
        return None
    import torch
    obj = torch.load(str(ckpt), map_location="cpu")
    zs: list[int] = []
    if hasattr(obj, "atomic_numbers"):
        raw = obj.atomic_numbers
        zs = [int(x) for x in (raw.tolist() if hasattr(raw, "tolist") else raw)]
    elif hasattr(obj, "z_table") and hasattr(obj.z_table, "zs"):
        zs = [int(x) for x in obj.z_table.zs]
    if not zs:
        return None
    return {
        "n_elements": len(zs),
        "has_Si_14": 14 in zs,
        "has_Cl_17": 17 in zs,
        "has_La_57": 57 in zs,
        "atomic_numbers": zs,
    }


def compute_subset_rows(
    tag: str,
    model_type: str,
    dataset: str,
    expected_subsets: list[str],
    labels: list[str],
    z_list: list[np.ndarray],
    ref_list: list[np.ndarray],
    pred_list: list[np.ndarray],
    ckpt_sha_prefix: str,
) -> list[dict[str, Any]]:
    sizes = [len(z) for z in z_list]
    z_all = np.concatenate(z_list, axis=0)
    ref_all = np.concatenate(ref_list, axis=0)
    pred_all = np.concatenate(pred_list, axis=0)
    frame_lbl_atom = np.repeat(labels, sizes)
    li_mask = z_all == 3
    ref_li = ref_all[li_mask]
    pred_li = pred_all[li_mask]
    lbl_li = frame_lbl_atom[li_mask]

    ordered = list(expected_subsets)
    for found in sorted(set(labels)):
        if found not in ordered:
            ordered.append(found)

    rows: list[dict[str, Any]] = []
    for subset in ordered:
        mask = lbl_li == subset
        n_frames = labels.count(subset)
        if not mask.any():
            continue
        diff_mev = (pred_li[mask] - ref_li[mask]) * 1000.0
        ref_mev = ref_li[mask] * 1000.0
        rmse = float(np.sqrt(np.mean(diff_mev ** 2)))
        ref_rms = float(np.sqrt(np.mean(ref_mev ** 2)))
        rel_pct = 100.0 * rmse / ref_rms if ref_rms > 0 else float("nan")
        p99 = float(np.percentile(np.linalg.norm(diff_mev, axis=-1), 99.0))
        rows.append(
            {
                "dataset": dataset,
                "subset": subset,
                "frames": n_frames,
                "model": tag,
                "model_type": model_type,
                "Li_atoms": int(mask.sum()),
                "RMSE_meV_A": round(rmse, 4),
                "ref_RMS_meV_A": round(ref_rms, 4),
                "relative_RMS_pct": round(rel_pct, 4),
                "P99_meV_A": round(p99, 4),
                "ckpt_sha256_prefix": ckpt_sha_prefix,
                "status": "OK",
                "error": "",
            }
        )
    return rows


def eval_benchmark(
    calc: Any,
    tag: str,
    model_type: str,
    dataset: str,
    ds_path: Path,
    label_fn: Any,
    expected_subsets: list[str],
    ckpt_sha_prefix: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    if not ds_path.exists():
        meta = {"dataset": dataset, "path": str(ds_path), "status": "MISSING_FILE", "error": f"File not found: {ds_path}"}
        rows = [
            {
                "dataset": dataset,
                "subset": s,
                "frames": 0,
                "model": tag,
                "model_type": model_type,
                "Li_atoms": 0,
                "RMSE_meV_A": "",
                "ref_RMS_meV_A": "",
                "relative_RMS_pct": "",
                "P99_meV_A": "",
                "ckpt_sha256_prefix": ckpt_sha_prefix,
                "status": "MISSING_FILE",
                "error": meta["error"],
            }
            for s in expected_subsets
        ]
        return rows, meta

    frames = read_frames(ds_path)
    labels: list[str] = []
    z_list: list[np.ndarray] = []
    ref_list: list[np.ndarray] = []
    pred_list: list[np.ndarray] = []
    try:
        for fr in frames:
            rf = extract_ref_forces(fr)
            aa = fr.copy()
            aa.calc = calc
            pf = np.asarray(aa.get_forces(), dtype=np.float64)
            labels.append(label_fn(fr))
            z_list.append(fr.get_atomic_numbers().astype(np.int32))
            ref_list.append(rf)
            pred_list.append(pf)
        rows = compute_subset_rows(tag, model_type, dataset, expected_subsets, labels, z_list, ref_list, pred_list, ckpt_sha_prefix)
        elapsed = round(time.perf_counter() - t0, 2)
        meta = {"dataset": dataset, "path": str(ds_path), "frames": len(frames), "status": "OK", "elapsed_sec": elapsed, "error": ""}
        summary_str = ", ".join(f"{r['subset']}={r['RMSE_meV_A']}" for r in rows)
        print(f"[S4-EVAL] {tag} | {dataset:<6} | OK ({elapsed}s) | {summary_str} meV/A", flush=True)
        return rows, meta
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        elapsed = round(time.perf_counter() - t0, 2)
        meta = {"dataset": dataset, "path": str(ds_path), "frames": len(frames), "status": "FAILED", "elapsed_sec": elapsed, "error": err}
        rows = [
            {
                "dataset": dataset,
                "subset": s,
                "frames": len(frames),
                "model": tag,
                "model_type": model_type,
                "Li_atoms": 0,
                "RMSE_meV_A": "",
                "ref_RMS_meV_A": "",
                "relative_RMS_pct": "",
                "P99_meV_A": "",
                "ckpt_sha256_prefix": ckpt_sha_prefix,
                "status": "FAILED",
                "error": err,
            }
            for s in expected_subsets
        ]
        print(f"[S4-EVAL] {tag} | {dataset:<6} | FAILED ({elapsed}s) | {err}", flush=True)
        return rows, meta


def write_outputs(out_dir: Path, payload: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "dataset",
        "subset",
        "frames",
        "model",
        "model_type",
        "Li_atoms",
        "RMSE_meV_A",
        "ref_RMS_meV_A",
        "relative_RMS_pct",
        "P99_meV_A",
        "ckpt_sha256_prefix",
        "status",
        "error",
    ]
    with (out_dir / "eval_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"# Stage 4 Unified Benchmark Evaluation: `{payload['tag']}`",
        "",
        f"- Model type: `{payload['model_type']}`",
        f"- Checkpoint: `{payload.get('checkpoint') or 'pretrained/zero-shot'}`",
        f"- SHA256: `{payload.get('ckpt_sha256') or ''}`",
        f"- Device: `{payload['device']}`",
        "",
        "| Benchmark | Subset | Frames | Li Atoms | RMSE (meV/A) | ref_RMS (meV/A) | Rel (%) | P99 (meV/A) | Status | Error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        err_short = str(r["error"]).replace("\n", " ").replace("|", "/")[:160]
        lines.append(
            f"| {r['dataset']} | {r['subset']} | {r['frames']} | {r['Li_atoms']} | "
            f"{r['RMSE_meV_A']} | {r['ref_RMS_meV_A']} | {r['relative_RMS_pct']} | "
            f"{r['P99_meV_A']} | {r['status']} | {err_short} |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "eval_report.md").write_text(md, encoding="utf-8")
    print(f"[S4-EVAL] Saved CSV/JSON/MD -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 unified 4-benchmark evaluation for a single model.")
    parser.add_argument(
        "--model-type",
        required=True,
        choices=(
            "orb_v3_omat_zs",
            "mace_omat0_zs",
            "mace_omat0_ft",
            "mace_ckpt",
            "mace_mpa0_zs",
            "mace_mpa0_ft",
            "sevenn_l3i5_zs",
            "sevenn_ompa_ft",
            "mattersim_5m_zs",
            "mattersim_5m_ft",
            "pet_omat_s",
        ),
    )
    parser.add_argument("--tag", required=True, help="Output label for this model run (e.g. s4_baseline_fullz).")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to fine-tuned checkpoint if required.")
    parser.add_argument("--project-root", type=Path, default=Path.home() / "dmy")
    parser.add_argument("--lgps", type=Path, default=None)
    parser.add_argument("--lisips", type=Path, default=None)
    parser.add_argument("--lpscl", type=Path, default=None)
    parser.add_argument("--llzo", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "out_stage4_eval")
    args = parser.parse_args()

    project_root = args.project_root.expanduser().resolve()
    ckpt = args.ckpt.expanduser().resolve() if args.ckpt is not None else None
    ckpt_sha = sha256_file(ckpt) if (ckpt is not None and ckpt.exists()) else ""
    ckpt_sha_prefix = ckpt_sha[:16]

    lgps_path = (args.lgps or (project_root / "data/processed/lgps_val_150.extxyz")).expanduser().resolve()
    lisips_path = (args.lisips or (Path(__file__).resolve().parent.parent / "helium/lisips_val_150.extxyz")).expanduser().resolve()
    lpscl_path = (args.lpscl or (project_root / "data/raw/FIRE_LPSCl/Li-Li6PS5Cl/soap_selected_200_test.xyz")).expanduser().resolve()
    llzo_path = (args.llzo or (project_root / "data/raw/FIRE_LLZO/LLZO/soap_test_200.xyz")).expanduser().resolve()

    benchmarks = [
        ("lgps", lgps_path, label_lgps, ["lgps_50", "lgps_400"]),
        ("lisips", lisips_path, label_lisips, ["lisips_50", "lisips_400"]),
        ("lpscl", lpscl_path, label_lpscl, ["lpscl_36", "lpscl_rich_164"]),
        ("llzo", llzo_path, label_llzo, ["llzo_200"]),
    ]

    z_info = inspect_mace_z_table(ckpt) if args.model_type in ("mace_omat0_ft", "mace_mpa0_ft", "mace_ckpt") else None
    all_rows: list[dict[str, Any]] = []
    bench_meta: list[dict[str, Any]] = []

    calc = load_calculator(args.model_type, ckpt, args.device)
    try:
        for ds_name, ds_path, lbl_fn, expected_subsets in benchmarks:
            rows, meta = eval_benchmark(calc, args.tag, args.model_type, ds_name, ds_path, lbl_fn, expected_subsets, ckpt_sha_prefix)
            all_rows.extend(rows)
            bench_meta.append(meta)
    finally:
        del calc
        gc.collect()
        if args.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()

    payload = {
        "tag": args.tag,
        "model_type": args.model_type,
        "checkpoint": str(ckpt) if ckpt is not None else "",
        "ckpt_sha256": ckpt_sha,
        "device": args.device,
        "mace_z_table": z_info,
        "benchmarks": bench_meta,
        "rows": all_rows,
    }
    write_outputs(args.out_dir.expanduser().resolve() / args.tag, payload, all_rows)


if __name__ == "__main__":
    main()
