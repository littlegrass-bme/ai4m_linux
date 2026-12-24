#!/usr/bin/env python3
"""Recheck 01: SevenNet paired 7net-l3i5 evaluation & MACE z_table/Cl support check.

Runs strictly offline using existing weights and datasets under --project-root (default ~/dmy).
All outputs are written to <script_dir>/out_recheck_01 without modifying any upstream file.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase import Atoms
from ase.io import read

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
torch.set_default_dtype(torch.float32)

STOICH_LPSCL = Counter({3: 24, 15: 4, 16: 20, 17: 4})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_ref_forces(frame: Atoms) -> np.ndarray:
    if "REF_forces" in frame.arrays:
        return np.asarray(frame.arrays["REF_forces"], dtype=np.float64)
    if "forces" in frame.arrays:
        return np.asarray(frame.arrays["forces"], dtype=np.float64)
    if frame.calc is not None and "forces" in frame.calc.results:
        return np.asarray(frame.calc.results["forces"], dtype=np.float64)
    raise KeyError("Frame has no REF_forces / forces array or calculator forces")


def load_dataset(path: Path, ds_name: str) -> tuple[list[Atoms], list[str], list[np.ndarray], list[np.ndarray]]:
    raw = read(str(path), index=":")
    if isinstance(raw, Atoms):
        raw = [raw]
    frames, labels, z_list, ref_f_list = [], [], [], []
    for at in raw:
        z = at.get_atomic_numbers().astype(np.int32)
        rf = get_ref_forces(at)
        if ds_name == "lgps":
            label = f"LGPS_{len(at)}"
        elif ds_name == "lpscl":
            label = "Li6PS5Cl" if Counter(z.tolist()) == STOICH_LPSCL else "Li_rich"
        else:
            label = ds_name
        frames.append(at)
        labels.append(label)
        z_list.append(z)
        ref_f_list.append(rf)
    return frames, labels, z_list, ref_f_list


def compute_subset_rows(
    ds_name: str,
    model_tag: str,
    labels: list[str],
    z_list: list[np.ndarray],
    ref_f_list: list[np.ndarray],
    pred_f_list: list[np.ndarray],
) -> list[dict[str, Any]]:
    sizes = [len(z) for z in z_list]
    z_all = np.concatenate(z_list, axis=0)
    ref_all = np.concatenate(ref_f_list, axis=0)
    pred_all = np.concatenate(pred_f_list, axis=0)
    frame_labels_atom = np.repeat(labels, sizes)
    li_mask = z_all == 3
    ref_li = ref_all[li_mask]
    pred_li = pred_all[li_mask]
    names_li = frame_labels_atom[li_mask]

    rows: list[dict[str, Any]] = []
    for group in ["all"] + sorted(set(labels)):
        mask = np.ones(len(names_li), dtype=bool) if group == "all" else (names_li == group)
        diff = (pred_li[mask] - ref_li[mask]) * 1000.0
        ref_mev = ref_li[mask] * 1000.0
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        ref_rms = float(np.sqrt(np.mean(ref_mev ** 2)))
        rel_pct = 100.0 * rmse / ref_rms if ref_rms > 0 else float("nan")
        n_frames = len(labels) if group == "all" else labels.count(group)
        rows.append(
            {
                "dataset": ds_name,
                "subset": group,
                "frames": n_frames,
                "model": model_tag,
                "Li_components": int(mask.sum()) * 3,
                "Li_atoms": int(mask.sum()),
                "RMSE_meV_A": round(rmse, 4),
                "ref_RMS_meV_A": round(ref_rms, 4),
                "relative_RMS_pct": round(rel_pct, 4),
                "status": "OK",
            }
        )
    return rows


def load_existing_npz_rows(npz_path: Path, ds_name: str, model_tag: str, labels: list[str], z_list: list[np.ndarray]) -> list[dict[str, Any]]:
    if not npz_path.exists():
        return []
    a = np.load(npz_path, allow_pickle=False)
    sizes = [len(z) for z in z_list]
    if not np.array_equal(a["frame_lengths"], sizes):
        return [{"dataset": ds_name, "subset": "all", "frames": len(labels), "model": model_tag, "status": f"LENGTH_MISMATCH({npz_path})"}]
    z_all = a["atomic_numbers"]
    frame_labels_atom = np.repeat(labels, sizes)
    names_li = frame_labels_atom[z_all == 3]
    ref_li = a["ref_forces_li"].astype(np.float64)
    pred_li = a["pred_forces_li"].astype(np.float64)
    rows: list[dict[str, Any]] = []
    for group in ["all"] + sorted(set(labels)):
        mask = np.ones(len(names_li), dtype=bool) if group == "all" else (names_li == group)
        diff = (pred_li[mask] - ref_li[mask]) * 1000.0
        ref_mev = ref_li[mask] * 1000.0
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        ref_rms = float(np.sqrt(np.mean(ref_mev ** 2)))
        rel_pct = 100.0 * rmse / ref_rms if ref_rms > 0 else float("nan")
        n_frames = len(labels) if group == "all" else labels.count(group)
        rows.append(
            {
                "dataset": ds_name,
                "subset": group,
                "frames": n_frames,
                "model": model_tag,
                "Li_components": int(mask.sum()) * 3,
                "Li_atoms": int(mask.sum()),
                "RMSE_meV_A": round(rmse, 4),
                "ref_RMS_meV_A": round(ref_rms, 4),
                "relative_RMS_pct": round(rel_pct, 4),
                "status": f"EXISTING_NPZ({npz_path})",
            }
        )
    return rows


def resolve_sevennet_base_path() -> Path | None:
    import sevenn.util as sutil

    if hasattr(sutil, "pretrained_name_to_path"):
        p = sutil.pretrained_name_to_path("7net-l3i5")
        if p:
            return Path(p)
    return None


def run_sevennet_paired(
    project_root: Path,
    device: str,
    datasets: dict[str, tuple[list[Atoms], list[str], list[np.ndarray], list[np.ndarray]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from sevenn.calculator import SevenNetCalculator

    ft_ckpt = project_root / "models" / "stage3_ft" / "sevenn_ompa" / "sevenn_ompa_ft.pt"
    if not ft_ckpt.exists():
        raise FileNotFoundError(f"Missing SevenNet FT checkpoint: {ft_ckpt}")

    base_path = resolve_sevennet_base_path()
    info: dict[str, Any] = {
        "model_arg": "7net-l3i5",
        "device": device,
        "base_checkpoint_path": str(base_path) if base_path else "unresolved_by_pretrained_name_to_path",
        "base_checkpoint_sha256": sha256_file(base_path) if (base_path and base_path.exists()) else None,
        "ft_checkpoint_path": str(ft_ckpt),
        "ft_checkpoint_sha256": sha256_file(ft_ckpt),
        "load_timings_sec": {},
    }
    rows: list[dict[str, Any]] = []

    def _infer(calc: object, frames: list[Atoms]) -> list[np.ndarray]:
        preds = []
        for frame in frames:
            aa = frame.copy()
            aa.calc = calc
            preds.append(np.asarray(aa.get_forces(), dtype=np.float64))
        return preds

    # Zero-shot 7net-l3i5
    t0 = time.perf_counter()
    calc_zs = SevenNetCalculator(model="7net-l3i5", device=device)
    info["load_timings_sec"]["zs_load"] = round(time.perf_counter() - t0, 2)
    for ds_name, (frames, labels, z_list, ref_f_list) in datasets.items():
        t1 = time.perf_counter()
        preds = _infer(calc_zs, frames)
        info["load_timings_sec"][f"zs_{ds_name}"] = round(time.perf_counter() - t1, 2)
        rows.extend(compute_subset_rows(ds_name, "sevenn_7net-l3i5_zs_recheck", labels, z_list, ref_f_list, preds))
    del calc_zs
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Fine-tuned weights loaded onto the exact same 7net-l3i5 architecture
    t0 = time.perf_counter()
    calc_ft = SevenNetCalculator(model="7net-l3i5", device=device)
    state_dict = torch.load(str(ft_ckpt), map_location=device)
    calc_ft.model.load_state_dict(state_dict)
    calc_ft.model.eval()
    info["load_timings_sec"]["ft_load"] = round(time.perf_counter() - t0, 2)
    for ds_name, (frames, labels, z_list, ref_f_list) in datasets.items():
        t1 = time.perf_counter()
        preds = _infer(calc_ft, frames)
        info["load_timings_sec"][f"ft_{ds_name}"] = round(time.perf_counter() - t1, 2)
        rows.extend(compute_subset_rows(ds_name, "sevenn_ompa_ft_recheck", labels, z_list, ref_f_list, preds))
    del calc_ft
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Reference comparison against existing npz records
    for ds_name, (_, labels, z_list, _) in datasets.items():
        for tag, npz_rel in [
            ("orig_s3_sevenn_zs", f"runs/stage3_ft/offline_eval/{ds_name}/pred_sevenn_ompa_zs.npz"),
            ("orig_s3_sevenn_ft", f"runs/stage3_ft/offline_eval/{ds_name}/pred_sevenn_ompa_ft.npz"),
            ("orig_v2_sevenn", f"runs/v2_eval/{ds_name}/pred_sevenn_ompa.npz"),
        ]:
            rows.extend(load_existing_npz_rows(project_root / npz_rel, ds_name, tag, labels, z_list))

    return info, rows


def inspect_mace_elements(ckpt_path: Path) -> dict[str, Any]:
    model_obj = torch.load(str(ckpt_path), map_location="cpu")
    atomic_numbers = None
    z_table_zs = None
    if hasattr(model_obj, "atomic_numbers"):
        raw_an = model_obj.atomic_numbers
        atomic_numbers = [int(x) for x in raw_an.tolist()] if hasattr(raw_an, "tolist") else [int(x) for x in raw_an]
    if hasattr(model_obj, "z_table") and hasattr(model_obj.z_table, "zs"):
        z_table_zs = [int(x) for x in model_obj.z_table.zs]
    zs = atomic_numbers if atomic_numbers is not None else (z_table_zs or [])
    return {
        "atomic_numbers": atomic_numbers,
        "z_table_zs": z_table_zs,
        "supports_cl_17": 17 in zs,
        "supports_la_57": 57 in zs,
        "n_elements": len(zs),
    }


def run_mace_lpscl_check(
    project_root: Path,
    device: str,
    lpscl_data: tuple[list[Atoms], list[str], list[np.ndarray], list[np.ndarray]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    train_summary_path = project_root / "models" / "stage3_ft" / "train_summary.json"
    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8")) if train_summary_path.exists() else {}

    defaults = {
        "mace_omat0": project_root / "models" / "stage3_ft" / "mace_omat0" / "models" / "ft_mace_omat0.model",
        "mace_mpa0": project_root / "models" / "stage3_ft" / "mace_mpa0" / "models" / "ft_mace_mpa0.model",
        "mace_omat0_rand": project_root / "models" / "stage3_ft" / "mace_omat0_rand" / "models" / "ft_mace_omat0_rand.model",
    }

    frames, labels, z_list, ref_f_list = lpscl_data
    subsets_idx = {
        "Li6PS5Cl": [i for i, lbl in enumerate(labels) if lbl == "Li6PS5Cl"],
        "Li_rich": [i for i, lbl in enumerate(labels) if lbl == "Li_rich"],
    }

    results: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for model_name, default_ckpt in defaults.items():
        ckpt_str = train_summary.get(model_name, {}).get("checkpoint", str(default_ckpt))
        ckpt_path = Path(ckpt_str)
        entry: dict[str, Any] = {
            "checkpoint_path": str(ckpt_path),
            "exists": ckpt_path.exists(),
        }
        if not ckpt_path.exists():
            entry["status"] = "MISSING_CHECKPOINT"
            results[model_name] = entry
            rows.append({"dataset": "lpscl", "subset": "all", "frames": 0, "model": f"{model_name}_ft_recheck", "status": "MISSING_CHECKPOINT"})
            continue

        entry["checkpoint_sha256"] = sha256_file(ckpt_path)
        elem_info = inspect_mace_elements(ckpt_path)
        entry.update(elem_info)
        entry["subsets"] = {}

        try:
            from mace.calculators import MACECalculator

            calc = MACECalculator(model_paths=str(ckpt_path), default_dtype="float32", device=device)
        except Exception as exc:
            err_info = {"status": "LOAD_FAILED", "error_type": type(exc).__name__, "error_message": str(exc)}
            entry["load_error"] = err_info
            results[model_name] = entry
            rows.append(
                {
                    "dataset": "lpscl",
                    "subset": "all",
                    "frames": len(frames),
                    "model": f"{model_name}_ft_recheck",
                    "status": f"{err_info['error_type']}: {err_info['error_message']}",
                }
            )
            continue

        for sub_name, idxs in subsets_idx.items():
            sub_frames = [frames[i] for i in idxs]
            sub_labels = [labels[i] for i in idxs]
            sub_z = [z_list[i] for i in idxs]
            sub_ref = [ref_f_list[i] for i in idxs]
            preds = []
            try:
                for fr in sub_frames:
                    aa = fr.copy()
                    aa.calc = calc
                    preds.append(np.asarray(aa.get_forces(), dtype=np.float64))
                sub_rows = compute_subset_rows("lpscl", f"{model_name}_ft_recheck", sub_labels, sub_z, sub_ref, preds)
                # Keep only the exact subset row (not duplicate "all")
                exact_row = [r for r in sub_rows if r["subset"] == sub_name][0]
                rows.append(exact_row)
                entry["subsets"][sub_name] = {"status": "OK", **exact_row}
            except Exception as exc:
                err_type = type(exc).__name__
                err_msg = str(exc)
                entry["subsets"][sub_name] = {
                    "status": "FAILED",
                    "error_type": err_type,
                    "error_message": err_msg,
                    "supported_atomic_numbers": elem_info["atomic_numbers"],
                    "supports_cl_17": elem_info["supports_cl_17"],
                }
                rows.append(
                    {
                        "dataset": "lpscl",
                        "subset": sub_name,
                        "frames": len(sub_frames),
                        "model": f"{model_name}_ft_recheck",
                        "status": f"{err_type}: {err_msg}",
                    }
                )

        del calc
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        results[model_name] = entry

    # Existing zero-shot MACE records for comparison
    for tag, npz_rel in [
        ("orig_s3_mace_omat0_zs", "runs/stage3_ft/offline_eval/lpscl/pred_mace_omat0_zs.npz"),
        ("orig_s3_mace_mpa0_zs", "runs/stage3_ft/offline_eval/lpscl/pred_mace_mpa0_zs.npz"),
        ("orig_v2_mace_omat0", "runs/v2_eval/lpscl/pred_mace_omat0.npz"),
    ]:
        rows.extend(load_existing_npz_rows(project_root / npz_rel, "lpscl", tag, labels, z_list))

    return results, rows


def format_markdown_report(sevenn_info: dict[str, Any], mace_info: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Recheck 01: SevenNet Paired & MACE Cl Support Report",
        "",
        "## SevenNet (7net-l3i5) Weights & Hashes",
        f"- Model arg: `{sevenn_info['model_arg']}`",
        f"- Device: `{sevenn_info['device']}`",
        f"- Base checkpoint path: `{sevenn_info['base_checkpoint_path']}`",
        f"- Base checkpoint SHA-256: `{sevenn_info['base_checkpoint_sha256']}`",
        f"- FT checkpoint path: `{sevenn_info['ft_checkpoint_path']}`",
        f"- FT checkpoint SHA-256: `{sevenn_info['ft_checkpoint_sha256']}`",
        "",
        "## MACE Element Table & Cl (Z=17) Support",
        "| Model | Checkpoint SHA-256 (prefix) | N_elem | Supports Cl (17) | Supports La (57) | Atomic Numbers |",
        "|---|---|---:|---|---|---|",
    ]
    for m_name, d in mace_info.items():
        sha = (d.get("checkpoint_sha256") or "MISSING")[:16]
        lines.append(
            f"| {m_name} | `{sha}` | {d.get('n_elements', '-')} | {d.get('supports_cl_17', '-')} | "
            f"{d.get('supports_la_57', '-')} | `{d.get('atomic_numbers', d.get('z_table_zs'))}` |"
        )
    lines += [
        "",
        "## Force Evaluation Summary (Li component RMSE, meV/A)",
        "| Dataset | Subset | Frames | Model | RMSE (meV/A) | ref_RMS (meV/A) | Rel (%) | Status |",
        "|---|---|---:|---|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.get('dataset','')} | {r.get('subset','')} | {r.get('frames','')} | {r.get('model','')} | "
            f"{r.get('RMSE_meV_A','-')} | {r.get('ref_RMS_meV_A','-')} | {r.get('relative_RMS_pct','-')} | {r.get('status','')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Recheck 01: SevenNet paired eval & MACE Cl check.")
    parser.add_argument("--project-root", type=Path, default=Path.home() / "dmy")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    project_root = args.project_root.expanduser().resolve()
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    out_dir = Path(__file__).resolve().parent / "out_recheck_01"
    out_dir.mkdir(parents=True, exist_ok=True)

    lgps_path = project_root / "data" / "processed" / "lgps_val_150.extxyz"
    lpscl_path = project_root / "data" / "raw" / "FIRE_LPSCl" / "Li-Li6PS5Cl" / "soap_selected_200_test.xyz"

    datasets = {
        "lgps": load_dataset(lgps_path, "lgps"),
        "lpscl": load_dataset(lpscl_path, "lpscl"),
    }

    sevenn_info, sevenn_rows = run_sevennet_paired(project_root, device, datasets)
    mace_info, mace_rows = run_mace_lpscl_check(project_root, device, datasets["lpscl"])

    all_rows = sevenn_rows + mace_rows
    summary = {
        "project_root": str(project_root),
        "device": device,
        "datasets": {
            "lgps": {"path": str(lgps_path), "counts": dict(Counter(datasets["lgps"][1]))},
            "lpscl": {"path": str(lpscl_path), "counts": dict(Counter(datasets["lpscl"][1]))},
        },
        "sevennet_paired": sevenn_info,
        "mace_cl_check": mace_info,
        "rows": all_rows,
    }

    (out_dir / "recheck_01_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = ["dataset", "subset", "frames", "model", "Li_components", "Li_atoms", "RMSE_meV_A", "ref_RMS_meV_A", "relative_RMS_pct", "status"]
    with (out_dir / "recheck_01_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    md_text = format_markdown_report(sevenn_info, mace_info, all_rows)
    (out_dir / "recheck_01_report.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)
    print(f"[RECHECK-01] outputs written -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
