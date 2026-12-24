#!/usr/bin/env python3
"""Recheck 03: Cross-element evaluation on Li10SiP2S12 (lisips_val_150.extxyz).

Supports --env-group mlip_ts | mattersim2 | all so environments stay strictly isolated.
Outputs written to <script_dir>/out_recheck_03. No weights downloaded, no upstream files modified.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import subprocess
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


def load_lisips_frames(path: Path) -> tuple[list[Atoms], list[str], list[np.ndarray], list[np.ndarray]]:
    raw = read(str(path), index=":")
    if isinstance(raw, Atoms):
        raw = [raw]
    frames, labels, z_list, ref_list = [], [], [], []
    for at in raw:
        z = at.get_atomic_numbers().astype(np.int32)
        rf = np.asarray(at.arrays["REF_forces"], dtype=np.float64)
        frames.append(at)
        labels.append(f"LiSiPS_{len(at)}")
        z_list.append(z)
        ref_list.append(rf)
    return frames, labels, z_list, ref_list


def compute_rows(
    model_tag: str,
    labels: list[str],
    z_list: list[np.ndarray],
    ref_list: list[np.ndarray],
    pred_list: list[np.ndarray],
    ckpt_sha256: str | None = None,
) -> list[dict[str, Any]]:
    sizes = [len(z) for z in z_list]
    z_all = np.concatenate(z_list, axis=0)
    ref_all = np.concatenate(ref_list, axis=0)
    pred_all = np.concatenate(pred_list, axis=0)
    frame_lbl_atom = np.repeat(labels, sizes)
    li_mask = z_all == 3
    ref_li = ref_all[li_mask]
    pred_li = pred_all[li_mask]
    names_li = frame_lbl_atom[li_mask]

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
                "dataset": "lisips",
                "subset": group,
                "frames": n_frames,
                "model": model_tag,
                "Li_atoms": int(mask.sum()),
                "RMSE_meV_A": round(rmse, 4),
                "ref_RMS_meV_A": round(ref_rms, 4),
                "relative_RMS_pct": round(rel_pct, 4),
                "ckpt_sha256_prefix": (ckpt_sha256 or "")[:16],
                "status": "OK",
            }
        )
    return rows


def inspect_mace_si_support(ckpt_path: Path) -> dict[str, Any]:
    import torch

    model_obj = torch.load(str(ckpt_path), map_location="cpu")
    zs = []
    if hasattr(model_obj, "atomic_numbers"):
        raw = model_obj.atomic_numbers
        zs = [int(x) for x in (raw.tolist() if hasattr(raw, "tolist") else raw)]
    elif hasattr(model_obj, "z_table") and hasattr(model_obj.z_table, "zs"):
        zs = [int(x) for x in model_obj.z_table.zs]
    return {"atomic_numbers": zs, "supports_si_14": 14 in zs, "n_elements": len(zs)}


def run_infer(calc: object, frames: list[Atoms]) -> list[np.ndarray]:
    preds = []
    for fr in frames:
        aa = fr.copy()
        aa.calc = calc
        preds.append(np.asarray(aa.get_forces(), dtype=np.float64))
    return preds


def eval_mlip_ts(project_root: Path, device: str, data: tuple[list[Atoms], list[str], list[np.ndarray], list[np.ndarray]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    torch.set_default_dtype(torch.float32)
    frames, labels, z_list, ref_list = data
    train_json = project_root / "models" / "stage3_ft" / "train_summary.json"
    train_summary = json.loads(train_json.read_text(encoding="utf-8")) if train_json.exists() else {}

    rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}

    def _cleanup(obj: object) -> None:
        del obj
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    def _run_job(tag: str, loader, ckpt_path: Path | None = None, check_mace_si: bool = False) -> None:
        t0 = time.perf_counter()
        sha = sha256_file(ckpt_path) if (ckpt_path and ckpt_path.exists()) else None
        if ckpt_path and not ckpt_path.exists():
            meta[tag] = {"status": "MISSING_CHECKPOINT", "path": str(ckpt_path)}
            rows.append({"dataset": "lisips", "subset": "all", "frames": 0, "model": tag, "status": "MISSING_CHECKPOINT"})
            return
        if check_mace_si and ckpt_path:
            si_info = inspect_mace_si_support(ckpt_path)
            meta[tag] = {"checkpoint_path": str(ckpt_path), "ckpt_sha256": sha, **si_info}
        try:
            calc = loader()
            preds = run_infer(calc, frames)
            r = compute_rows(tag, labels, z_list, ref_list, preds, ckpt_sha256=sha)
            rows.extend(r)
            meta.setdefault(tag, {})
            meta[tag].update({"status": "OK", "elapsed_sec": round(time.perf_counter() - t0, 2)})
            if ckpt_path:
                meta[tag]["checkpoint_path"] = str(ckpt_path)
                meta[tag]["ckpt_sha256"] = sha
            print(f"[LISIPS] {tag:<22} | OK ({meta[tag]['elapsed_sec']}s) | all={r[0]['RMSE_meV_A']} meV/A", flush=True)
            _cleanup(calc)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            meta.setdefault(tag, {})
            meta[tag].update({"status": "FAILED", "error": err})
            rows.append({"dataset": "lisips", "subset": "all", "frames": len(frames), "model": tag, "ckpt_sha256_prefix": (sha or "")[:16], "status": err})
            print(f"[LISIPS] {tag:<22} | FAILED | {err}", flush=True)

    # 1) ORB-v3 zero-shot
    def _load_orb():
        from orb_models.forcefield import pretrained
        try:
            from orb_models.forcefield.calculator import ORBCalculator
        except ImportError:
            from orb_models.forcefield.inference.calculator import ORBCalculator
        ret = pretrained.orb_v3_conservative_inf_omat(device=device, precision="float32-high")
        orbff = ret[0] if isinstance(ret, tuple) else ret
        return ORBCalculator(orbff, device=device)

    _run_job("orb_v3_omat_zs", _load_orb)

    # 2) SevenNet paired 7net-l3i5 ZS vs FT
    svn_ckpt = Path(train_summary.get("sevenn_ompa", {}).get("checkpoint", project_root / "models/stage3_ft/sevenn_ompa/sevenn_ompa_ft.pt"))

    def _load_svn_zs():
        from sevenn.calculator import SevenNetCalculator
        return SevenNetCalculator(model="7net-l3i5", device=device)

    def _load_svn_ft():
        from sevenn.calculator import SevenNetCalculator
        calc = SevenNetCalculator(model="7net-l3i5", device=device)
        calc.model.load_state_dict(torch.load(str(svn_ckpt), map_location=device))
        calc.model.eval()
        return calc

    _run_job("sevenn_l3i5_zs", _load_svn_zs)
    _run_job("sevenn_ompa_ft", _load_svn_ft, ckpt_path=svn_ckpt)

    # 3) MACE-OMAT-0 ZS / FT / Rand-FT
    def _load_mace_zs(tag_name: str):
        from mace.calculators import mace_mp
        return mace_mp(model=tag_name, dispersion=False, default_dtype="float32", device=device)

    def _load_mace_ft(p: Path):
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=str(p), default_dtype="float32", device=device)

    _run_job("mace_omat0_zs", lambda: _load_mace_zs("medium-omat-0"))
    for key in ("mace_omat0", "mace_omat0_rand"):
        ck = Path(train_summary.get(key, {}).get("checkpoint", project_root / f"models/stage3_ft/{key}/models/ft_{key}.model"))
        _run_job(f"{key}_ft", lambda p=ck: _load_mace_ft(p), ckpt_path=ck, check_mace_si=True)

    # 4) MACE-MPA-0 ZS / FT
    _run_job("mace_mpa0_zs", lambda: _load_mace_zs("medium-mpa-0"))
    mpa_ck = Path(train_summary.get("mace_mpa0", {}).get("checkpoint", project_root / "models/stage3_ft/mace_mpa0/models/ft_mace_mpa0.model"))
    _run_job("mace_mpa0_ft", lambda: _load_mace_ft(mpa_ck), ckpt_path=mpa_ck, check_mace_si=True)

    return rows, meta


def eval_mattersim2(project_root: Path, device: str, data: tuple[list[Atoms], list[str], list[np.ndarray], list[np.ndarray]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    frames, labels, z_list, ref_list = data
    train_json = project_root / "models" / "stage3_ft" / "train_summary.json"
    train_summary = json.loads(train_json.read_text(encoding="utf-8")) if train_json.exists() else {}
    ms_ckpt = Path(train_summary.get("mattersim_5m", {}).get("checkpoint", project_root / "models/stage3_ft/mattersim_5m/last_model.pth"))

    rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}

    for tag, ckpt in [("mattersim_5m_zs", None), ("mattersim_5m_ft", ms_ckpt)]:
        t0 = time.perf_counter()
        sha = sha256_file(ckpt) if (ckpt and ckpt.exists()) else None
        if ckpt and not ckpt.exists():
            meta[tag] = {"status": "MISSING_CHECKPOINT", "path": str(ckpt)}
            rows.append({"dataset": "lisips", "subset": "all", "frames": 0, "model": tag, "status": "MISSING_CHECKPOINT"})
            continue
        try:
            from mattersim.forcefield import MatterSimCalculator

            load_path = str(ckpt) if ckpt else "MatterSim-v1.0.0-5M.pth"
            calc = MatterSimCalculator(load_path=load_path, device=device)
            preds = run_infer(calc, frames)
            r = compute_rows(tag, labels, z_list, ref_list, preds, ckpt_sha256=sha)
            rows.extend(r)
            meta[tag] = {"status": "OK", "elapsed_sec": round(time.perf_counter() - t0, 2), "load_path": load_path, "ckpt_sha256": sha}
            print(f"[LISIPS] {tag:<22} | OK ({meta[tag]['elapsed_sec']}s) | all={r[0]['RMSE_meV_A']} meV/A", flush=True)
            del calc
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            meta[tag] = {"status": "FAILED", "error": err}
            rows.append({"dataset": "lisips", "subset": "all", "frames": len(frames), "model": tag, "ckpt_sha256_prefix": (sha or "")[:16], "status": err})
            print(f"[LISIPS] {tag:<22} | FAILED | {err}", flush=True)

    return rows, meta


def write_outputs(out_dir: Path, all_rows: list[dict[str, Any]], all_meta: dict[str, Any], project_root: Path, input_path: Path) -> None:
    payload = {
        "project_root": str(project_root),
        "input_extxyz": str(input_path),
        "models_meta": all_meta,
        "rows": all_rows,
    }
    (out_dir / "recheck_03_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = ["dataset", "subset", "frames", "model", "Li_atoms", "RMSE_meV_A", "ref_RMS_meV_A", "relative_RMS_pct", "ckpt_sha256_prefix", "status"]
    with (out_dir / "recheck_03_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    lines = [
        "# Recheck 03: Li10SiP2S12 (lisips_val_150) Cross-Element Evaluation",
        "",
        f"- Input: `{input_path}`",
        "",
        "| Subset | Frames | Model | RMSE (meV/A) | ref_RMS (meV/A) | Rel (%) | SHA256 | Status |",
        "|---|---:|---|---:|---:|---:|---|---|",
    ]
    for r in all_rows:
        lines.append(
            f"| {r.get('subset','')} | {r.get('frames','')} | {r.get('model','')} | "
            f"{r.get('RMSE_meV_A','-')} | {r.get('ref_RMS_meV_A','-')} | {r.get('relative_RMS_pct','-')} | "
            f"`{r.get('ckpt_sha256_prefix','')}` | {r.get('status','')} |"
        )
    md_text = "\n".join(lines) + "\n"
    (out_dir / "recheck_03_report.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recheck 03: Li10SiP2S12 evaluation.")
    parser.add_argument("--project-root", type=Path, default=Path.home() / "dmy")
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parent / "lisips_val_150.extxyz")
    parser.add_argument("--env-group", choices=("mlip_ts", "mattersim2", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    project_root = args.project_root.expanduser().resolve()
    input_path = args.input.expanduser().resolve()
    out_dir = Path(__file__).resolve().parent / "out_recheck_03"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.env_group == "all":
        env_pythons = {
            "mlip_ts": Path.home() / "miniforge3" / "envs" / "mlip_ts" / "bin" / "python",
            "mattersim2": Path.home() / "miniforge3" / "envs" / "mattersim2" / "bin" / "python",
        }
        all_rows: list[dict[str, Any]] = []
        all_meta: dict[str, Any] = {}
        for grp, py_exe in env_pythons.items():
            env = os.environ.copy()
            env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            if grp == "mattersim2":
                env.pop("PYTHONNOUSERSITE", None)
            else:
                env["PYTHONNOUSERSITE"] = "1"
            cmd = [
                str(py_exe),
                str(Path(__file__).resolve()),
                "--project-root", str(project_root),
                "--input", str(input_path),
                "--env-group", grp,
                "--device", args.device,
            ]
            subprocess.run(cmd, env=env, check=True)
            grp_json = out_dir / f"recheck_03_{grp}.json"
            part = json.loads(grp_json.read_text(encoding="utf-8"))
            all_rows.extend(part["rows"])
            all_meta.update(part["models_meta"])
        write_outputs(out_dir, all_rows, all_meta, project_root, input_path)
        return

    data = load_lisips_frames(input_path)
    if args.env_group == "mlip_ts":
        rows, meta = eval_mlip_ts(project_root, args.device, data)
    else:
        rows, meta = eval_mattersim2(project_root, args.device, data)

    grp_json = out_dir / f"recheck_03_{args.env_group}.json"
    grp_json.write_text(json.dumps({"env_group": args.env_group, "rows": rows, "models_meta": meta}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[RECHECK-03:{args.env_group}] saved -> {grp_json}", flush=True)


if __name__ == "__main__":
    main()
