#!/usr/bin/env python3
"""Analyze offline MLIP predictions, error correlations, and ensemble subsets."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_EVAL_DIR = Path("~/mlip_project/runs/offline_eval")
DEFAULT_OUT_JSON = Path("~/mlip_project/runs/offline_eval/ensemble_summary.json")

SHORT_NAMES = {
    "chgnet": "chg",
    "mace_mp0": "mp0",
    "mace_mpa0": "mpa0",
    "sevenn_0": "7net",
    "matgl_m3gnet": "m3g",
    "orb_v3": "orb3",
    "mattersim_1m": "msim",
}


@dataclass
class ModelPred:
    name: str
    short: str
    pred_all: np.ndarray
    pred_li: np.ndarray
    rmse_all: float
    mae_all: float
    slope_all: float
    rmse_li: float
    mae_li: float
    slope_li: float
    ms_per_frame: float
    peak_vram_mib: float


def compute_metrics(ref: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    """Return (RMSE_meV_A, MAE_meV_A, slope)."""
    diff_mev = (pred - ref) * 1000.0
    rmse = float(np.sqrt(np.mean(diff_mev ** 2)))
    mae = float(np.mean(np.abs(diff_mev)))
    slope = float(np.polyfit(ref.ravel(), pred.ravel(), 1)[0])
    return rmse, mae, slope


def inv_var_weights(models: list[ModelPred]) -> np.ndarray:
    """Compute inverse-variance weights from Li force RMSE."""
    inv_v = np.array([1.0 / (m.rmse_li ** 2) for m in models], dtype=np.float64)
    return inv_v / inv_v.sum()


def eval_ensemble(
    models: list[ModelPred],
    weights: np.ndarray,
    ref_all: np.ndarray,
    ref_li: np.ndarray,
) -> dict[str, Any]:
    """Evaluate weighted average of predictions against DFT references."""
    pred_all = np.zeros_like(ref_all, dtype=np.float64)
    pred_li = np.zeros_like(ref_li, dtype=np.float64)
    for m, w in zip(models, weights):
        pred_all += w * m.pred_all
        pred_li += w * m.pred_li

    rmse_all, mae_all, slope_all = compute_metrics(ref_all, pred_all)
    rmse_li, mae_li, slope_li = compute_metrics(ref_li, pred_li)
    return {
        "models": [m.name for m in models],
        "weights": {m.name: float(w) for m, w in zip(models, weights)},
        "rmse_all": rmse_all,
        "mae_all": mae_all,
        "slope_all": slope_all,
        "rmse_li": rmse_li,
        "mae_li": mae_li,
        "slope_li": slope_li,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline MLIP ensemble analysis.")
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    eval_dir = args.eval_dir.expanduser().resolve()
    out_json = args.out_json.expanduser().resolve()
    npz_files = sorted(eval_dir.glob("pred_*.npz"))
    if len(npz_files) < 2:
        raise RuntimeError(f"Need at least 2 pred_*.npz files in {eval_dir}, found {len(npz_files)}.")

    ref_all: np.ndarray | None = None
    ref_li: np.ndarray | None = None
    preds: list[ModelPred] = []

    for fpath in npz_files:
        with np.load(fpath) as data:
            name = str(data["model"])
            r_all = np.asarray(data["ref_forces_all"], dtype=np.float64)
            r_li = np.asarray(data["ref_forces_li"], dtype=np.float64)
            p_all = np.asarray(data["pred_forces_all"], dtype=np.float64)
            p_li = np.asarray(data["pred_forces_li"], dtype=np.float64)

            if ref_all is None:
                ref_all = r_all
                ref_li = r_li
            else:
                if not (np.allclose(ref_all, r_all, atol=1e-4) and np.allclose(ref_li, r_li, atol=1e-4)):
                    raise ValueError(f"Reference forces mismatch in {fpath.name}")

            rmse_all, mae_all, slope_all = compute_metrics(ref_all, p_all)
            rmse_li, mae_li, slope_li = compute_metrics(ref_li, p_li)
            n_frames = len(data["frame_lengths"])
            ms_per_fr = float(data["elapsed_sec"]) / max(n_frames, 1) * 1000.0
            vram = float(data["peak_vram_mib"])

            preds.append(
                ModelPred(
                    name=name,
                    short=SHORT_NAMES.get(name, name[:5]),
                    pred_all=p_all,
                    pred_li=p_li,
                    rmse_all=rmse_all,
                    mae_all=mae_all,
                    slope_all=slope_all,
                    rmse_li=rmse_li,
                    mae_li=mae_li,
                    slope_li=slope_li,
                    ms_per_frame=ms_per_fr,
                    peak_vram_mib=vram,
                )
            )

    assert ref_all is not None and ref_li is not None
    preds.sort(key=lambda m: m.rmse_li)

    # 1. Single-model ranking
    print(f"[RANK] {'Model':<13} {'RMSE_all':>8} {'RMSE_Li':>8} {'MAE_Li':>7} {'Slope_Li':>8} {'ms/fr':>7} {'VRAM':>7}")
    for m in preds:
        print(
            f"       {m.name:<13} {m.rmse_all:8.2f} {m.rmse_li:8.2f} "
            f"{m.mae_li:7.2f} {m.slope_li:8.4f} {m.ms_per_frame:7.1f} {m.peak_vram_mib:7.1f}"
        )

    # 2. Li force error correlation matrix
    err_matrix = np.vstack([(m.pred_li - ref_li).ravel() * 1000.0 for m in preds])
    corr = np.corrcoef(err_matrix)
    col_hdr = " ".join(f"{m.short:>5}" for m in preds)
    print(f"[CORR] {'':<6} {col_hdr}")
    for i, m in enumerate(preds):
        vals = " ".join(f"{corr[i, j]:5.2f}" for j in range(len(preds)))
        print(f"       {m.short:<6} {vals}")

    # 3. Ensemble strategies
    strategies: dict[str, dict[str, Any]] = {}
    strategies["Best-1"] = eval_ensemble([preds[0]], np.array([1.0]), ref_all, ref_li)
    strategies["All-Equal"] = eval_ensemble(
        preds, np.full(len(preds), 1.0 / len(preds)), ref_all, ref_li
    )

    if len(preds) >= 3:
        top3 = preds[:3]
        strategies["Top3-Rank-Eq"] = eval_ensemble(top3, np.full(3, 1.0 / 3.0), ref_all, ref_li)
        strategies["Top3-Rank-IV"] = eval_ensemble(top3, inv_var_weights(top3), ref_all, ref_li)

    for k in (2, 3):
        if len(preds) < k:
            continue
        best_eq: dict[str, Any] | None = None
        best_iv: dict[str, Any] | None = None
        for idx in itertools.combinations(range(len(preds)), k):
            sub = [preds[i] for i in idx]
            res_eq = eval_ensemble(sub, np.full(k, 1.0 / k), ref_all, ref_li)
            res_iv = eval_ensemble(sub, inv_var_weights(sub), ref_all, ref_li)
            if best_eq is None or res_eq["rmse_li"] < best_eq["rmse_li"]:
                best_eq = res_eq
            if best_iv is None or res_iv["rmse_li"] < best_iv["rmse_li"]:
                best_iv = res_iv
        assert best_eq is not None and best_iv is not None
        strategies[f"Best-{k}-Eq"] = best_eq
        strategies[f"Best-{k}-IV"] = best_iv

    print_keys = [
        k for k in ("Best-1", "All-Equal", "Top3-Rank-Eq", "Top3-Rank-IV", "Best-2-IV", "Best-3-Eq", "Best-3-IV")
        if k in strategies
    ]
    print(f"[ENS ] {'Strategy':<13} {'RMSE_all':>8} {'RMSE_Li':>8} {'Slope_Li':>8}  Weights")
    for key in print_keys:
        res = strategies[key]
        w_str = ", ".join(f"{SHORT_NAMES.get(n, n)}:{w:.2f}" for n, w in res["weights"].items())
        print(
            f"       {key:<13} {res['rmse_all']:8.2f} {res['rmse_li']:8.2f} "
            f"{res['slope_li']:8.4f}  {w_str}"
        )

    summary = {
        "single_models": [
            {
                "name": m.name,
                "rmse_all": m.rmse_all,
                "mae_all": m.mae_all,
                "slope_all": m.slope_all,
                "rmse_li": m.rmse_li,
                "mae_li": m.mae_li,
                "slope_li": m.slope_li,
                "ms_per_frame": m.ms_per_frame,
                "peak_vram_mib": m.peak_vram_mib,
            }
            for m in preds
        ],
        "li_error_corr_order": [m.name for m in preds],
        "li_error_corr_matrix": np.round(corr, 4).tolist(),
        "ensembles": strategies,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OUT ] saved -> {out_json}")


if __name__ == "__main__":
    main()
