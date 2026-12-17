#!/usr/bin/env python3
"""Simplex Convex Ridge Stacking, Top-10% bottleneck evaluation, and cross-material transfer."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize


DEFAULT_V2_ROOT = Path("~/mlip_project/runs/v2_eval")
DEFAULT_V1_DIR = Path("~/mlip_project/runs/offline_eval")
DEFAULT_OUT_JSON = Path("~/mlip_project/runs/v2_eval/v2_stacking_summary.json")

OMAT_CORE_CANDIDATES = (
    "orb_v3_omat",
    "mace_omat0",
    "sevenn_ompa",
    "pet_omat_s",
    "mattersim_5m",
)

SHORT_NAMES = {
    "orb_v3_omat": "orb3",
    "orb_v3": "orb3_v1",
    "mace_omat0": "m_omat",
    "sevenn_ompa": "7n_omp",
    "pet_omat_s": "pet_s",
    "mattersim_5m": "msim5m",
    "mace_mpa0": "m_mpa0",
    "mattersim_1m": "msim1m",
    "sevenn_0": "7net0",
    "mace_mp0": "m_mp0",
    "chgnet": "chgnet",
}


@dataclass
class PredRecord:
    name: str
    pred_all: np.ndarray
    pred_li: np.ndarray
    rmse_all: float
    rmse_li: float
    rmse_li_top10: float
    slope_li: float


def compute_detailed_metrics(
    ref_all: np.ndarray,
    pred_all: np.ndarray,
    ref_li: np.ndarray,
    pred_li: np.ndarray,
    top10_mask: np.ndarray,
) -> dict[str, float]:
    """Compute overall RMSE, Li RMSE, Top-10% high-force Li RMSE, and Li regression slope."""
    rmse_all = float(np.sqrt(np.mean(((pred_all - ref_all) * 1000.0) ** 2)))
    diff_li_mev = (pred_li - ref_li) * 1000.0
    rmse_li = float(np.sqrt(np.mean(diff_li_mev ** 2)))
    mae_li = float(np.mean(np.abs(diff_li_mev)))
    rmse_top10 = float(np.sqrt(np.mean(diff_li_mev[top10_mask] ** 2)))
    slope_li = float(np.polyfit(ref_li.ravel(), pred_li.ravel(), 1)[0])
    return {
        "rmse_all": rmse_all,
        "rmse_li": rmse_li,
        "mae_li": mae_li,
        "rmse_li_top10": rmse_top10,
        "slope_li": slope_li,
    }


def top10_high_force_mask(ref_li: np.ndarray) -> np.ndarray:
    """Boolean mask for the top 10% highest DFT force-magnitude Li atoms."""
    norms = np.linalg.norm(ref_li, axis=-1)
    thresh = float(np.percentile(norms, 90.0))
    return norms >= thresh


def fit_convex_ridge_stacking(
    preds_li: list[np.ndarray],
    ref_li: np.ndarray,
    preds_all: list[np.ndarray],
    ref_all: np.ndarray,
    l2_lambda: float,
    gamma_all: float = 0.2,
) -> np.ndarray:
    """Solve non-negative simplex Convex Ridge Stacking via SLSQP using error covariance."""
    k = len(preds_li)
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    # Residual matrices (K, M) in eV/A
    err_li = np.vstack([(p - ref_li).ravel() for p in preds_li]).astype(np.float64)
    cov_li = (err_li @ err_li.T) / err_li.shape[1]

    err_all = np.vstack([(p - ref_all).ravel() for p in preds_all]).astype(np.float64)
    cov_all = (err_all @ err_all.T) / err_all.shape[1]

    gram = cov_li + gamma_all * cov_all
    trace_scale = float(np.mean(np.diag(gram)))
    reg_scale = l2_lambda * max(trace_scale, 1e-8)
    w0 = np.full(k, 1.0 / k, dtype=np.float64)

    def obj(w: np.ndarray) -> float:
        diff = w - w0
        return float(w @ gram @ w + reg_scale * (diff @ diff))

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * (gram @ w) + 2.0 * reg_scale * (w - w0)

    res = minimize(
        obj,
        w0.copy(),
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / np.sum(w_opt)


def grouped_cv_stacking(
    preds_li: list[np.ndarray],
    ref_li: np.ndarray,
    preds_all: list[np.ndarray],
    ref_all: np.ndarray,
    n_folds: int = 5,
) -> tuple[np.ndarray, float, float]:
    """Select Ridge lambda via contiguous-block Grouped K-Fold CV and return (w_final, best_lam, oof_rmse_li)."""
    lambdas = (1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0)
    n_li = len(ref_li)
    n_all = len(ref_all)
    li_folds = np.array_split(np.arange(n_li), n_folds)
    all_folds = np.array_split(np.arange(n_all), n_folds)

    best_lam = 1e-2
    best_oof_rmse = float("inf")

    for lam in lambdas:
        oof_pred = np.zeros_like(ref_li, dtype=np.float64)
        for fold_idx in range(n_folds):
            val_li_idx = li_folds[fold_idx]
            tr_li_mask = np.ones(n_li, dtype=bool)
            tr_li_mask[val_li_idx] = False

            val_all_idx = all_folds[fold_idx]
            tr_all_mask = np.ones(n_all, dtype=bool)
            tr_all_mask[val_all_idx] = False

            w_fold = fit_convex_ridge_stacking(
                [p[tr_li_mask] for p in preds_li],
                ref_li[tr_li_mask],
                [p[tr_all_mask] for p in preds_all],
                ref_all[tr_all_mask],
                l2_lambda=lam,
            )
            for m_i, w_i in enumerate(w_fold):
                oof_pred[val_li_idx] += w_i * preds_li[m_i][val_li_idx]

        oof_rmse = float(np.sqrt(np.mean(((oof_pred - ref_li) * 1000.0) ** 2)))
        if oof_rmse < best_oof_rmse:
            best_oof_rmse = oof_rmse
            best_lam = lam

    w_final = fit_convex_ridge_stacking(preds_li, ref_li, preds_all, ref_all, l2_lambda=best_lam)
    return w_final, best_lam, best_oof_rmse


def load_dataset_npz(npz_dirs: list[Path]) -> tuple[np.ndarray, np.ndarray, dict[str, PredRecord]]:
    """Load all pred_*.npz across provided directories, deduplicating by model name."""
    ref_all: np.ndarray | None = None
    ref_li: np.ndarray | None = None
    top10_mask: np.ndarray | None = None
    records: dict[str, PredRecord] = {}

    for d in npz_dirs:
        if not d.exists():
            continue
        for fpath in sorted(d.glob("pred_*.npz")):
            with np.load(fpath) as data:
                name = str(data["model"])
                r_all = np.asarray(data["ref_forces_all"], dtype=np.float64)
                r_li = np.asarray(data["ref_forces_li"], dtype=np.float64)
                p_all = np.asarray(data["pred_forces_all"], dtype=np.float64)
                p_li = np.asarray(data["pred_forces_li"], dtype=np.float64)

                if ref_all is None:
                    ref_all = r_all
                    ref_li = r_li
                    top10_mask = top10_high_force_mask(ref_li)
                elif not np.allclose(ref_li, r_li, atol=1e-4):
                    continue

                assert ref_li is not None and top10_mask is not None
                m = compute_detailed_metrics(ref_all, p_all, ref_li, p_li, top10_mask)
                records[name] = PredRecord(
                    name=name,
                    pred_all=p_all,
                    pred_li=p_li,
                    rmse_all=m["rmse_all"],
                    rmse_li=m["rmse_li"],
                    rmse_li_top10=m["rmse_li_top10"],
                    slope_li=m["slope_li"],
                )

    if ref_all is None or ref_li is None:
        raise RuntimeError(f"No valid pred_*.npz files found in {npz_dirs}")
    return ref_all, ref_li, records


def eval_weighted(
    models: list[PredRecord],
    weights: np.ndarray,
    ref_all: np.ndarray,
    ref_li: np.ndarray,
) -> dict[str, Any]:
    pred_all = sum(w * m.pred_all for m, w in zip(models, weights))
    pred_li = sum(w * m.pred_li for m, w in zip(models, weights))
    t10 = top10_high_force_mask(ref_li)
    metrics = compute_detailed_metrics(ref_all, pred_all, ref_li, pred_li, t10)
    metrics["weights"] = {m.name: float(w) for m, w in zip(models, weights)}
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Convex Ridge Stacking & HyMES V2 analysis.")
    parser.add_argument("--v2-root", type=Path, default=DEFAULT_V2_ROOT)
    parser.add_argument("--v1-dir", type=Path, default=DEFAULT_V1_DIR)
    parser.add_argument("--include-v1-lgps", action="store_true", default=True)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    v2_root = args.v2_root.expanduser().resolve()
    v1_dir = args.v1_dir.expanduser().resolve()

    lgps_dirs = [v2_root / "lgps"]
    if args.include_v1_lgps:
        lgps_dirs.insert(0, v1_dir)
    ref_all_lgps, ref_li_lgps, lgps_recs = load_dataset_npz(lgps_dirs)
    # If orb_v3_omat exists, drop duplicate v1 orb_v3 from ranking clutter
    if "orb_v3_omat" in lgps_recs and "orb_v3" in lgps_recs:
        lgps_recs.pop("orb_v3")

    ranked = sorted(lgps_recs.values(), key=lambda r: r.rmse_li)
    print(f"[V2-RANK] {'Model':<14} {'RMSE_all':>8} {'RMSE_Li':>8} {'Top10_Li':>8} {'Slope_Li':>8}")
    for r in ranked:
        print(f"          {r.name:<14} {r.rmse_all:8.2f} {r.rmse_li:8.2f} {r.rmse_li_top10:8.2f} {r.slope_li:8.4f}")

    omat_pool = [lgps_recs[m] for m in OMAT_CORE_CANDIDATES if m in lgps_recs]
    if len(omat_pool) < 2:
        omat_pool = ranked[: min(4, len(ranked))]

    k = len(omat_pool)
    w_eq = np.full(k, 1.0 / k)
    w_iv = np.array([1.0 / (m.rmse_li ** 2) for m in omat_pool])
    w_iv /= w_iv.sum()
    w_cs, best_lam, oof_rmse = grouped_cv_stacking(
        [m.pred_li for m in omat_pool],
        ref_li_lgps,
        [m.pred_all for m in omat_pool],
        ref_all_lgps,
    )

    # Also compute TorchSim MD-compatible 3-paradigm subset (excluding mattersim_5m / pet if separate env)
    ts_names = [n for n in ("orb_v3_omat", "mace_omat0", "sevenn_ompa") if n in lgps_recs]
    ts_pool = [lgps_recs[n] for n in ts_names]
    w_ts, lam_ts, oof_ts = (
        grouped_cv_stacking(
            [m.pred_li for m in ts_pool],
            ref_li_lgps,
            [m.pred_all for m in ts_pool],
            ref_all_lgps,
        )
        if len(ts_pool) >= 2
        else (np.array([1.0]), 0.0, ts_pool[0].rmse_li if ts_pool else 0.0)
    )

    lgps_strats = {
        "Best-1": eval_weighted([omat_pool[0]], np.array([1.0]), ref_all_lgps, ref_li_lgps),
        "HyMES-Equal": eval_weighted(omat_pool, w_eq, ref_all_lgps, ref_li_lgps),
        "HyMES-InvVar": eval_weighted(omat_pool, w_iv, ref_all_lgps, ref_li_lgps),
        "HyMES-Stacking": eval_weighted(omat_pool, w_cs, ref_all_lgps, ref_li_lgps),
    }
    lgps_strats["HyMES-Stacking"]["oof_cv_rmse_li"] = oof_rmse
    lgps_strats["HyMES-Stacking"]["ridge_lambda"] = best_lam

    if len(ts_pool) >= 2:
        lgps_strats["MD-3Paradigm-CS"] = eval_weighted(ts_pool, w_ts, ref_all_lgps, ref_li_lgps)
        lgps_strats["MD-3Paradigm-CS"]["oof_cv_rmse_li"] = oof_ts

    print(f"[V2-ENS ] {'Strategy':<15} {'RMSE_Li':>8} {'Top10_Li':>8} {'Slope_Li':>8}  Weights")
    for s_name, res in lgps_strats.items():
        w_str = ", ".join(
            f"{SHORT_NAMES.get(n, n)}:{w:.2f}"
            for n, w in res["weights"].items()
            if w >= 0.005
        )
        print(f"          {s_name:<15} {res['rmse_li']:8.2f} {res['rmse_li_top10']:8.2f} {res['slope_li']:8.4f}  {w_str}")

    # Zero-tuning cross-material transfer of LGPS Convex-Stacking weights
    transfer_res: dict[str, Any] = {}
    learned_weights: dict[str, float] = lgps_strats["HyMES-Stacking"]["weights"]
    for ds_name in ("llzo", "lpscl"):
        ds_dir = v2_root / ds_name
        if not ds_dir.exists() or not list(ds_dir.glob("pred_*.npz")):
            continue
        r_all, r_li, recs = load_dataset_npz([ds_dir])
        shared = [m for m in learned_weights if m in recs]
        if len(shared) < 2:
            continue
        sub_models = [recs[m] for m in shared]
        w_sub = np.array([learned_weights[m] for m in shared], dtype=np.float64)
        w_sub /= w_sub.sum()
        best_single = min(sub_models, key=lambda x: x.rmse_li)
        tr_eval = eval_weighted(sub_models, w_sub, r_all, r_li)
        transfer_res[ds_name] = {
            "best_single_model": best_single.name,
            "best_single_rmse_li": best_single.rmse_li,
            "best_single_top10_li": best_single.rmse_li_top10,
            "transfer_stacking": tr_eval,
        }
        print(
            f"[XFER   ] {ds_name:<6} | Best1({SHORT_NAMES.get(best_single.name, best_single.name)}) "
            f"RMSE_Li={best_single.rmse_li:.2f} (Top10={best_single.rmse_li_top10:.2f}) -> "
            f"ZeroTune-Stacking RMSE_Li={tr_eval['rmse_li']:.2f} (Top10={tr_eval['rmse_li_top10']:.2f}, slope={tr_eval['slope_li']:.4f})"
        )

    out_payload = {
        "lgps_ranking": [r.__dict__ for r in ranked if not isinstance(r.pred_all, np.ndarray)]
        or [
            {
                "name": r.name,
                "rmse_all": r.rmse_all,
                "rmse_li": r.rmse_li,
                "rmse_li_top10": r.rmse_li_top10,
                "slope_li": r.slope_li,
            }
            for r in ranked
        ],
        "lgps_ensembles": lgps_strats,
        "cross_material_zero_tune_transfer": transfer_res,
    }
    out_json = args.out_json.expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[OUT    ] saved -> {out_json}")


if __name__ == "__main__":
    main()
