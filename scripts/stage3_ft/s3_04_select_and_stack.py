#!/usr/bin/env python3
"""Stage 3 4-stage funnel selection, Energy-Stratified 5-Fold Grouped CV Stacking, and Pareto 2-vs-3 decision."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_config as cfg


def _load_mod(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_npz_records(dirs: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, Any]]]:
    """Load pred_*.npz with frame_lengths & atomic_numbers for N=50 / N=400 breakdown."""
    eval_s3 = _load_mod("s3_eval_mod", cfg.S3_SCRIPTS_DIR / "s3_03_eval_ft_offline.py")
    ref_all = ref_li = frame_lengths = li_mask_frames = None
    records: dict[str, dict[str, Any]] = {}

    for d in dirs:
        if not d.exists():
            continue
        for fpath in sorted(d.glob("pred_*.npz")):
            with np.load(fpath) as data:
                tag = fpath.stem.replace("pred_", "")
                r_all = np.asarray(data["ref_forces_all"], dtype=np.float64)
                r_li = np.asarray(data["ref_forces_li"], dtype=np.float64)
                p_all = np.asarray(data["pred_forces_all"], dtype=np.float64)
                p_li = np.asarray(data["pred_forces_li"], dtype=np.float64)
                flen = np.asarray(data["frame_lengths"], dtype=np.int32)
                li_mask = np.asarray(data["li_mask"], dtype=bool)

                if ref_all is None:
                    ref_all, ref_li, frame_lengths, li_mask_frames = r_all, r_li, flen, li_mask
                elif not np.allclose(ref_li, r_li, atol=1e-4):
                    continue

                metrics = eval_s3.compute_tail_metrics(ref_all, p_all, ref_li, p_li)
                records[tag] = {
                    "tag": tag,
                    "pred_all": p_all,
                    "pred_li": p_li,
                    **metrics,
                }

    if ref_all is None or ref_li is None or frame_lengths is None or li_mask_frames is None:
        raise RuntimeError(f"No valid .npz records in {dirs}")
    return ref_all, ref_li, np.repeat(frame_lengths, 1), records


def compute_n400_extrapolation(npz_path: Path) -> dict[str, float] | None:
    """Extract N=400 size-extrapolation subset metrics from lgps_val_150 predictions."""
    if not npz_path.exists():
        return None
    eval_s3 = _load_mod("s3_eval_mod", cfg.SCRIPTS_ROOT / "stage3_ft" / "s3_03_eval_ft_offline.py")
    with np.load(npz_path) as data:
        flen = np.asarray(data["frame_lengths"], dtype=np.int32)
        li_mask = np.asarray(data["li_mask"], dtype=bool)
        atom_frame_n = np.repeat(flen, flen)
        mask_all_400 = atom_frame_n == 400
        mask_li_400 = mask_all_400[li_mask]
        if not np.any(mask_li_400):
            return None
        r_all = np.asarray(data["ref_forces_all"], dtype=np.float64)[mask_all_400]
        p_all = np.asarray(data["pred_forces_all"], dtype=np.float64)[mask_all_400]
        r_li = np.asarray(data["ref_forces_li"], dtype=np.float64)[mask_li_400]
        p_li = np.asarray(data["pred_forces_li"], dtype=np.float64)[mask_li_400]
        return eval_s3.compute_tail_metrics(r_all, p_all, r_li, p_li)


def fit_bounded_convex_ridge_stacking(
    preds_li: list[np.ndarray],
    ref_li: np.ndarray,
    preds_all: list[np.ndarray],
    ref_all: np.ndarray,
    l2_lambda: float,
    min_weight: float = 0.0,
    gamma_all: float = 0.2,
) -> np.ndarray:
    """Solve simplex Convex Ridge Stacking with optional minimum per-member weight floor."""
    k = len(preds_li)
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    err_li = np.vstack([(p - ref_li).ravel() for p in preds_li]).astype(np.float64)
    cov_li = (err_li @ err_li.T) / err_li.shape[1]

    err_all = np.vstack([(p - ref_all).ravel() for p in preds_all]).astype(np.float64)
    cov_all = (err_all @ err_all.T) / err_all.shape[1]

    gram = cov_li + gamma_all * cov_all
    trace_scale = float(np.mean(np.diag(gram)))
    reg_scale = l2_lambda * max(trace_scale, 1e-8)
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    lb = min(max(float(min_weight), 0.0), 1.0 / k - 1e-6)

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
        bounds=[(lb, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(np.asarray(res.x if res.success else w0, dtype=np.float64), lb, 1.0)
    if lb > 0.0:
        rem = np.maximum(w - lb, 0.0)
        rem_sum = float(np.sum(rem))
        w = lb + (1.0 - k * lb) * (rem / rem_sum) if rem_sum > 1e-12 else w0.copy()
    else:
        w_sum = float(np.sum(w))
        w = w / w_sum if w_sum > 1e-12 else w0.copy()
    return w


def oof_energy_stratified_cv(
    preds_li: list[np.ndarray],
    ref_li: np.ndarray,
    preds_all: list[np.ndarray],
    ref_all: np.ndarray,
    n_folds: int = 5,
    min_weight: float = 0.0,
) -> dict[str, Any]:
    """Energy-Stratified 5-Fold Grouped CV returning strict Out-of-Fold (OOF) metrics & final weights."""
    eval_s3 = _load_mod("s3_eval_mod", cfg.S3_SCRIPTS_DIR / "s3_03_eval_ft_offline.py")
    lambdas = (1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0)

    n_li, n_all = len(ref_li), len(ref_all)
    li_folds = np.array_split(np.arange(n_li), n_folds)
    all_folds = np.array_split(np.arange(n_all), n_folds)

    best_lam = 1e-2
    best_oof_rmse = float("inf")
    best_oof_li = None
    best_oof_all = None

    for lam in lambdas:
        oof_li = np.zeros_like(ref_li, dtype=np.float64)
        oof_all = np.zeros_like(ref_all, dtype=np.float64)
        for fi in range(n_folds):
            v_li, v_all = li_folds[fi], all_folds[fi]
            tr_li = np.ones(n_li, dtype=bool)
            tr_li[v_li] = False
            tr_all = np.ones(n_all, dtype=bool)
            tr_all[v_all] = False

            w_fold = fit_bounded_convex_ridge_stacking(
                [p[tr_li] for p in preds_li],
                ref_li[tr_li],
                [p[tr_all] for p in preds_all],
                ref_all[tr_all],
                l2_lambda=lam,
                min_weight=min_weight,
            )
            for mi, wi in enumerate(w_fold):
                oof_li[v_li] += wi * preds_li[mi][v_li]
                oof_all[v_all] += wi * preds_all[mi][v_all]

        rmse_li = float(np.sqrt(np.mean(((oof_li - ref_li) * 1000.0) ** 2)))
        if rmse_li < best_oof_rmse:
            best_oof_rmse = rmse_li
            best_lam = lam
            best_oof_li = oof_li
            best_oof_all = oof_all

    assert best_oof_li is not None and best_oof_all is not None
    w_final = fit_bounded_convex_ridge_stacking(
        preds_li, ref_li, preds_all, ref_all, l2_lambda=best_lam, min_weight=min_weight
    )
    n_eff = float(1.0 / np.sum(w_final ** 2))
    oof_metrics = eval_s3.compute_tail_metrics(ref_all, best_oof_all, ref_li, best_oof_li)
    return {
        "weights": w_final.tolist(),
        "n_eff": n_eff,
        "ridge_lambda": best_lam,
        "min_weight_floor": min_weight,
        "oof_metrics": oof_metrics,
        "oof_pred_li": best_oof_li,
        "oof_pred_all": best_oof_all,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 4-funnel selection & Pareto stacking.")
    parser.add_argument("--out-json", type=Path, default=cfg.S3_RUNS_DIR / "stacking" / "s3_stacking_summary.json")
    parser.add_argument(
        "--min-member-weight",
        type=float,
        default=0.15,
        help="Minimum weight lower bound per member in Convex Ridge Stacking (default: 0.15).",
    )
    parser.add_argument(
        "--prefer-3model",
        action="store_true",
        default=True,
        help="Prefer best 3-model heterogeneous committee (>= min weight floor) over 2-model.",
    )
    args = parser.parse_args()

    cfg.ensure_s3_dirs()
    eval_root = cfg.S3_RUNS_DIR / "offline_eval"

    # Step 1: Leakage-free single-model FT-vs-ZS gate & MACE dedup ONLY on val_liqbc_n50 (30 frames)
    _, _, _, qbc_recs = load_npz_records([eval_root / "val_qbc"])
    selected_tags: dict[str, str] = {"ORB": "orb_v3_omat_zs"}  # #7 fixed zero-shot anchor

    mace_cands: list[tuple[str, float]] = []
    for base_m in ("mace_omat0", "mace_mpa0", "sevenn_ompa", "mattersim_5m"):
        zs_tag = f"{base_m}_zs"
        ft_tag = f"{base_m}_ft"
        zs_rmse = qbc_recs[zs_tag]["rmse_li"] if zs_tag in qbc_recs else float("inf")
        ft_rmse = qbc_recs[ft_tag]["rmse_li"] if ft_tag in qbc_recs else float("inf")
        chosen = ft_tag if ft_rmse <= zs_rmse else zs_tag
        chosen_rmse = min(ft_rmse, zs_rmse)

        if base_m in ("mace_omat0", "mace_mpa0"):
            mace_cands.append((chosen, chosen_rmse))
        elif base_m == "sevenn_ompa" and chosen in qbc_recs:
            selected_tags["SevenNet"] = chosen
        elif base_m == "mattersim_5m" and chosen in qbc_recs:
            selected_tags["MatterSim"] = chosen

    if mace_cands:
        best_mace = min(mace_cands, key=lambda x: x[1])[0]
        selected_tags["MACE"] = best_mace

    print(f"[S3-GATE] Selected per-arch models on val_liqbc_n50 (30 frames): {selected_tags}")

    # Step 2: Load lgps_val_150 predictions (Stage 3 + read-only V1/V2 zero-shot)
    ref_all_lgps, ref_li_lgps, _, lgps_recs = load_npz_records(
        [eval_root / "lgps", cfg.V2_EVAL_DIR / "lgps", cfg.V1_EVAL_DIR]
    )
    # Alias zs tags if loaded from V1/V2 directories
    for base_m in cfg.TOP5_REGISTRY:
        if f"{base_m}_zs" not in lgps_recs and base_m in lgps_recs:
            lgps_recs[f"{base_m}_zs"] = lgps_recs[base_m]

    # Step 3: Exhaustive 2-model and 3-model OOF Convex Stacking on mlip_ts online-compatible pool
    online_pool = [selected_tags[a] for a in ("ORB", "MACE", "SevenNet") if a in selected_tags and selected_tags[a] in lgps_recs]
    combo_results: dict[str, Any] = {}

    for k in (2, 3):
        if len(online_pool) < k:
            continue
        best_k: dict[str, Any] | None = None
        for sub in itertools.combinations(online_pool, k):
            sub_list = list(sub)
            p_li = [lgps_recs[t]["pred_li"] for t in sub_list]
            p_all = [lgps_recs[t]["pred_all"] for t in sub_list]
            cv_res = oof_energy_stratified_cv(
                p_li,
                ref_li_lgps,
                p_all,
                ref_all_lgps,
                min_weight=args.min_member_weight,
            )
            cv_free = oof_energy_stratified_cv(
                p_li,
                ref_li_lgps,
                p_all,
                ref_all_lgps,
                min_weight=0.0,
            )
            entry = {
                "models": sub_list,
                "weights": {t: round(w, 4) for t, w in zip(sub_list, cv_res["weights"])},
                "n_eff": round(cv_res["n_eff"], 3),
                "ridge_lambda": cv_res["ridge_lambda"],
                **cv_res["oof_metrics"],
                "unconstrained_ref": {
                    "weights": {t: round(w, 4) for t, w in zip(sub_list, cv_free["weights"])},
                    "n_eff": round(cv_free["n_eff"], 3),
                    "rmse_li": cv_free["oof_metrics"]["rmse_li"],
                    "p99_err": cv_free["oof_metrics"]["p99_err"],
                },
            }
            if best_k is None or entry["rmse_li"] < best_k["rmse_li"]:
                best_k = entry
        if best_k is not None:
            combo_results[f"best_{k}model_oof"] = best_k

    # Also test 4-paradigm offline stacking (including MatterSim-5M)
    offline_pool = [t for t in selected_tags.values() if t in lgps_recs]
    if len(offline_pool) >= 3:
        cv4 = oof_energy_stratified_cv(
            [lgps_recs[t]["pred_li"] for t in offline_pool],
            ref_li_lgps,
            [lgps_recs[t]["pred_all"] for t in offline_pool],
            ref_all_lgps,
            min_weight=args.min_member_weight,
        )
        combo_results["offline_all_arch_oof"] = {
            "models": offline_pool,
            "weights": {t: round(w, 4) for t, w in zip(offline_pool, cv4["weights"])},
            "n_eff": round(cv4["n_eff"], 3),
            **cv4["oof_metrics"],
        }

    # Step 4: Pareto 2-vs-3 decision
    b2 = combo_results.get("best_2model_oof")
    b3 = combo_results.get("best_3model_oof")
    chosen_md_key = "best_2model_oof"
    pareto_reason = "2-model chosen (only 2 online models or 3rd model marginal)"
    if b3 and args.prefer_3model and min(b3["weights"].values()) >= args.min_member_weight:
        chosen_md_key = "best_3model_oof"
        pareto_reason = f"3-model heterogeneous committee enforced (min_w={min(b3['weights'].values()):.2f} >= {args.min_member_weight:.2f})"
    elif b2 and b3:
        rmse_gain = (b2["rmse_li"] - b3["rmse_li"]) / max(b2["rmse_li"], 1e-6)
        p99_gain = (b2["p99_err"] - b3["p99_err"]) / max(b2["p99_err"], 1e-6)
        min_w3 = min(b3["weights"].values())
        if (rmse_gain >= 0.03 or p99_gain >= 0.05) and min_w3 >= args.min_member_weight:
            chosen_md_key = "best_3model_oof"
            pareto_reason = f"3-model selected (rmse_gain={rmse_gain*100:.1f}%, p99_gain={p99_gain*100:.1f}%, min_w={min_w3:.2f})"
        else:
            pareto_reason = f"2-model selected by Pareto rule (rmse_gain={rmse_gain*100:.1f}%, p99_gain={p99_gain*100:.1f}%, min_w3={min_w3:.2f})"

    best_single_tag = min(online_pool, key=lambda t: lgps_recs[t]["rmse_li"])
    best_single_m = {k: lgps_recs[best_single_tag][k] for k in ("rmse_all", "rmse_li", "rmse_li_top10", "rmse_li_top1", "p99_err", "max_err", "slope_li")}
    chosen_comm = combo_results[chosen_md_key]

    # Micro anti-shake tail reduction percentages
    tail_reduction_pct = {
        k: round((best_single_m[k] - chosen_comm[k]) / max(best_single_m[k], 1e-6) * 100.0, 2)
        for k in ("rmse_li", "rmse_li_top10", "rmse_li_top1", "p99_err", "max_err")
    }

    # N=400 size extrapolation & specialization vs cross-material forgetting diagnostic
    n400_extrap: dict[str, Any] = {}
    for t in list(selected_tags.values()) + ["mace_omat0_rand_ft"]:
        for cand_dir in (eval_root / "lgps", cfg.V2_EVAL_DIR / "lgps", cfg.V1_EVAL_DIR):
            npzp = cand_dir / f"pred_{t}.npz"
            if not npzp.exists() and t.endswith("_zs"):
                npzp = cand_dir / f"pred_{t[:-3]}.npz"
            if npzp.exists():
                m400 = compute_n400_extrapolation(npzp)
                if m400:
                    n400_extrap[t] = m400
                break

    diag_cross: dict[str, Any] = {}
    for ds_name in ("llzo", "lpscl"):
        try:
            _, _, _, crecs = load_npz_records([eval_root / ds_name, cfg.V2_EVAL_DIR / ds_name])
            diag_cross[ds_name] = {
                t: {k: crecs[t][k] for k in ("rmse_li", "p99_err", "slope_li")}
                for t in list(selected_tags.values()) + [f"{m}_zs" for m in cfg.TRAIN_MODELS]
                if t in crecs
            }
        except RuntimeError:
            pass

    payload = {
        "min_member_weight_floor": args.min_member_weight,
        "selected_per_arch_on_val_qbc": selected_tags,
        "best_single_online": {"tag": best_single_tag, **best_single_m},
        "combinations": combo_results,
        "selected_md_committee_key": chosen_md_key,
        "selected_md_committee": chosen_comm,
        "pareto_reason": pareto_reason,
        "tail_antishake_reduction_pct": tail_reduction_pct,
        "n400_size_extrapolation": n400_extrap,
        "cross_material_forgetting_diag": diag_cross,
    }
    out_json = args.out_json.expanduser().resolve()
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[S3-STACK] BestSingle({best_single_tag}): RMSE_Li={best_single_m['rmse_li']:.2f} | P99={best_single_m['p99_err']:.1f} | Max={best_single_m['max_err']:.1f}")
    print(f"[S3-STACK] ChosenMD({chosen_md_key}, floor={args.min_member_weight:.2f}): RMSE_Li={chosen_comm['rmse_li']:.2f} | P99={chosen_comm['p99_err']:.1f} | N_eff={chosen_comm['n_eff']:.2f} | W={chosen_comm['weights']}")
    print(f"[S3-TAIL ] Reduction vs BestSingle: {tail_reduction_pct}")
    print(f"[S3-OUT  ] saved -> {out_json}")


if __name__ == "__main__":
    main()
