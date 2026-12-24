#!/usr/bin/env python3
"""Prepare stratified 150-frame Li10SiP2S12 validation set from colabfit/LiSiPS_SSE_PBE parquet.

Matches 01_prepare_lgps.py deduplication and energy-quantile stratified sampling (75 x 50-atom + 75 x 400-atom).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

Z_TO_SYM = {3: "Li", 14: "Si", 15: "P", 16: "S"}


def write_extxyz(path: Path, recs: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    for rec in recs:
        z = rec["z"]
        pos = rec["positions"]
        frc = rec["forces"]
        cell = rec["cell"].reshape(-1)
        lattice_str = " ".join(f"{v:.8f}" for v in cell)
        lines.append(str(len(z)))
        lines.append(
            f'Lattice="{lattice_str}" Properties=species:S:1:pos:R:3:REF_forces:R:3 '
            f'REF_energy={rec["energy"]:.10f} pbc="T T T"'
        )
        for zi, pi, fi in zip(z, pos, frc):
            sym = Z_TO_SYM[int(zi)]
            lines.append(
                f"{sym:<2s} {pi[0]:16.8f} {pi[1]:16.8f} {pi[2]:16.8f} "
                f"{fi[0]:16.8f} {fi[1]:16.8f} {fi[2]:16.8f}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def frame_dedup_key(n_atoms: int, energy: float, pos0: np.ndarray, cell: np.ndarray) -> tuple[Any, ...]:
    cell_len = tuple(np.round(np.linalg.norm(cell, axis=1), 3))
    return (n_atoms, round(energy, 6), tuple(np.round(pos0, 4)), cell_len)


def stratified_indices(energies: list[float], n_sample: int) -> list[int]:
    if len(energies) < n_sample:
        raise ValueError(f"Requested {n_sample} frames, only {len(energies)} available")
    order = np.argsort(energies, kind="mergesort")
    pick = np.linspace(0, len(order) - 1, n_sample, dtype=int)
    return [int(order[i]) for i in pick]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build lisips_val_150.extxyz from co_0.parquet.")
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path(r"D:\大三上\人工智能与材料科学\期末项目\output\同骨架真值核查_1224\LiSiPS_SSE_PBE_co_0.parquet"),
    )
    parser.add_argument(
        "--out-extxyz",
        type=Path,
        default=Path(__file__).resolve().parent / "lisips_val_150.extxyz",
    )
    parser.add_argument(
        "--out-stats",
        type=Path,
        default=Path(__file__).resolve().parent / "lisips_val_150_stats.json",
    )
    parser.add_argument("--n-per-size", type=int, default=75)
    args = parser.parse_args()

    table = pq.read_table(
        args.parquet,
        columns=[
            "energy",
            "atomic_forces",
            "cell",
            "positions",
            "atomic_numbers",
            "nsites",
            "chemical_formula_reduced",
            "pbc",
            "software",
            "method",
        ],
    )
    data = table.to_pydict()
    n_rows = len(data["energy"])

    seen_keys: set[tuple[Any, ...]] = set()
    by_size: dict[int, list[dict[str, Any]]] = {}
    duplicates = 0
    ge_frames = 0
    non_lisips = 0
    formulas = Counter()

    for i in range(n_rows):
        formula = data["chemical_formula_reduced"][i]
        formulas[formula] += 1
        z = np.asarray(data["atomic_numbers"][i], dtype=np.int32)
        if 32 in z:
            ge_frames += 1
            continue
        if formula != "Li10P2S12Si":
            non_lisips += 1
            continue
        e = float(data["energy"][i])
        f = np.asarray(data["atomic_forces"][i], dtype=np.float64)
        cell = np.asarray(data["cell"][i], dtype=np.float64)
        pos = np.asarray(data["positions"][i], dtype=np.float64)
        n_at = int(data["nsites"][i])
        key = frame_dedup_key(n_at, e, pos[0], cell)
        if key in seen_keys:
            duplicates += 1
            continue
        seen_keys.add(key)
        by_size.setdefault(n_at, []).append(
            {
                "energy": e,
                "forces": f,
                "cell": cell,
                "positions": pos,
                "z": z,
                "pbc": [bool(x) for x in (data["pbc"][i] or [True, True, True])],
            }
        )

    assert ge_frames == 0, f"Found {ge_frames} frames containing Ge (Z=32)"
    assert non_lisips == 0, f"Found {non_lisips} non-Li10P2S12Si frames"

    selected_recs: list[dict[str, Any]] = []
    ca_ratios_by_size: dict[str, list[float]] = {}
    li_forces_by_size: dict[str, list[np.ndarray]] = {}

    for sz in (50, 400):
        pool = by_size[sz]
        idxs = stratified_indices([x["energy"] for x in pool], args.n_per_size)
        ca_list = []
        li_list = []
        for idx in idxs:
            rec = pool[idx]
            selected_recs.append(rec)
            lengths = np.linalg.norm(rec["cell"], axis=1)
            ca_list.append(float(lengths[2] / lengths[0]))
            li_list.append(rec["forces"][rec["z"] == 3])
        ca_ratios_by_size[str(sz)] = ca_list
        li_forces_by_size[str(sz)] = li_list

    args.out_extxyz.parent.mkdir(parents=True, exist_ok=True)
    write_extxyz(args.out_extxyz, selected_recs)

    all_li_f = np.concatenate(li_forces_by_size["50"] + li_forces_by_size["400"], axis=0)
    f50_li = np.concatenate(li_forces_by_size["50"], axis=0)
    f400_li = np.concatenate(li_forces_by_size["400"], axis=0)

    def rms_mev(arr: np.ndarray) -> float:
        return round(float(np.sqrt(np.mean(arr ** 2)) * 1000.0), 4)

    all_ca = ca_ratios_by_size["50"] + ca_ratios_by_size["400"]
    stats = {
        "parquet": str(args.parquet),
        "out_extxyz": str(args.out_extxyz),
        "raw_rows": n_rows,
        "duplicates_removed": duplicates,
        "ge_frames": ge_frames,
        "non_lisips_frames": non_lisips,
        "formula_counts_raw": dict(formulas),
        "unique_counts_by_size": {str(k): len(v) for k, v in sorted(by_size.items())},
        "selected_total": len(selected_recs),
        "selected_by_size": {"50": args.n_per_size, "400": args.n_per_size},
        "li_ref_rms_mev_a": {
            "all_150": rms_mev(all_li_f),
            "size_50": rms_mev(f50_li),
            "size_400": rms_mev(f400_li),
        },
        "cell_c_over_a": {
            "min": round(float(np.min(all_ca)), 6),
            "median": round(float(np.median(all_ca)), 6),
            "max": round(float(np.max(all_ca)), 6),
        },
    }
    args.out_stats.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
