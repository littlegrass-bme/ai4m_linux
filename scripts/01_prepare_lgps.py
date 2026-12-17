#!/usr/bin/env python3
"""Prepare deduplicated LGPS validation set (150 frames) and 100-atom MD cell."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read, write


DEFAULT_RAW_DIR = Path("~/mlip_project/data/repos/mace-ft-tutorial/examples/LiGePS-SSE-PBE")
DEFAULT_OUT_DIR = Path("~/mlip_project/data/processed")


def extract_reference_labels(atoms: Atoms) -> tuple[float | None, np.ndarray | None]:
    """Extract reference energy and forces from an ASE Atoms frame."""
    energy: Any = atoms.info.get("REF_energy", atoms.info.get("energy"))
    if energy is None and atoms.calc is not None:
        try:
            energy = atoms.get_potential_energy()
        except Exception:
            energy = None

    forces: Any = atoms.arrays.get("REF_forces", atoms.arrays.get("forces"))
    if forces is None and atoms.calc is not None:
        try:
            forces = atoms.get_forces()
        except Exception:
            forces = None

    if energy is None or forces is None:
        return None, None

    return float(energy), np.asarray(forces, dtype=np.float64)


def clean_frame(atoms: Atoms, ref_energy: float, ref_forces: np.ndarray) -> Atoms:
    """Normalize labels to REF_energy/REF_forces and clear attached calculator."""
    cleaned = atoms.copy()
    cleaned.calc = None
    cleaned.info.pop("energy", None)
    cleaned.arrays.pop("forces", None)
    cleaned.info["REF_energy"] = float(ref_energy)
    cleaned.arrays["REF_forces"] = np.asarray(ref_forces, dtype=np.float64)
    return cleaned


def frame_dedup_key(atoms: Atoms, ref_energy: float) -> tuple[Any, ...]:
    """Build a frame-level deduplication signature."""
    pos0 = tuple(np.round(atoms.positions[0], 4))
    cell_len = tuple(np.round(atoms.cell.lengths(), 3))
    return (len(atoms), round(ref_energy, 6), pos0, cell_len)


def stratified_sample(frames: list[Atoms], n_sample: int) -> list[Atoms]:
    """Sort frames by REF_energy ascending and sample evenly across energy quantiles."""
    if len(frames) < n_sample:
        raise ValueError(f"Requested {n_sample} frames, but only {len(frames)} available.")
    ordered = sorted(frames, key=lambda a: float(a.info["REF_energy"]))
    indices = np.linspace(0, len(ordered) - 1, n_sample, dtype=int)
    return [ordered[i] for i in indices]


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and split LGPS dataset.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-per-size", type=int, default=75)
    args = parser.parse_args()

    raw_dir = args.raw_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extxyz_files = sorted(raw_dir.rglob("*.extxyz"))
    seen_keys: set[tuple[Any, ...]] = set()
    frames_by_size: dict[int, list[Atoms]] = {}
    total_read = 0
    skipped_files = 0
    duplicates = 0
    missing_labels = 0

    for fpath in extxyz_files:
        rel_posix = fpath.relative_to(raw_dir).as_posix()
        if rel_posix == "iter.000000/output.extxyz":
            skipped_files += 1
            continue

        loaded = read(fpath, index=":")
        if isinstance(loaded, Atoms):
            loaded = [loaded]

        for atoms in loaded:
            total_read += 1
            ref_e, ref_f = extract_reference_labels(atoms)
            if ref_e is None or ref_f is None:
                missing_labels += 1
                continue

            key = frame_dedup_key(atoms, ref_e)
            if key in seen_keys:
                duplicates += 1
                continue
            seen_keys.add(key)

            cleaned = clean_frame(atoms, ref_e, ref_f)
            frames_by_size.setdefault(len(cleaned), []).append(cleaned)

    frames_50 = frames_by_size.get(50, [])
    frames_400 = frames_by_size.get(400, [])
    val_50 = stratified_sample(frames_50, args.n_per_size)
    val_400 = stratified_sample(frames_400, args.n_per_size)
    val_all = val_50 + val_400

    val_path = out_dir / "lgps_val_150.extxyz"
    write(val_path, val_all, format="extxyz")

    lowest_50 = min(frames_50, key=lambda a: float(a.info["REF_energy"])).copy()
    lowest_50.calc = None
    md_100 = lowest_50.repeat((2, 1, 1))
    md_path = out_dir / "lgps_md_100.cif"
    write(md_path, md_100, format="cif")

    print(f"[PREP] files={len(extxyz_files)} skipped={skipped_files} raw_frames={total_read}")
    print(f"[PREP] dedup={duplicates} missing_labels={missing_labels} unique={len(seen_keys)}")
    print(f"[PREP] N=50: {len(frames_50)} | N=400: {len(frames_400)} | val={len(val_all)}")
    print(f"[OUT ] val_150 -> {val_path}")
    print(
        f"[OUT ] md_100  -> {md_path} "
        f"(natoms={len(md_100)}, E50_min={lowest_50.info['REF_energy']:.4f} eV)"
    )


if __name__ == "__main__":
    main()
