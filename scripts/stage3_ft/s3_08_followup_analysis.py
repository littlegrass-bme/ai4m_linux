#!/usr/bin/env python3
"""Audit legacy stacking and analyze archived and matched LGPS trajectories."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase.io import iread, read, write
from ase.io.trajectory import Trajectory
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

import s3_config as cfg
from s3_05_parallel_comm import _load_mod
from s3_07_followup_md import GROUPS, save_json

WINDOWS = ((5, 15), (3, 10), (10, 20))
LAMBDAS = (1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0)


def write_csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    tmp.replace(path)


def match_sources(frames, prep):
    """Match full structures and forces after using the legacy dedup key as an index."""
    targets = {}
    for index, frame in enumerate(frames):
        key = prep.frame_dedup_key(frame, float(frame.info["REF_energy"]))
        targets.setdefault(key, []).append(index)
    sources = [set() for _ in frames]
    for source in sorted(cfg.RAW_LGPS_DIR.rglob("*.extxyz")):
        parent = source.parent.relative_to(cfg.RAW_LGPS_DIR).as_posix()
        for raw in iread(source):
            energy, forces = prep.extract_reference_labels(raw)
            if energy is None or forces is None:
                continue
            for index in targets.get(prep.frame_dedup_key(raw, float(energy)), ()):
                frame = frames[index]
                if (np.array_equal(frame.numbers, raw.numbers)
                    and np.allclose(frame.positions, raw.positions, atol=1e-7, rtol=0)
                    and np.allclose(frame.cell, raw.cell, atol=1e-7, rtol=0)
                    and np.allclose(frame.arrays["REF_forces"], forces, atol=1e-6, rtol=0)):
                    sources[index].add(parent)
    return sources


def source_components(sources):
    """Keep duplicates that occur in several source directories in one fold."""
    labels = np.arange(len(sources))
    representing = {}
    for index, directories in enumerate(sources):
        for directory in sorted(directories):
            other = representing.setdefault(directory, index)
            labels[labels == labels[other]] = labels[index]
    return labels


def audit(output):
    prep = _load_mod("followup_prep", cfg.SCRIPTS_ROOT / "01_prepare_lgps.py")
    stack = _load_mod("followup_stack", cfg.S3_SCRIPTS_DIR / "s3_04_select_and_stack.py")
    evaluate = _load_mod("followup_eval", cfg.S3_SCRIPTS_DIR / "s3_03_eval_ft_offline.py")
    frames = list(iread(cfg.VAL_LGPS_150))
    sizes = np.array([len(f) for f in frames])
    raw_forces = np.concatenate([f.arrays["REF_forces"] for f in frames])
    li = np.concatenate([f.numbers for f in frames]) == 3
    index_by_atom = np.repeat(np.arange(len(frames)), sizes)
    cache = cfg.S3_RUNS_DIR / "offline_eval/lgps"
    predictions = {}
    for tag in GROUPS["three"]:
        with np.load(cache / f"pred_{tag}.npz") as data:
            np.testing.assert_array_equal(data["frame_lengths"], sizes)
            np.testing.assert_array_equal(data["li_mask"], li)
            np.testing.assert_allclose(data["ref_forces_all"], raw_forces, rtol=0, atol=1e-6)
            predictions[tag] = np.asarray(data["pred_forces_all"], dtype=np.float64)

    energy = np.array([f.info["REF_energy"] for f in frames]) / sizes
    strata = np.zeros(len(frames), dtype=int)
    for group, size in enumerate(np.unique(sizes)):
        idx = np.flatnonzero(sizes == size)
        for band, subset in enumerate(np.array_split(idx[np.argsort(energy[idx])], 5)):
            strata[subset] = group * 5 + band
    provenance = match_sources(frames, prep)
    components = source_components(provenance)
    grouped = all(provenance) and len(np.unique(components)) >= 5

    def split(frames_idx, count):
        features = np.zeros(len(frames_idx))
        labels = strata[frames_idx]
        if np.min(np.unique(labels, return_counts=True)[1]) < count:
            labels = sizes[frames_idx]
        if grouped:
            split_groups = components[frames_idx]
            splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=42)
            partitions = splitter.split(features, labels, split_groups)
        else:
            splitter = StratifiedKFold(n_splits=count, shuffle=True, random_state=42)
            partitions = splitter.split(features, labels)
        for fit, held in partitions:
            if grouped:
                assert not set(split_groups[fit]).intersection(split_groups[held])
            yield frames_idx[fit], frames_idx[held]

    outer = list(split(np.arange(len(frames)), 5))
    fold_by_frame = np.full(len(frames), -1)
    for fold, (_, held) in enumerate(outer):
        assert np.all(fold_by_frame[held] == -1)
        fold_by_frame[held] = fold
    assert np.all(fold_by_frame >= 0)
    write_csv(output / "fold_assignments.csv",
              ["frame", "n_atoms", "energy_eV_per_atom", "outer_fold", "source_directories"],
              zip(range(len(frames)), sizes, energy, fold_by_frame,
                  (";".join(sorted(src)) for src in provenance)))
    report = {"split": "source-directory grouped" if grouped else "whole-frame stratified",
              "source_matched_frames": sum(bool(p) for p in provenance),
              "source_components": len(np.unique(components)),
              "limitation": ("Source-directory grouping is a provenance proxy. Cross-directory temporal "
                             "dependence may remain." if grouped else
                             "Source directories could not be grouped for all frames. Temporal dependence may remain."),
              "groups": {}}
    for group, fixed_weights in GROUPS.items():
        pred = np.stack([predictions[tag] for tag in fixed_weights])
        fixed = np.einsum("k,kij->ij", list(fixed_weights.values()), pred)
        oof = np.empty_like(fixed)

        def atom_mask(frame_indices):
            return np.isin(index_by_atom, frame_indices)

        def fit(mask, lam):
            return stack.fit_bounded_convex_ridge_stacking(
                list(pred[:, mask & li]), raw_forces[mask & li], list(pred[:, mask]), raw_forces[mask],
                l2_lambda=lam, min_weight=0.15,
            )

        fold_results = []
        for fold, (train, held) in enumerate(outer):
            train_mask, held_mask = atom_mask(train), atom_mask(held)
            inner = min(4, len(np.unique(components[train]))) if grouped else 4
            lam = LAMBDAS[0]
            if len(pred) > 1 and inner >= 2:
                scores = np.zeros(len(LAMBDAS))
                for inner_fit, inner_test in split(train, inner):
                    fit_mask, test_mask = atom_mask(inner_fit), atom_mask(inner_test) & li
                    for j, candidate in enumerate(LAMBDAS):
                        residual = np.einsum("k,kij->ij", fit(fit_mask, candidate), pred[:, test_mask])
                        scores[j] += np.square(residual - raw_forces[test_mask]).sum()
                lam = LAMBDAS[np.argmin(scores)]
            weights = fit(train_mask, lam)
            oof[held_mask] = np.einsum("k,kij->ij", weights, pred[:, held_mask])
            fold_results.append({"fold": fold, "lambda": lam, "weights": dict(zip(fixed_weights, weights.tolist())),
                                 "held_frames": len(held)})
        report["groups"][group] = {
            "historical_fixed_weights_metrics": evaluate.compute_tail_metrics(raw_forces, fixed, raw_forces[li], fixed[li]),
            "nested_oof_metrics": evaluate.compute_tail_metrics(raw_forces, oof, raw_forces[li], oof[li]),
            "folds": fold_results,
        }
    save_json(output / "stacking_audit.json", report)


def read_positions(trajectory, diagnostic):
    with diagnostic.open() as stream:
        times = np.array([float(row["time_ps"]) for row in csv.DictReader(stream)])
    with Trajectory(trajectory) as tr:
        initial, final = tr[0], tr[-1]
        cell = initial.cell.array
        if not np.allclose(cell @ cell.T, np.diag(initial.cell.lengths() ** 2)):
            raise ValueError("Expected an orthorhombic LGPS cell")
        coordinates = []
        for frame in tr:
            if not (np.array_equal(frame.numbers, initial.numbers) and np.allclose(frame.cell, cell)):
                raise ValueError("Atom ordering or cell changed")
            coordinates.append(frame.get_scaled_positions(wrap=True))
    frac = np.asarray(coordinates)
    if len(times) != len(frac) or not np.allclose(np.diff(times), 0.05):
        raise ValueError("Expected aligned trajectory and diagnostic samples every 0.05 ps")
    if not np.isfinite(frac).all():
        raise ValueError("Non-finite trajectory coordinates")
    jumps = np.diff(frac, axis=0)
    jumps -= np.rint(jumps)
    positions = np.concatenate([np.zeros_like(frac[:1]), np.cumsum(jumps, axis=0)]) @ cell
    positions -= np.average(positions, axis=1, weights=initial.get_masses())[:, None]
    positions = positions @ (cell / initial.cell.lengths()[:, None]).T
    return times, frac, positions, initial, final


def fit_msd(positions, numbers, max_lag=400):
    li = numbers == 3
    count = min(max_lag, len(positions) - 1)
    lag = np.arange(count + 1) * 0.05
    msd = np.zeros((count + 1, 4))
    for index in range(1, count + 1):
        delta2 = np.square(positions[index:] - positions[:-index])
        li_xyz = delta2[:, li].mean(axis=(0, 1))
        msd[index] = [li_xyz.sum(), li_xyz[:2].sum(), li_xyz[2], delta2[:, ~li].sum(axis=2).mean()]
    result = {}
    for column, (quantity, denominator) in enumerate(zip(("D_3D", "D_ab", "D_c"), (6, 4, 2))):
        fits = []
        for lower, upper in WINDOWS:
            mask = (lag >= lower) & (lag <= upper)
            if lag[-1] < upper or mask.sum() < 3:
                fits.append(None)
                continue
            slope = np.polyfit(lag[mask], msd[mask, column], 1)[0]
            fits.append(float(slope * 1e-4 / denominator))
        main = fits[0]
        stable = main is not None and main > 0 and all(
            value is not None and value > 0 and abs(value - main) <= 0.25 * main for value in fits[1:]
        )
        result[quantity] = {"cm2_s": main, "windows_cm2_s": fits, "window_stable": stable}
    return lag, msd, result


def rdf(frac, atoms):
    edges = np.linspace(0, 4.0, 81)
    volume = 4 / 3 * np.pi * np.diff(edges ** 3)
    numbers = atoms.numbers
    curves = []
    for first, second in ((3, 16), (15, 16), (32, 16)):
        a, b = numbers == first, numbers == second
        delta = frac[:, a, None, :] - frac[:, None, b, :]
        delta -= np.rint(delta)
        distances = np.linalg.norm(delta @ atoms.cell.array, axis=-1)
        count = np.histogram(distances, bins=edges)[0]
        curves.append(count / (len(frac) * a.sum() * b.sum() * volume / atoms.cell.volume))
    return (edges[1:] + edges[:-1]) / 2, curves


def analyze_one(label, trajectory, diagnostic, output, metadata):
    times, frac, xyz, first, last = read_positions(trajectory, diagnostic)
    production = times >= 10
    subsets = {f"prefix_{stop}ps": production & (times <= stop)
               for stop in (50, 75, 100) if times[-1] >= stop}
    if times[-1] >= 100:
        for block, (start, stop) in enumerate(((10, 40), (40, 70), (70, 100)), start=1):
            subsets[f"block_{block}"] = (times >= start) & (times < stop if stop < 100 else times <= stop)
    destination = output / label
    destination.mkdir(exist_ok=True)
    result = {}
    for subset, mask in subsets.items():
        lags, msd, result[subset] = fit_msd(xyz[mask], first.numbers)
        write_csv(destination / f"{subset}_msd.csv",
                  ["lag_ps", "Li_3D_A2", "Li_ab_A2", "Li_c_A2", "host_3D_A2"], np.column_stack((lags, msd)))
        r, curves = rdf(frac[mask][::5], first)
        write_csv(destination / f"{subset}_rdf.csv", ["r_A", "Li-S", "P-S", "Ge-S"], np.column_stack((r, *curves)))
    write(destination / "initial.extxyz", first, write_results=False)
    write(destination / "final.extxyz", last, write_results=False)
    record = {"label": label, "trajectory": str(trajectory), "samples": len(times),
              "duration_ps": float(times[-1]), "metadata": metadata, "diffusion": result}
    save_json(destination / "diffusion.json", record)
    return record


def analyze(root, output):
    records = []
    for temp in (900, 1100):
        for group, old in (("single", "s3_ft_single"), ("three", "s3_ft_committee")):
            src = cfg.S3_RUNS_DIR / "md" / old
            records.append(analyze_one(f"legacy_{temp}K_{group}", src / f"md_{temp}K.traj",
                                       src / f"diag_{temp}K.csv", output, {"protocol": "legacy"}))
    for status in sorted(root.glob("*K/*/seed_*/status.json")):
        meta = json.loads(status.read_text())
        if meta["status"] != "complete" or meta["steps"] != 50000:
            continue
        src = status.parent
        label = f"{meta['temperature_K']}K_{meta['group']}_seed{meta['seed']}"
        records.append(analyze_one(label, src / "md.traj", src / "diag.csv", output, meta))
    fields = ["run", "window", "D_3D_cm2_s", "D_ab_cm2_s", "D_c_cm2_s",
              "D_3D_stable", "D_ab_stable", "D_c_stable", "seconds_per_ps"]
    rows = []
    for record in records:
        meta = record["metadata"]
        for subset, values in record["diffusion"].items():
            rows.append([record["label"], subset, *[v["cm2_s"] for v in values.values()],
                         *[v["window_stable"] for v in values.values()],
                         meta["wall_seconds"] / record["duration_ps"] if "wall_seconds" in meta else None])
    write_csv(output / "comparison.csv", fields, rows)
    matched = {
        (r["metadata"]["temperature_K"], r["metadata"]["seed"], r["metadata"]["group"]): r
        for r in records if "seed" in r["metadata"]
    }
    comparisons = []
    for temperature, seed in sorted({(t, s) for t, s, _ in matched}):
        baseline = matched.get((temperature, seed, "single"))
        if baseline is None:
            continue
        for group in ("two", "three"):
            candidate = matched.get((temperature, seed, group))
            if candidate is None:
                continue
            base_d = baseline["diffusion"]["prefix_100ps"]
            model_d = candidate["diffusion"]["prefix_100ps"]
            for quantity, values in model_d.items():
                reference = base_d[quantity]["cm2_s"]
                delta = values["cm2_s"] / reference - 1 if reference and reference > 0 else None
                comparisons.append({"temperature_K": temperature, "seed": seed, "group": group,
                                    "quantity": quantity, "relative_difference": delta,
                                    "both_window_stable": values["window_stable"] and base_d[quantity]["window_stable"]})
    repeated = []
    for quantity in ("D_3D", "D_ab", "D_c"):
        pairs = [item for item in comparisons if item["temperature_K"] == 1100
                 and item["group"] == "three" and item["quantity"] == quantity]
        deltas = [item["relative_difference"] for item in pairs]
        if (len(pairs) >= 2 and all(item["both_window_stable"] for item in pairs)
            and (all(delta is not None and delta > 0.20 for delta in deltas)
                 or all(delta is not None and delta < -0.20 for delta in deltas))):
            repeated.append(quantity)
    save_json(output / "matched_comparisons.json",
              {"paired_differences": comparisons, "repeated_window_stable_over_20pct": repeated})
    lines = [
        "# LGPS 同协议扩散对照", "",
        "扩散系数单位为 10⁻⁵ cm²/s。正式轨迹保留 100 ps，其中 90 ps 用于分析。", "",
        "| 温度 (K) | 种子 | 模型 | 总扩散 | ab | c | 秒/ps | 对窗口敏感的分量 |",
        "|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for (temp, seed, group), record in sorted(matched.items()):
        result = record["diffusion"]["prefix_100ps"]
        values = [f"{entry['cm2_s'] * 1e5:.2f}" if entry["cm2_s"] is not None else "未估计"
                  for entry in result.values()]
        sensitive = "、".join(name for name, entry in result.items() if not entry["window_stable"]) or "无"
        seconds_per_ps = record["metadata"]["wall_seconds"] / record["duration_ps"]
        lines.append(f"| {temp} | {seed} | {group} | {' | '.join(values)} | {seconds_per_ps:.1f} | {sensitive} |")
    lines += ["", f"已完成并纳入分析的同协议轨迹共 {len(matched)} 条。"]
    if repeated:
        lines.append("1100 K 三模型与 ORB-v3 的差异在独立种子下同向、超过 20% 且对窗口稳定的分量为 "
                     + "、".join(repeated) + "。")
    else:
        lines.append("目前尚未确认 1100 K 差异同时满足独立种子同向、差值超过 20% 和窗口稳定三项判据。")
    lines += ["", "旧轨迹的截取结果、分块结果和各窗口拟合值见 comparison.csv 与各组 diffusion.json。"]
    temp_report = output / "summary.tmp"
    temp_report.write_text("\n".join(lines) + "\n")
    temp_report.replace(output / "summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "analyze"))
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    output = args.run / "analysis"
    output.mkdir(exist_ok=True)
    if args.command == "audit":
        audit(output)
    else:
        analyze(args.run, output)


if __name__ == "__main__":
    main()
