#!/usr/bin/env python3
"""Stage 4 (Day 2): Anti-forgetting fine-tuning script for MACE-OMAT-0.

Fixes two defects of the Stage 3 single-composition fine-tuning (s3_02_train_models.py):
  (a) Element table truncation causing ValueError: Z is not in list on unseen Z (Si=14, Cl=17, La=57).
  (b) Unconstrained full-parameter fine-tuning causing cross-material catastrophic forgetting.

Modes (--mode):
  - baseline_fullz : Full foundation atomic_numbers + --E0s=foundation; same lr/epochs/weight as Stage 3.
  - low_lr_short   : Full foundation atomic_numbers + --E0s=foundation + lr=1e-4, epochs=25, patience=8, forces_weight=10.0.
  - replay_mix     : Full foundation atomic_numbers + --E0s=foundation + replay data (--pt-train-file with
                     --multiheads_finetuning when supported by mace.cli.run_train, or --replay-file mixed into train).

Each mode writes strictly to <out-root>/<mode>/ without touching any upstream files.
Supports --dry-run to inspect CLI flag support, foundation element table, and the exact command before training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REQUIRED_BENCHMARK_ZS = {
    3: "Li",
    8: "O",
    14: "Si",
    15: "P",
    16: "S",
    17: "Cl",
    32: "Ge",
    40: "Zr",
    57: "La",
}

MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "baseline_fullz": {
        "lr": 0.0005,
        "max_num_epochs": 60,
        "patience": 15,
        "forces_weight": 100.0,
        "energy_weight": 1.0,
        "batch_size": 2,
        "valid_batch_size": 2,
        "ema_decay": 0.99,
    },
    "low_lr_short": {
        "lr": 0.0001,
        "max_num_epochs": 25,
        "patience": 8,
        "forces_weight": 10.0,
        "energy_weight": 1.0,
        "batch_size": 2,
        "valid_batch_size": 2,
        "ema_decay": 0.99,
        "freeze": 1,
    },
    "replay_mix": {
        "lr": 0.0001,
        "max_num_epochs": 25,
        "patience": 8,
        "forces_weight": 10.0,
        "energy_weight": 1.0,
        "batch_size": 2,
        "valid_batch_size": 2,
        "ema_decay": 0.99,
        "freeze": None,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_mace_cli_flags(python_exe: str) -> dict[str, Any]:
    """Run `python -m mace.cli.run_train --help` and detect supported flags verbatim."""
    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    proc = subprocess.run(
        [python_exe, "-m", "mace.cli.run_train", "--help"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        return {
            "ok": False,
            "returncode": proc.returncode,
            "error": help_text.strip()[:1200],
            "flags": {},
        }

    def _find_flag(*candidates: str) -> str | None:
        for c in candidates:
            if re.search(rf"(?<![\w-]){re.escape(c)}(?![\w-])", help_text):
                return c
        return None

    return {
        "ok": True,
        "returncode": 0,
        "flags": {
            "foundation_model_elements": _find_flag("--foundation_model_elements", "--foundation-model-elements"),
            "freeze": _find_flag("--freeze"),
            "atomic_numbers": _find_flag("--atomic_numbers", "--atomic-numbers"),
            "E0s": _find_flag("--E0s"),
            "foundation_model": _find_flag("--foundation_model", "--foundation-model"),
            "multiheads_finetuning": _find_flag("--multiheads_finetuning", "--multiheads-finetuning"),
            "pt_train_file": _find_flag("--pt_train_file", "--pt-train-file"),
            "num_samples_pt": _find_flag("--num_samples_pt", "--num-samples-pt"),
            "foundation_head": _find_flag("--foundation_head", "--foundation-head"),
            "heads": _find_flag("--heads"),
            "replay_weight": _find_flag("--foundation_model_readout"),
        },
    }


def extract_atomic_numbers_from_model_obj(model_obj: Any) -> list[int]:
    """Extract sorted atomic numbers list from a loaded MACE model object."""
    if hasattr(model_obj, "atomic_numbers"):
        raw = model_obj.atomic_numbers
        zs = [int(x) for x in (raw.tolist() if hasattr(raw, "tolist") else raw)]
        if zs:
            return sorted(set(zs))
    if hasattr(model_obj, "z_table") and hasattr(model_obj.z_table, "zs"):
        zs = [int(x) for x in model_obj.z_table.zs]
        if zs:
            return sorted(set(zs))
    raise ValueError("Cannot locate atomic_numbers or z_table.zs on foundation model object.")


def load_foundation_atomic_numbers(foundation_model: str, atomic_numbers_json: Path | None) -> tuple[list[int], str]:
    """Read full atomic_numbers without truncation from JSON override, local .model, or cached mace_mp tag."""
    if atomic_numbers_json is not None:
        data = json.loads(atomic_numbers_json.read_text(encoding="utf-8"))
        zs = sorted({int(x) for x in data})
        return zs, f"json:{atomic_numbers_json}"

    import torch

    p = Path(foundation_model).expanduser()
    if p.exists() and p.is_file():
        obj = torch.load(str(p), map_location="cpu")
        return extract_atomic_numbers_from_model_obj(obj), f"file:{p.resolve()}"

    from mace.calculators import mace_mp

    calc = mace_mp(model=foundation_model, dispersion=False, default_dtype="float32", device="cpu")
    model_obj = calc.models[0] if hasattr(calc, "models") and calc.models else calc
    zs = extract_atomic_numbers_from_model_obj(model_obj)
    return zs, f"mace_mp:{foundation_model}"


def build_mixed_train_file(
    train_file: Path,
    replay_file: Path,
    out_path: Path,
    replay_count: int,
    seed: int,
) -> dict[str, Any]:
    """Write a combined train + sampled replay extxyz inside out_path without modifying inputs."""
    from ase import Atoms
    from ase.io import read, write

    def _read_list(path: Path) -> list[Atoms]:
        data = read(str(path), index=":")
        return [data] if isinstance(data, Atoms) else list(data)

    base_frames = _read_list(train_file)
    replay_frames = _read_list(replay_file)
    rng = random.Random(seed)
    if 0 < replay_count < len(replay_frames):
        sampled = rng.sample(replay_frames, replay_count)
    else:
        sampled = list(replay_frames)

    mixed = list(base_frames) + sampled
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write(str(out_path), mixed, format="extxyz")
    return {
        "base_frames": len(base_frames),
        "replay_pool_frames": len(replay_frames),
        "replay_sampled_frames": len(sampled),
        "mixed_total_frames": len(mixed),
        "mixed_train_file": str(out_path),
    }


def build_train_command(
    args: argparse.Namespace,
    python_exe: str,
    out_dir: Path,
    train_file: Path,
    atomic_numbers: list[int] | None,
    cli_probe: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Construct the exact `mace.cli.run_train` command line for the chosen mode."""
    defaults = MODE_DEFAULTS[args.mode]
    lr = args.lr if args.lr is not None else defaults["lr"]
    epochs = args.max_num_epochs if args.max_num_epochs is not None else defaults["max_num_epochs"]
    patience = args.patience if args.patience is not None else defaults["patience"]
    forces_weight = args.forces_weight if args.forces_weight is not None else defaults["forces_weight"]
    energy_weight = args.energy_weight if args.energy_weight is not None else defaults["energy_weight"]
    run_name = f"s4_{args.mode}"
    flags = cli_probe.get("flags", {})

    cmd = [
        python_exe,
        "-m", "mace.cli.run_train",
        f"--name={run_name}",
        f"--train_file={train_file}",
        f"--valid_file={args.val_file}",
        f"--foundation_model={args.foundation_model}",
        "--default_dtype=float32",
        f"--energy_key={args.energy_key}",
        f"--forces_key={args.forces_key}",
        f"--lr={lr}",
        f"--forces_weight={forces_weight}",
        f"--energy_weight={energy_weight}",
        f"--batch_size={defaults['batch_size']}",
        f"--valid_batch_size={defaults['valid_batch_size']}",
        f"--max_num_epochs={epochs}",
        f"--patience={patience}",
        "--ema",
        f"--ema_decay={defaults['ema_decay']}",
        "--amsgrad",
        f"--device={args.device}",
        f"--seed={args.seed}",
        "--E0s=foundation",
        f"--model_dir={out_dir / 'models'}",
        f"--log_dir={out_dir / 'logs'}",
        f"--checkpoints_dir={out_dir / 'checkpoints'}",
        f"--results_dir={out_dir / 'results'}",
    ]

    fme_flag = flags.get("foundation_model_elements")
    if fme_flag:
        cmd.append(f"{fme_flag}=True")
        element_strategy = f"{fme_flag}=True"
    elif atomic_numbers is not None:
        z_flag = flags.get("atomic_numbers") or "--atomic_numbers"
        cmd.append(f"{z_flag}={json.dumps(atomic_numbers)}")
        element_strategy = f"{z_flag} (n={len(atomic_numbers)})"
    else:
        element_strategy = "MISSING"

    freeze_val = args.freeze if args.freeze is not None else defaults.get("freeze")
    freeze_flag = flags.get("freeze")
    if freeze_val is not None and freeze_val != 0:
        if freeze_flag:
            cmd.append(f"{freeze_flag}={freeze_val}")
        elif not args.dry_run:
            raise RuntimeError("Requested --freeze but installed mace.cli.run_train lacks --freeze flag.")

    replay_info: dict[str, Any] = {"strategy": "none"}
    if args.mode == "replay_mix":
        mh_flag = flags.get("multiheads_finetuning")
        pt_flag = flags.get("pt_train_file")
        if args.pt_train_file is not None:
            if cli_probe.get("ok") and (not mh_flag or not pt_flag):
                missing = []
                if not mh_flag:
                    missing.append("--multiheads_finetuning")
                if not pt_flag:
                    missing.append("--pt_train_file")
                raise RuntimeError(
                    "Installed mace.cli.run_train does not support required multihead replay flags: "
                    + ", ".join(missing)
                    + ". Refusing to silently fall back."
                )
            cmd.append(f"{mh_flag or '--multiheads_finetuning'}=True")
            cmd.append(f"{pt_flag or '--pt_train_file'}={args.pt_train_file}")
            if args.num_samples_pt is not None and flags.get("num_samples_pt"):
                cmd.append(f"{flags['num_samples_pt']}={args.num_samples_pt}")
            replay_info = {
                "strategy": "multiheads_pt_train_file",
                "pt_train_file": str(args.pt_train_file),
                "multiheads_flag": mh_flag or "--multiheads_finetuning",
                "pt_flag": pt_flag or "--pt_train_file",
                "num_samples_pt": args.num_samples_pt,
            }
        elif args.replay_file is not None:
            replay_info = {
                "strategy": "mixed_replay_extxyz",
                "replay_file": str(args.replay_file),
                "replay_count": args.replay_count,
                "multiheads_supported": bool(mh_flag and pt_flag),
            }
        else:
            msg = (
                "mode=replay_mix requires either --pt-train-file (native MACE multihead replay) "
                "or --replay-file (explicit replay extxyz to mix into train_file)."
            )
            if args.dry_run:
                replay_info = {
                    "strategy": "UNSPECIFIED_DRY_RUN",
                    "note": msg,
                    "multiheads_supported": bool(mh_flag and pt_flag),
                }
            else:
                raise ValueError(msg)

    hyper = {
        "lr": lr,
        "max_num_epochs": epochs,
        "patience": patience,
        "forces_weight": forces_weight,
        "energy_weight": energy_weight,
        "batch_size": defaults["batch_size"],
        "valid_batch_size": defaults["valid_batch_size"],
        "ema_decay": defaults["ema_decay"],
        "freeze": freeze_val,
        "element_strategy": element_strategy,
        "seed": args.seed,
        "device": args.device,
    }
    return cmd, {"run_name": run_name, "hyperparams": hyper, "replay": replay_info}


def check_benchmark_elements(atomic_numbers: list[int] | None) -> dict[str, Any]:
    if atomic_numbers is None:
        return {"checked": False, "missing": list(REQUIRED_BENCHMARK_ZS.items())}
    z_set = set(atomic_numbers)
    missing = {str(z): sym for z, sym in REQUIRED_BENCHMARK_ZS.items() if z not in z_set}
    return {
        "checked": True,
        "n_elements": len(atomic_numbers),
        "z_min": min(atomic_numbers) if atomic_numbers else None,
        "z_max": max(atomic_numbers) if atomic_numbers else None,
        "z_head": atomic_numbers[:10],
        "z_tail": atomic_numbers[-10:],
        "all_benchmark_zs_present": len(missing) == 0,
        "missing_benchmark_zs": missing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 anti-forgetting MACE-OMAT-0 fine-tuning.")
    parser.add_argument(
        "--mode",
        choices=("baseline_fullz", "low_lr_short", "replay_mix"),
        required=True,
        help="Ablation mode; outputs go to <out-root>/<mode>/.",
    )
    parser.add_argument("--project-root", type=Path, default=Path.home() / "dmy")
    parser.add_argument("--foundation-model", default="medium-omat-0", help="Foundation tag or local .model path.")
    parser.add_argument("--atomic-numbers-json", type=Path, default=None, help="Optional JSON list of Z to avoid loading foundation in dry-run.")
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--replay-file", type=Path, default=None, help="Optional extxyz replay frames (mixed into train copy).")
    parser.add_argument("--replay-count", type=int, default=0, help="0 means use all frames from --replay-file.")
    parser.add_argument("--pt-train-file", type=Path, default=None, help="Native MACE multihead replay extxyz.")
    parser.add_argument("--num-samples-pt", type=int, default=None, help="Optional --num_samples_pt for multihead replay.")
    parser.add_argument("--energy-key", default="REF_energy")
    parser.add_argument("--forces-key", default="REF_forces")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-num-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--forces-weight", type=float, default=None)
    parser.add_argument("--energy-weight", type=float, default=None)
    parser.add_argument("--freeze", type=int, default=None, help="Freeze layers 1..N (default: 1 for low_lr_short, None for baseline_fullz).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python-exe", default=sys.executable)
    parser.add_argument("--out-root", type=Path, default=Path(__file__).resolve().parent / "out_stage4_ft")
    parser.add_argument("--dry-run", action="store_true", help="Probe CLI and print planned command without training.")
    args = parser.parse_args()

    project_root = args.project_root.expanduser().resolve()
    args.train_file = (args.train_file or (project_root / "data/processed/stage3_ft/train_liqbc_n50.extxyz")).expanduser()
    args.val_file = (args.val_file or (project_root / "data/processed/stage3_ft/val_liqbc_n50.extxyz")).expanduser()
    if args.replay_file is not None:
        args.replay_file = args.replay_file.expanduser()
    if args.pt_train_file is not None:
        args.pt_train_file = args.pt_train_file.expanduser()

    out_dir = args.out_root.expanduser().resolve() / args.mode
    if not args.dry_run:
        for sub in ("models", "logs", "checkpoints", "results"):
            (out_dir / sub).mkdir(parents=True, exist_ok=True)

    cli_probe = probe_mace_cli_flags(args.python_exe)
    if not args.dry_run and not cli_probe["ok"]:
        raise RuntimeError(f"mace.cli.run_train --help failed: {cli_probe['error']}")

    atomic_numbers: list[int] | None = None
    z_source = "SKIPPED (using --foundation_model_elements=True)"
    z_error: str | None = None
    if not cli_probe.get("flags", {}).get("foundation_model_elements") or args.atomic_numbers_json is not None:
        try:
            atomic_numbers, z_source = load_foundation_atomic_numbers(args.foundation_model, args.atomic_numbers_json)
        except Exception as exc:
            if not args.dry_run:
                raise
            z_error = f"{type(exc).__name__}: {exc}"

    effective_train_file = args.train_file
    mix_stats: dict[str, Any] | None = None
    if args.mode == "replay_mix" and args.pt_train_file is None and args.replay_file is not None:
        mixed_path = out_dir / "data" / "train_with_replay.extxyz"
        if args.dry_run:
            effective_train_file = mixed_path
            mix_stats = {"planned_mixed_train_file": str(mixed_path), "replay_file": str(args.replay_file), "replay_count": args.replay_count}
        else:
            mix_stats = build_mixed_train_file(args.train_file, args.replay_file, mixed_path, args.replay_count, args.seed)
            effective_train_file = mixed_path

    cmd, meta = build_train_command(args, args.python_exe, out_dir, effective_train_file, atomic_numbers, cli_probe)
    z_check = check_benchmark_elements(atomic_numbers)

    report = {
        "mode": args.mode,
        "dry_run": args.dry_run,
        "out_dir": str(out_dir),
        "foundation_model": args.foundation_model,
        "atomic_numbers_source": z_source,
        "atomic_numbers_error": z_error,
        "atomic_numbers_check": z_check,
        "cli_probe": cli_probe,
        "mix_stats": mix_stats,
        **meta,
        "command": cmd,
    }

    print(f"=== Stage 4 MACE Anti-Forgetting FT [{args.mode}] dry_run={args.dry_run} ===", flush=True)
    print(f"out_dir             : {out_dir}", flush=True)
    print(f"cli_probe.ok        : {cli_probe['ok']}", flush=True)
    if cli_probe["ok"]:
        for k, v in cli_probe["flags"].items():
            print(f"  flag {k:<22}: {v}", flush=True)
    else:
        print(f"  cli_probe.error   : {cli_probe['error']}", flush=True)
    print(f"atomic_numbers src  : {z_source}", flush=True)
    if z_check["checked"]:
        print(
            f"atomic_numbers len  : {z_check['n_elements']} "
            f"(min={z_check['z_min']}, max={z_check['z_max']}, "
            f"all_benchmark_zs_present={z_check['all_benchmark_zs_present']})",
            flush=True,
        )
        if z_check["missing_benchmark_zs"]:
            print(f"  MISSING benchmark Z: {z_check['missing_benchmark_zs']}", flush=True)
    elif z_error:
        print(f"  load error        : {z_error}", flush=True)
    print(f"replay              : {json.dumps(meta['replay'], ensure_ascii=False)}", flush=True)
    print("command:", flush=True)
    print("  " + " ".join(cmd), flush=True)

    if args.dry_run:
        return

    if not args.train_file.exists():
        raise FileNotFoundError(f"Training file not found: {args.train_file}")
    if not args.val_file.exists():
        raise FileNotFoundError(f"Validation file not found: {args.val_file}")

    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env.setdefault("PYTHONNOUSERSITE", "1")
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)

    cands = [p for p in (out_dir / "models").glob(f"{meta['run_name']}*.model") if "compiled" not in p.name]
    if not cands:
        cands = list((out_dir / "models").glob(f"{meta['run_name']}*.model"))
    if not cands:
        raise FileNotFoundError(f"No trained .model found under {out_dir / 'models'}")
    best = max(cands, key=lambda p: p.stat().st_mtime)

    report["status"] = "TRAINED"
    report["elapsed_min"] = elapsed_min
    report["checkpoint"] = str(best)
    report["checkpoint_sha256"] = sha256_file(best)
    meta_path = out_dir / "stage4_ft_meta.json"
    meta_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[S4-FT] DONE {args.mode} | {elapsed_min:.2f} min | ckpt={best} | meta={meta_path}", flush=True)


if __name__ == "__main__":
    main()
