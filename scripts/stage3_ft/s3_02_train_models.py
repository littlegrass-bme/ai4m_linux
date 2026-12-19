#!/usr/bin/env python3
"""Cross-environment fine-tuning dispatcher (#8, #9, #2, #11; #7 kept as zero-shot anchor)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_config as cfg


def train_mace_cli(
    model_name: str,
    foundation_tag: str,
    train_file: Path,
    val_file: Path,
    out_dir: Path,
    epochs: int,
    patience: int,
    cli_audit: dict[str, Any],
) -> dict[str, Any]:
    """Fine-tune MACE-OMAT-0 or MACE-MPA-0 preserving pretrained E0s and 100:1 force weight."""
    for sub in ("models", "logs", "checkpoints", "results"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    run_name = f"ft_{model_name}"
    base_key = "mace_omat0" if model_name == "mace_omat0_rand" else model_name
    env_name = cfg.TOP5_REGISTRY.get(base_key, {}).get("env", "mlip_ts")
    mace_flags = cli_audit.get(f"mace_cli_{env_name}", {})

    cmd = [
        "-m", "mace.cli.run_train",
        f"--name={run_name}",
        f"--train_file={train_file}",
        f"--valid_file={val_file}",
        f"--foundation_model={foundation_tag}",
        "--default_dtype=float32",
        "--energy_key=REF_energy",
        "--forces_key=REF_forces",
        "--lr=0.0005",
        "--forces_weight=100.0",
        "--energy_weight=1.0",
        "--batch_size=2",
        "--valid_batch_size=2",
        f"--max_num_epochs={epochs}",
        f"--patience={patience}",
        "--ema",
        "--ema_decay=0.99",
        "--amsgrad",
        "--device=cuda",
        "--seed=42",
        f"--model_dir={out_dir / 'models'}",
        f"--log_dir={out_dir / 'logs'}",
        f"--checkpoints_dir={out_dir / 'checkpoints'}",
        f"--results_dir={out_dir / 'results'}",
    ]
    # Single-composition Ge2Li20P4S24: never use E0s=average (rank-deficient); preserve foundation E0s
    if mace_flags.get("supports_foundation_e0", True):
        cmd.append("--E0s=foundation")

    cfg.run_in_env(env_name, cmd, check=True)
    cands = [p for p in (out_dir / "models").glob(f"{run_name}*.model") if "compiled" not in p.name]
    if not cands:
        cands = list((out_dir / "models").glob(f"{run_name}*.model"))
    best = max(cands, key=lambda p: p.stat().st_mtime)
    return {"status": "TRAINED", "checkpoint": str(best)}


def train_sevenn_worker(train_file: Path, val_file: Path, out_dir: Path, epochs: int, patience: int) -> None:
    """Fine-tune SevenNet-MF-ompa (omat24 modal) with early layers frozen to stay within VRAM."""
    import os
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    import numpy as np
    import torch
    from ase.io import read
    from sevenn.calculator import SevenNetCalculator

    torch.set_default_dtype(torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    calc = SevenNetCalculator(model="7net-l3i5", device=device)
    model = calc.model
    train_frames = read(str(train_file), index=":")
    val_frames = read(str(val_file), index=":")

    from sevenn import _keys as KEY
    from sevenn.atom_graph_data import AtomGraphData
    try:
        from sevenn.train.dataload import unlabeled_atoms_to_graph
    except ImportError:
        from sevenn.nn.dataload import unlabeled_atoms_to_graph  # type: ignore

    # Freeze early interaction layers (0, 1) to cut VRAM & prevent catastrophic forgetting
    for name, p in model.named_parameters():
        if any(tok in name for tok in (".0.", ".1.", "0_self", "1_self", "edge_embedding", "node_embedding")):
            p.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        for p in model.parameters():
            p.requires_grad_(True)
        trainable = list(model.parameters())

    def _to_graph(a):
        d = AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(a, calc.cutoff))
        d.to(device)
        return d

    tr_data = [
        (_to_graph(a), torch.tensor(a.arrays["REF_forces"], dtype=torch.float32, device=device))
        for a in train_frames
    ]
    va_data = [
        (_to_graph(a), torch.tensor(a.arrays["REF_forces"], dtype=torch.float32, device=device))
        for a in val_frames
    ]

    opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=1e-4)
    best_val = float("inf")
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    no_imp = 0
    rng = np.random.default_rng(42)

    for _ in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        for step_i, idx in enumerate(rng.permutation(len(tr_data)), 1):
            d, tf = tr_data[int(idx)]
            out = model(d.clone())
            loss = torch.nn.functional.mse_loss(out[KEY.PRED_FORCE], tf) / 4.0
            loss.backward()
            if step_i % 4 == 0 or step_i == len(tr_data):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad()

        model.eval()
        val_sq = []
        for d, tf in va_data:
            out = model(d.clone())
            pf = out[KEY.PRED_FORCE].detach()
            val_sq.append(float(torch.mean((pf - tf) ** 2).item()))
        val_rmse = float(np.sqrt(np.mean(val_sq)) * 1000.0)
        if val_rmse < best_val:
            best_val = val_rmse
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            break

    ckpt = out_dir / "sevenn_ompa_ft.pt"
    torch.save(best_state, ckpt)
    (out_dir / "sevenn_ft_meta.json").write_text(
        json.dumps({"best_val_rmse_mev_a": round(best_val, 2), "checkpoint": str(ckpt)}),
        encoding="utf-8",
    )


def train_mattersim_worker(train_file: Path, val_file: Path, out_dir: Path, epochs: int, patience: int) -> None:
    """Single-GPU MatterSim-v1-5M fine-tuning (no DDP/NCCL, safe on vGPU)."""
    import numpy as np
    import torch
    from ase.io import read
    from mattersim.datasets.utils.build import build_dataloader
    from mattersim.forcefield.potential import Potential

    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    np.random.seed(42)

    def _load_split(fpath: Path):
        frames = read(str(fpath), index=":")
        energies, forces = [], []
        for a in frames:
            energies.append(float(a.info["REF_energy"]))
            forces.append(np.asarray(a.arrays["REF_forces"], dtype=np.float32))
        return frames, energies, forces

    tr_atoms, tr_e, tr_f = _load_split(train_file)
    va_atoms, va_e, va_f = _load_split(val_file)

    tr_loader = build_dataloader(
        tr_atoms, tr_e, tr_f, None,
        batch_size=2, shuffle=True, pin_memory=(device == "cuda"), is_distributed=False,
    )
    va_loader = build_dataloader(
        va_atoms, va_e, va_f, None,
        batch_size=2, shuffle=False, pin_memory=(device == "cuda"), is_distributed=False,
    )

    potential = Potential.from_checkpoint(
        load_path="MatterSim-v1.0.0-5M.pth",
        load_training_state=False,
        device=device,
    )
    potential.train_model(
        tr_loader,
        va_loader,
        loss=torch.nn.HuberLoss(delta=0.01),
        is_distributed=False,
        epochs=epochs,
        lr=2e-4,
        include_forces=True,
        include_stresses=False,
        force_loss_ratio=10.0,
        early_stop_patience=patience,
        save_checkpoint=True,
        save_path=str(out_dir),
        device=device,
    )
    cands = list(out_dir.rglob("*.pth"))
    if not cands:
        raise FileNotFoundError(f"No .pth saved in {out_dir}")
    best = max(cands, key=lambda p: p.stat().st_mtime)
    (out_dir / "mattersim_ft_meta.json").write_text(
        json.dumps({"checkpoint": str(best)}), encoding="utf-8"
    )


def train_mattersim_cli(train_file: Path, val_file: Path, out_dir: Path, epochs: int, patience: int = 15) -> dict[str, Any]:
    """Run single-GPU MatterSim-v1-5M fine-tuning inside mattersim2 env."""
    cfg.run_in_env(
        "mattersim2",
        [
            str(Path(__file__).resolve()),
            "--worker", "mattersim_5m",
            "--train-file", str(train_file),
            "--val-file", str(val_file),
            "--out-dir", str(out_dir),
            "--epochs", str(epochs),
            "--patience", str(patience),
        ],
        check=True,
    )
    meta_file = out_dir / "mattersim_ft_meta.json"
    return {"status": "TRAINED", **json.loads(meta_file.read_text(encoding="utf-8"))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 fine-tuning dispatcher (#8,#9,#2,#11).")
    parser.add_argument("--models", default="mace_omat0,sevenn_ompa,mace_mpa0,mattersim_5m")
    parser.add_argument("--include-random-ablation", action="store_true", default=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--skip-trained", action="store_true")
    parser.add_argument("--worker", default="")
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg.ensure_s3_dirs()
    if args.worker:
        assert args.train_file and args.val_file and args.out_dir
        if args.worker == "sevenn_ompa":
            train_sevenn_worker(args.train_file, args.val_file, args.out_dir, args.epochs, args.patience)
        elif args.worker == "mattersim_5m":
            train_mattersim_worker(args.train_file, args.val_file, args.out_dir, args.epochs, args.patience)
        return

    tr_qbc = cfg.S3_DATA_DIR / "train_liqbc_n50.extxyz"
    va_qbc = cfg.S3_DATA_DIR / "val_liqbc_n50.extxyz"
    if not tr_qbc.exists() or not va_qbc.exists():
        raise FileNotFoundError("Run s3_01_prepare_ft_splits.py first.")

    audit_path = cfg.S3_RUNS_DIR / "probe" / "cli_signature_audit.json"
    cli_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

    out_json = cfg.S3_MODELS_DIR / "train_summary.json"
    summary: dict[str, Any] = {}
    if args.skip_trained and out_json.exists():
        summary = json.loads(out_json.read_text(encoding="utf-8"))
    summary["orb_v3_omat"] = {
        "status": "ZERO_SHOT_ANCHOR",
        "elapsed_min": 0.0,
        "note": "#7 preserved as zero-shot anchor (18.47 meV/A)",
    }

    req_models = [m.strip() for m in args.models.split(",") if m.strip() and m.strip() != "orb_v3_omat"]
    for m in req_models:
        if args.skip_trained and summary.get(m, {}).get("status") == "TRAINED":
            print(f"[S3-TRAIN] {m:<14} | status=SKIPPED (already TRAINED)", flush=True)
            continue
        t0 = time.perf_counter()
        m_out = cfg.S3_MODELS_DIR / m
        try:
            if m in ("mace_omat0", "mace_mpa0"):
                tag = "medium-omat-0" if m == "mace_omat0" else "medium-mpa-0"
                res = train_mace_cli(m, tag, tr_qbc, va_qbc, m_out, args.epochs, args.patience, cli_audit)
            elif m == "sevenn_ompa":
                cfg.run_in_env(
                    "mlip_ts",
                    [
                        str(Path(__file__).resolve()),
                        "--worker", "sevenn_ompa",
                        "--train-file", str(tr_qbc),
                        "--val-file", str(va_qbc),
                        "--out-dir", str(m_out),
                        "--epochs", str(args.epochs),
                        "--patience", str(args.patience),
                    ],
                    check=True,
                )
                meta_file = m_out / "sevenn_ft_meta.json"
                res = {"status": "TRAINED", **json.loads(meta_file.read_text(encoding="utf-8"))}
            elif m == "mattersim_5m":
                res = train_mattersim_cli(tr_qbc, va_qbc, m_out, args.epochs, args.patience)
            else:
                raise ValueError(f"Unsupported fine-tune target: {m}")
            res["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
        except Exception as exc:
            res = {
                "status": "FAILED",
                "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
                "error": f"{type(exc).__name__}: {exc}",
            }
        summary[m] = res
        print(f"[S3-TRAIN] {m:<14} | status={res['status']} | {res['elapsed_min']:.1f} min", flush=True)

    if (
        args.include_random_ablation
        and (cfg.S3_DATA_DIR / "train_random_n50.extxyz").exists()
        and not (args.skip_trained and summary.get("mace_omat0_rand", {}).get("status") == "TRAINED")
    ):
        t0 = time.perf_counter()
        try:
            r_res = train_mace_cli(
                "mace_omat0_rand",
                "medium-omat-0",
                cfg.S3_DATA_DIR / "train_random_n50.extxyz",
                cfg.S3_DATA_DIR / "val_random_n50.extxyz",
                cfg.S3_MODELS_DIR / "mace_omat0_rand",
                args.epochs,
                args.patience,
                cli_audit,
            )
            r_res["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
        except Exception as exc:
            r_res = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
        summary["mace_omat0_rand"] = r_res
        print(f"[S3-TRAIN] mace_omat0_rand | status={r_res['status']}", flush=True)

    out_json = cfg.S3_MODELS_DIR / "train_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[S3-TRAIN-OUT] saved -> {out_json}")


if __name__ == "__main__":
    main()
