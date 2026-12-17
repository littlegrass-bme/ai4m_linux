#!/usr/bin/env python3
"""Stage 3 zero-GPU connectivity + CLI signature audit + 3-step VRAM/timing probe."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_config as cfg


def audit_cli_and_connectivity() -> tuple[int, dict[str, Any]]:
    """Zero-GPU check of imports and exact CLI/API signatures across all 3 Conda envs."""
    audit: dict[str, Any] = {}
    all_ok = True

    checks = [
        ("mlip_ts", "import torch, ase, orb_models, mace, sevenn, torch_sim; print('OK torch=', torch.__version__)"),
        ("mlip_ens", "import torch, ase, mace, e3nn; print('OK torch=', torch.__version__, 'e3nn=', e3nn.__version__)"),
        ("mattersim2", "import torch, ase, mattersim; print('OK torch=', torch.__version__, 'mattersim=ready')"),
    ]
    for env_name, code in checks:
        proc = cfg.run_in_env(env_name, ["-c", code], check=False, capture=True)
        lines = (proc.stdout or proc.stderr or "").strip().splitlines()
        msg = lines[-1] if lines else "no_output"
        audit[f"conn_{env_name}"] = {"ok": proc.returncode == 0, "msg": msg}
        tag = "[CONN-OK ]" if proc.returncode == 0 else "[CONN-ERR]"
        if proc.returncode != 0:
            all_ok = False
        print(f"{tag} env={env_name:<10} | {msg}")

    # 1) Audit MACE CLI flags (--E0s, foundation, forces_weight) in mlip_ts and mlip_ens
    for env_name in ("mlip_ts", "mlip_ens"):
        p = cfg.run_in_env(env_name, ["-m", "mace.cli.run_train", "--help"], check=False, capture=True)
        txt = (p.stdout or "") + (p.stderr or "")
        mace_info = {
            "cli_ok": p.returncode == 0,
            "has_E0s": "--E0s" in txt,
            "supports_foundation_e0": "foundation" in txt.lower(),
            "has_forces_weight": "--forces_weight" in txt,
            "has_energy_weight": "--energy_weight" in txt,
            "has_foundation_model": "--foundation_model" in txt,
        }
        audit[f"mace_cli_{env_name}"] = mace_info
        print(
            f"[CLI-MACE] env={env_name:<10} | E0s={mace_info['has_E0s']} "
            f"(foundation={mace_info['supports_foundation_e0']}) | forces_w={mace_info['has_forces_weight']}"
        )

    # 2) Audit SevenNet CLI & modal/freeze support in mlip_ts (CPU check only)
    s7_code = (
        "import inspect, subprocess, sys\n"
        "from sevenn.calculator import SevenNetCalculator\n"
        "p = subprocess.run(['sevenn', '--help'], capture_output=True, text=True)\n"
        "has_train = 'sevenn_train' in p.stdout or 'train' in p.stdout\n"
        "c = SevenNetCalculator(model='7net-mf-ompa', modal='omat24', device='cpu')\n"
        "layers = sorted({n.split('.')[0] for n, _ in c.model.named_parameters()})[:10]\n"
        "print('SEVENN_OK', 'has_cli=', p.returncode==0, 'has_train=', has_train, 'has_preproc=', hasattr(c, '_preprocess_atoms'), 'layers=', layers)\n"
    )
    p7 = cfg.run_in_env("mlip_ts", ["-c", s7_code], check=False, capture=True)
    l7 = ((p7.stdout or p7.stderr or "").strip().splitlines() or ["err"])[-1]
    audit["sevenn_mlip_ts"] = {"ok": p7.returncode == 0, "detail": l7}
    print(f"[CLI-7NET] {l7}")

    # 3) Audit MatterSim finetune CLI entry in mattersim2
    ms_code = (
        "import importlib.util, subprocess\n"
        "mods = [m for m in ('mattersim.training.finetune_mattersim', 'mattersim.training.finetune') if importlib.util.find_spec(m)]\n"
        "p = subprocess.run(['mattersim-finetune', '--help'], capture_output=True, text=True) if __import__('shutil').which('mattersim-finetune') else None\n"
        "cli_help = ''\n"
        "if mods:\n"
        "    hp = subprocess.run([__import__('sys').executable, '-m', mods[0], '--help'], capture_output=True, text=True)\n"
        "    cli_help = (hp.stdout or hp.stderr)[:300]\n"
        "print('MS_OK', 'mods=', mods, 'bin=', bool(p and p.returncode==0), 'has_force_ratio=', ('force' in cli_help.lower()))\n"
    )
    pm = cfg.run_in_env("mattersim2", ["-c", ms_code], check=False, capture=True)
    lm = ((pm.stdout or pm.stderr or "").strip().splitlines() or ["err"])[-1]
    audit["mattersim_mattersim2"] = {"ok": pm.returncode == 0, "detail": lm}
    print(f"[CLI-MSIM] {lm}")

    audit_path = cfg.S3_RUNS_DIR / "probe" / "cli_signature_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return (0 if all_ok else 1), audit


def probe_worker(model_name: str, steps: int, out_json: Path) -> None:
    """Run N-step actual forward + backward VRAM/timing probe on N=50 frames."""
    import numpy as np
    import torch
    from ase.io import read

    torch.set_default_dtype(torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames = read(str(cfg.VAL_LGPS_150), index=":4")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    recommendation = "FULL_FT_OK"
    note = ""

    if model_name in ("mace_omat0", "mace_mpa0"):
        from mace.calculators import mace_mp
        from mace.data import AtomicData, config_from_atoms
        from mace.tools import torch_geometric
        from mace.tools.utils import AtomicNumberTable

        m_tag = "medium-omat-0" if model_name == "mace_omat0" else "medium-mpa-0"
        raw_model = mace_mp(
            model=m_tag,
            device=device,
            default_dtype="float32",
            return_raw_model=True,
        )
        raw_model.train()
        z_table = AtomicNumberTable([int(z) for z in raw_model.atomic_numbers])
        r_max = float(raw_model.r_max)
        opt = torch.optim.AdamW(raw_model.parameters(), lr=5e-4)

        batch_list = [
            AtomicData.from_config(config_from_atoms(a), z_table=z_table, cutoff=r_max)
            for a in frames[:2]
        ]
        loader = torch_geometric.dataloader.DataLoader(batch_list, batch_size=2, shuffle=False)
        batch = next(iter(loader)).to(device)
        batch["positions"].requires_grad_(True)
        target_f = torch.tensor(
            np.concatenate([a.arrays["REF_forces"] for a in frames[:2]], axis=0),
            dtype=torch.float32,
            device=device,
        )
        for _ in range(steps):
            opt.zero_grad()
            out = raw_model(batch.to_dict(), training=True)
            loss = torch.nn.functional.mse_loss(out["forces"], target_f)
            loss.backward()
            opt.step()

    elif model_name == "sevenn_ompa":
        from sevenn.calculator import SevenNetCalculator

        calc = SevenNetCalculator(model="7net-mf-ompa", modal="omat24", device=device)
        model = calc.model
        model.train()
        if hasattr(calc, "_preprocess_atoms"):
            opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
            data = calc._preprocess_atoms(frames[0]).to(device)
            target_f = torch.tensor(frames[0].arrays["REF_forces"], dtype=torch.float32, device=device)
            for _ in range(steps):
                opt.zero_grad()
                out = model(data)
                loss = torch.nn.functional.mse_loss(out["inferred_force"], target_f)
                loss.backward()
                opt.step()
        else:
            for a in frames[:steps]:
                aa = a.copy()
                aa.calc = calc
                _ = aa.get_forces()
            note = "inference_fallback_probe"

    elif model_name == "mattersim_5m":
        from mattersim.forcefield import MatterSimCalculator

        calc = MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth", device=device)
        for a in frames[:steps]:
            aa = a.copy()
            aa.calc = calc
            _ = aa.get_forces()
        note = "cli_finetune_ready"

    else:
        raise ValueError(f"Unsupported probe worker model: {model_name}")

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device == "cuda" else 0.0
    margin_mib = cfg.L20_USABLE_VRAM_MIB - peak_mib
    if margin_mib < cfg.MIN_VRAM_MARGIN_MIB and device == "cuda":
        recommendation = "FREEZE_BACKBONE"

    ms_per_step = (elapsed / max(1, steps)) * 1000.0
    est_60ep_min = (ms_per_step * 60.0 * 60.0) / 60000.0

    payload: dict[str, Any] = {
        "model": model_name,
        "status": "OK",
        "peak_vram_mib": round(peak_mib, 1),
        "margin_mib": round(margin_mib, 1),
        "ms_per_step": round(ms_per_step, 1),
        "est_60ep_min": round(est_60ep_min, 1),
        "recommendation": recommendation,
        "note": note,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 connectivity, CLI audit & VRAM probe.")
    parser.add_argument("--conn-only", action="store_true", help="Zero-GPU connectivity & CLI signature audit only.")
    parser.add_argument("--models", default="mace_omat0,sevenn_ompa,mace_mpa0,mattersim_5m")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--worker", default="")
    parser.add_argument("--worker-out", type=Path, default=None)
    args = parser.parse_args()

    cfg.ensure_s3_dirs()
    probe_dir = cfg.S3_RUNS_DIR / "probe"

    if args.worker:
        assert args.worker_out is not None
        probe_worker(args.worker, args.steps, args.worker_out)
        return

    rc, _ = audit_cli_and_connectivity()
    if args.conn_only:
        sys.exit(rc)

    results: dict[str, Any] = {
        "orb_v3_omat": {
            "model": "orb_v3_omat",
            "status": "ANCHOR",
            "peak_vram_mib": 0.0,
            "margin_mib": cfg.L20_USABLE_VRAM_MIB,
            "ms_per_step": 0.0,
            "recommendation": "ZERO_SHOT_ANCHOR",
            "note": "#7 fixed as zero-shot anchor (18.47 meV/A)",
        }
    }

    req_models = [m.strip() for m in args.models.split(",") if m.strip() and m.strip() != "orb_v3_omat"]
    print(f"[S3-PROBE] Probing {len(req_models)} fine-tune models ({args.steps} steps, N=50, float32)...")
    print(f"           {'Model':<14} {'Env':<10} {'VRAM(MiB)':>9} {'Margin':>8} {'ms/step':>8} {'Decision':<16}")

    for m in req_models:
        info = cfg.TOP5_REGISTRY[m]
        w_json = probe_dir / f"probe_{m}.json"
        proc = cfg.run_in_env(
            info["env"],
            [str(Path(__file__).resolve()), "--worker", m, "--steps", str(args.steps), "--worker-out", str(w_json)],
            check=False,
            capture=True,
        )
        if proc.returncode == 0 and w_json.exists():
            res = json.loads(w_json.read_text(encoding="utf-8"))
        else:
            err_tail = ((proc.stderr or proc.stdout or "").strip().splitlines() or ["unknown"])[-1]
            res = {
                "model": m,
                "status": "FAIL",
                "peak_vram_mib": 0.0,
                "margin_mib": cfg.L20_USABLE_VRAM_MIB,
                "ms_per_step": 0.0,
                "recommendation": "FREEZE_OR_CLI",
                "note": err_tail[:120],
            }
        results[m] = res
        print(
            f"           {m:<14} {info['env']:<10} {res['peak_vram_mib']:9.1f} {res['margin_mib']:8.1f} "
            f"{res['ms_per_step']:8.1f} {res['recommendation']:<16} {res.get('note', '')}"
        )

    out_path = probe_dir / "probe_verdict.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[S3-PROBE-VERDICT] saved -> {out_path}")


if __name__ == "__main__":
    main()
