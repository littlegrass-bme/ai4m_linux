#!/usr/bin/env python3
"""Shared configuration, path isolation, and cross-Conda launcher for Stage 3."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
S3_SCRIPTS_DIR = Path(__file__).resolve().parent

# Read-only upstream inputs
RAW_LGPS_DIR = PROJECT_ROOT / "data" / "repos" / "mace-ft-tutorial" / "examples" / "LiGePS-SSE-PBE"
VAL_LGPS_150 = PROJECT_ROOT / "data" / "processed" / "lgps_val_150.extxyz"
MD_LGPS_100 = PROJECT_ROOT / "data" / "processed" / "lgps_md_100.cif"
CROSS_DATASETS = {
    "lgps": VAL_LGPS_150,
    "llzo": PROJECT_ROOT / "data" / "raw" / "FIRE_LLZO" / "LLZO" / "soap_test_200.xyz",
    "lpscl": PROJECT_ROOT / "data" / "raw" / "FIRE_LPSCl" / "Li-Li6PS5Cl" / "soap_selected_200_test.xyz",
}
V1_EVAL_DIR = PROJECT_ROOT / "runs" / "offline_eval"
V2_EVAL_DIR = PROJECT_ROOT / "runs" / "v2_eval"

# Strictly isolated Stage 3 outputs
S3_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "stage3_ft"
S3_MODELS_DIR = PROJECT_ROOT / "models" / "stage3_ft"
S3_RUNS_DIR = PROJECT_ROOT / "runs" / "stage3_ft"
S3_FIG_DIR = PROJECT_ROOT / "figures" / "stage3_ft"

L20_USABLE_VRAM_MIB = 6800.0
MIN_VRAM_MARGIN_MIB = 1024.0

# #7 ORB-v3 serves as Zero-Shot Anchor; the 4 mature models are fine-tuned
TRAIN_MODELS = ("mace_omat0", "sevenn_ompa", "mace_mpa0", "mattersim_5m")

TOP5_REGISTRY: dict[str, dict[str, Any]] = {
    "orb_v3_omat": {
        "id": "#7",
        "label": "ORB-v3-conservative",
        "arch": "ORB",
        "env": "mlip_ts",
        "role": "zero_shot_anchor",
        "zs_npz_dir": V2_EVAL_DIR,
        "zs_model_name": "orb_v3_omat",
    },
    "mace_omat0": {
        "id": "#8",
        "label": "MACE-OMAT-0",
        "arch": "MACE",
        "env": "mlip_ts",
        "role": "fine_tune",
        "zs_npz_dir": V2_EVAL_DIR,
        "zs_model_name": "mace_omat0",
    },
    "sevenn_ompa": {
        "id": "#9",
        "label": "SevenNet-MF-ompa",
        "arch": "SevenNet",
        "env": "mlip_ts",
        "role": "fine_tune",
        "zs_npz_dir": V2_EVAL_DIR,
        "zs_model_name": "sevenn_ompa",
    },
    "mace_mpa0": {
        "id": "#2",
        "label": "MACE-MPA-0",
        "arch": "MACE",
        "env": "mlip_ens",
        "role": "fine_tune",
        "zs_npz_dir": V1_EVAL_DIR,
        "zs_model_name": "mace_mpa0",
    },
    "mattersim_5m": {
        "id": "#11",
        "label": "MatterSim-v1-5M",
        "arch": "MatterSim",
        "env": "mattersim2",
        "role": "fine_tune",
        "zs_npz_dir": V2_EVAL_DIR,
        "zs_model_name": "mattersim_5m",
    },
}


def ensure_s3_dirs() -> None:
    """Create all isolated Stage 3 directories."""
    for d in (
        S3_DATA_DIR,
        S3_MODELS_DIR,
        S3_RUNS_DIR / "probe",
        S3_RUNS_DIR / "offline_eval",
        S3_RUNS_DIR / "stacking",
        S3_RUNS_DIR / "md",
        S3_RUNS_DIR / "antishake",
        S3_FIG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def find_conda_python(env_name: str) -> str | None:
    """Locate the Python executable for a given Conda environment."""
    candidates = [
        Path.home() / "miniforge3" / "envs" / env_name / "bin" / "python",
        Path.home() / "miniconda3" / "envs" / env_name / "bin" / "python",
        Path.home() / "anaconda3" / "envs" / env_name / "bin" / "python",
        Path("/opt/conda/envs") / env_name / "bin" / "python",
    ]
    conda_exe = shutil.which("conda")
    if conda_exe:
        conda_root = Path(conda_exe).resolve().parents[1]
        candidates.insert(0, conda_root / "envs" / env_name / "bin" / "python")
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


def build_env_vars(env_name: str) -> dict[str, str]:
    """Prepare isolated subprocess environment variables for the target Conda env."""
    env = os.environ.copy()
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    if env_name == "mattersim2":
        env.pop("PYTHONNOUSERSITE", None)
        env.setdefault("LOCAL_RANK", "0")
        env.setdefault("RANK", "0")
        env.setdefault("WORLD_SIZE", "1")
        env.setdefault("MASTER_ADDR", "127.0.0.1")
        env.setdefault("MASTER_PORT", "29501")
    else:
        env["PYTHONNOUSERSITE"] = "1"
    py_exe = find_conda_python(env_name)
    if py_exe:
        bin_dir = str(Path(py_exe).parent)
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    return env


def run_in_env(
    env_name: str,
    cmd_args: list[str],
    check: bool = True,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute a Python module/script inside the specified Conda environment."""
    py_exe = find_conda_python(env_name)
    env_vars = build_env_vars(env_name)
    if py_exe:
        full_cmd = [py_exe, *cmd_args]
    else:
        conda_exe = shutil.which("conda")
        if conda_exe:
            full_cmd = [conda_exe, "run", "--no-capture-output", "-n", env_name, "python", *cmd_args]
        else:
            full_cmd = [sys.executable, *cmd_args]

    return subprocess.run(
        full_cmd,
        env=env_vars,
        check=check,
        text=True,
        capture_output=capture,
    )
