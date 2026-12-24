#!/usr/bin/env python3
"""Run the paired LGPS follow-up on one GPU, with isolated outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from ase import units
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

import s3_config as cfg
from s3_05_parallel_comm import ParallelCommitteeCalculator, _load_mod, enable_torch_fast_flags

GROUPS = {
    "single": {"orb_v3_omat_zs": 1.0},
    "two": {"orb_v3_omat_zs": 0.7056, "mace_omat0_ft": 0.2944},
    "three": {"orb_v3_omat_zs": 0.6511, "mace_omat0_ft": 0.1989, "sevenn_ompa_ft": 0.15},
}
OUTPUT_ROOT = cfg.S3_RUNS_DIR / "followup_1223"
DT_FS = 2
INTERVAL = 25


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    import torch

    summary_path = cfg.S3_RUNS_DIR / "stacking/s3_stacking_summary.json"
    history = json.loads(summary_path.read_text())["combinations"]
    for group, count in (("two", 2), ("three", 3)):
        if history[f"best_{count}model_oof"]["weights"] != GROUPS[group]:
            raise ValueError(f"Historical {group} weights changed")
    trained = json.loads((cfg.S3_MODELS_DIR / "train_summary.json").read_text())
    from orb_models.forcefield import pretrained
    from cached_path import cached_path

    orb_url = pretrained.orb_v3_conservative_inf_omat.__defaults__[0]
    models = {"orb_v3_omat_zs": str(cached_path(orb_url))}
    models.update({
        f"{name}_ft": trained[name]["checkpoint"] for name in ("mace_omat0", "sevenn_ompa")
    })
    return {
        "structure": str(cfg.MD_LGPS_100),
        "structure_sha256": sha256(cfg.MD_LGPS_100),
        "stacking_sha256": sha256(summary_path),
        "models": {name: {"path": path, "sha256": sha256(path)} for name, path in models.items()},
        "groups": GROUPS,
        "protocol": {"steps": 50000, "dt_fs": DT_FS, "record_interval": INTERVAL,
                     "equilibration_ps": 10, "friction_fs_inverse": 0.01, "fixcm": False,
                     "integrator": "ASE Langevin", "dtype": "float32"},
        "python": sys.version.split()[0],
        "device": torch.cuda.get_device_name(),
        "packages": {p: importlib.metadata.version(p)
                     for p in ("torch", "ase", "orb-models", "mace-torch", "sevenn")},
    }


class CheckedCommittee(ParallelCommitteeCalculator):
    def calculate(self, *args, **kwargs):
        super().calculate(*args, **kwargs)
        if not (np.isfinite(self.results["energy"]) and np.isfinite(self.results["forces"]).all()):
            raise ValueError("Non-finite committee energy or forces")


def run_worker(args):
    import torch

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    pinned = json.loads(args.manifest.read_text())
    models = pinned["models"]
    weights = pinned["groups"][args.group]
    if sha256(pinned["structure"]) != pinned["structure_sha256"]:
        raise ValueError("Starting structure changed since launch")
    for tag in weights:
        if sha256(models[tag]["path"]) != models[tag]["sha256"]:
            raise ValueError(f"Checkpoint changed since launch: {tag}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    enable_torch_fast_flags()
    torch.cuda.reset_peak_memory_stats()
    metadata = {"group": args.group, "temperature_K": args.temp, "seed": args.seed,
                "steps": args.steps, "weights": weights}
    committee = None
    try:
        original = _load_mod("s3_followup_original_md", cfg.S3_SCRIPTS_DIR / "s3_05_run_md_antishake.py")
        calculators = []
        for tag in weights:
            if tag == "orb_v3_omat_zs":
                from orb_models.forcefield import pretrained
                from orb_models.forcefield.calculator import ORBCalculator

                model = pretrained.orb_v3_conservative_inf_omat(
                    weights_path=models[tag]["path"], device="cuda", precision="float32-high", compile=False,
                )
                calculators.append(ORBCalculator(model, device="cuda"))
            else:
                calculators.append(original.load_stage3_ase_calculator(tag, models[tag]["path"], "cuda"))
        committee = CheckedCommittee(calculators, list(weights.values()), max_workers=1)
        atoms = read(pinned["structure"])
        velocity_seed, thermostat_seed = np.random.SeedSequence([args.seed, args.temp]).spawn(2)
        MaxwellBoltzmannDistribution(atoms, temperature_K=args.temp, rng=np.random.default_rng(velocity_seed))
        Stationary(atoms)
        atoms.calc = committee
        write(output / "initial.extxyz", atoms, write_results=False)
        dyn = Langevin(atoms, DT_FS * units.fs, temperature_K=args.temp,
                       friction=0.01 / units.fs, fixcm=False, rng=np.random.default_rng(thermostat_seed))
        with Trajectory(output / "md.traj", "w") as trajectory, (output / "diag.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step", "time_ps", "temp_K", "epot_eV", "ekin_eV", "etot_eV", "sigma_f_li_mev_a"])
            recent_temps = []

            def record(step):
                potential = atoms.get_potential_energy()
                kinetic = atoms.get_kinetic_energy()
                temperature = atoms.get_temperature()
                if not np.isfinite([potential, kinetic, temperature]).all():
                    raise ValueError(f"Non-finite trajectory at step {step}")
                trajectory.write(atoms)
                writer.writerow([step, step * DT_FS / 1000, temperature, potential, kinetic,
                                 potential + kinetic, committee.last_sigma_f_li])
                recent_temps.append(temperature)

            start = time.monotonic()
            timed_start = start
            record(0)
            for previous in range(0, args.steps, INTERVAL):
                done = min(previous + INTERVAL, args.steps)
                dyn.run(done - previous)
                record(done)
                if done == args.warmup:
                    torch.cuda.synchronize()
                    timed_start = time.monotonic()
                if done % 2500 == 0 or done == args.steps:
                    stream.flush()
                    elapsed = time.monotonic() - start
                    print(f"{args.group} {args.temp} K seed {args.seed}: {done}/{args.steps}; "
                          f"T={np.mean(recent_temps[-20:]):.1f} K; ETA={(args.steps-done)*elapsed/done/60:.1f} min",
                          flush=True)
            torch.cuda.synchronize()
            end = time.monotonic()
        write(output / "final.extxyz", atoms, write_results=False)
        with Trajectory(output / "md.traj") as trajectory:
            if len(trajectory) != (args.steps + INTERVAL - 1) // INTERVAL + 1:
                raise ValueError("Incomplete trajectory")
        metadata.update(status="complete", wall_seconds=end-start, timed_seconds=end-timed_start,
                        timed_steps=args.steps-args.warmup,
                        peak_cuda_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if committee is not None:
            committee._pool.shutdown()
        save_json(output / "status.json", metadata)


def run_queue(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.budget_hours * 3600
    pinned = root / "manifest.json"
    save_json(pinned, manifest())
    queue = {"state": "benchmarking", "batches": []}

    def publish():
        save_json(root / "queue.json", queue)
        print(queue, flush=True)

    def run_batch(jobs, steps, benchmark=None):
        processes = []
        for temp, group, seed in jobs:
            output = (root / "benchmark" / benchmark / group if benchmark
                      else root / f"{temp}K" / group / f"seed_{seed}")
            if output.exists():
                output = output.with_name(output.name + "_retry")
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.with_suffix(".log").open("x") as log:
                command = [sys.executable, "-u", __file__, "worker", "--output", str(output),
                           "--manifest", str(pinned), "--temp", str(temp), "--group", group,
                           "--seed", str(seed), "--steps", str(steps),
                           "--warmup", "250" if benchmark else "0"]
                processes.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), output))
        min_free = float("inf")
        while any(process.poll() is None for process, _ in processes):
            if benchmark:
                probe = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, check=True)
                min_free = min(min_free, *(int(v) for v in probe.stdout.splitlines()))
            time.sleep(2)
        results = []
        for process, output in processes:
            status = output / "status.json"
            result = json.loads(status.read_text()) if status.exists() else {"status": "failed"}
            result.update(output=str(output), returncode=process.returncode)
            results.append(result)
        return results, min_free if np.isfinite(min_free) else None

    publish()
    order = ("three", "single", "two")
    solo = {}
    for group in order:
        results, _ = run_batch([(1100, group, 42)], 750, "serial")
        result = results[0]
        if result["status"] != "complete":
            queue.update(state="benchmark_failed", failure=result)
            publish()
            return 1
        solo[group] = result["timed_seconds"] / result["timed_steps"]
    pair, min_free = run_batch([(1100, group, 42) for group in order[:2]], 750, "parallel")
    parallel = (all(result["status"] == "complete" for result in pair)
                and min_free is not None and min_free >= 4096
                and max(result["timed_seconds"] / result["timed_steps"] for result in pair)
                < sum(solo[group] for group in order[:2]))
    pair_time = (max(result["timed_seconds"] / result["timed_steps"] for result in pair)
                 if parallel else sum(solo[group] for group in order[:2]))
    queue.update(state="running", seconds_per_step=solo, parallel=parallel, pair_min_free_MiB=min_free)
    publish()
    for temp, seed, groups in ((1100, 42, order), (900, 42, order), (1100, 43, order[:2])):
        estimate = (pair_time + (solo["two"] if len(groups) == 3 else 0)) * 50000 * 1.2
        batch = {"temperature_K": temp, "seed": seed, "estimated_seconds": estimate, "results": []}
        queue["batches"].append(batch)
        if (temp, seed) != (1100, 42) and time.monotonic() + estimate > deadline:
            batch["status"] = "deferred_budget"
            publish()
            continue
        jobs = [(temp, group, seed) for group in groups]
        waves = [jobs[:2], *([jobs[2:]] if len(jobs) > 2 else [])] if parallel else [[job] for job in jobs]
        batch["status"] = "running"
        publish()
        for wave in waves:
            results, _ = run_batch(wave, 50000)
            for job, result in zip(wave, results):
                batch["results"].append(result)
                error = result.get("error", "").lower()
                if result["status"] != "complete" and ("out of memory" in error or result["returncode"] == -9):
                    parallel = False
                    queue["parallel"] = False
                    retry, _ = run_batch([job], 50000)
                    batch["results"].extend(retry)
            publish()
        completed = sum(r["status"] == "complete" for r in batch["results"])
        batch["status"] = "complete" if completed == len(groups) else "incomplete"
        publish()
    queue["state"] = "finished"
    publish()
    return int(queue["batches"][0]["status"] != "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("--manifest", required=True, type=Path)
    worker.add_argument("--group", choices=GROUPS, required=True)
    worker.add_argument("--temp", choices=(900, 1100), required=True, type=int)
    worker.add_argument("--seed", required=True, type=int)
    worker.add_argument("--steps", required=True, type=int)
    worker.add_argument("--warmup", default=0, type=int)
    queue = commands.add_parser("queue")
    queue.add_argument("--budget-hours", default=8, type=float)
    for command in (queue, worker):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        if not 0 <= args.warmup < args.steps or args.warmup % INTERVAL:
            parser.error("Require steps > warmup >= 0 and warmup divisible by the frame interval")
        run_worker(args)
    else:
        if args.budget_hours <= 0:
            parser.error("Budget must be positive")
        if not args.output.resolve().is_relative_to(OUTPUT_ROOT):
            parser.error(f"Queue output must be under {OUTPUT_ROOT}")
        os.environ.update(TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        raise SystemExit(run_queue(args))


if __name__ == "__main__":
    main()
