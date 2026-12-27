# Source snapshot

All primary data are from the public `shuimoniang/wh_project` repository.

| role | repository branch | commit |
|---|---|---|
| production / 650 K supplement / RDF / directions | `experiment/round2` | `3155da5fff378df86e782c58ab50f2b0d3e80d12` |
| static-force LiGePS Gram statistics | `experiment/ensemble-audit` | `cbae3af66ab81459dd23573c41aaf4320d4386bc` |

The report is not based on the later four-seed ensemble (mix / MatterSim / DPA-SSE / MACE-MPA) data; it uses the three base models MACE-MP-0, CHGNet, M3GNet.

## Source inputs used

| source file | role |
|---|---|
| `ensemble/gram50.npz`, `ensemble/gram400.npz` | per-frame 7x7 Gram matrices for static all/Li force errors |
| `ensemble/force_scores50.csv`, `ensemble/force_scores400.csv` | validation against archived single-model/combination scores |
| `results/stage90/diffusion_results.csv` | 90 main MD runs and acceptance states |
| `results/stage90/benchmark_errors.csv` | archived grouped-D reference table |
| `results/stage90/activation_energy.csv` | pre-registered Ea fits and states |
| `results/stage90/published_diffusion.csv` | Qi/Beta AIMD reference D values and intervals |
| `results/post_physics/rdf.csv`, `peaks.csv` | 650 K matched RDF curves and peak metrics |
| `results/post_physics/elements.csv` | Li/framework MSD |
| `results/recheck/zig650/mechanism90/directions.csv` | accepted 650 K supplement and direction statistics |
| `results/pilot/nve/mace.csv`, `chgnet.csv`, `m3gnet.csv` | 50 fs NVE step-size pilots |

Exact file SHA-256 values are in `source_manifest.csv`. These input files are not copied into this repository; the local `wh_project` checkout is the canonical source.

## Missing raw inputs

The following are intentionally absent from this repository and from the public snapshot:

- per-atom static predictions (`ensemble/local/*.npz`) for Top-10% high-force atoms;
- 900 K/650 K production raw trajectories for the base models;
- per-seed or per-block RDF curves for independent RDF errors;
- production NVE trajectories beyond the 50 fs pilot;
- a same-structure LGPS data set linking static labels, AIMD RDF and transport.

`report/summary.md`, `results/stage90/README.md` and `docs/STATUS.md` in `wh_project` explain the original project's own PARTIAL/pilot-only status. This benchmark's coverage matrix mirrors those limitations rather than filling them by assumption.

## Reproduce

```bash
git clone --branch experiment/round2 https://github.com/shuimoniang/wh_project.git wh-round2
git clone --branch experiment/ensemble-audit https://github.com/shuimoniang/wh_project.git wh-ensemble
python -m pip install -r requirements.txt
python scripts/analyze.py --round2-root wh-round2 --ensemble-root wh-ensemble/ensemble --out results
python scripts/plot.py --results results --round2-root wh-round2 --out figures
```
