# Stage 4 Unified Benchmark Evaluation: `s4_baseline_fullz`

- Model type: `mace_ckpt`
- Checkpoint: `/home/ubuntu/dmy/stage4_single_ft/out_stage4_ft/baseline_fullz/models/s4_baseline_fullz.model`
- SHA256: `2192aa6108ff95509c552d1cfafca54c0786de7095c4099e10df59596ab0496d`
- Device: `cuda`

| Benchmark | Subset | Frames | Li Atoms | RMSE (meV/A) | ref_RMS (meV/A) | Rel (%) | P99 (meV/A) | Status | Error |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| lgps | lgps_50 | 75 | 1500 | 13.2476 | 408.8656 | 3.2401 | 55.2057 | OK |  |
| lgps | lgps_400 | 75 | 12000 | 25.4906 | 482.8521 | 5.2792 | 98.4771 | OK |  |
| lisips | lisips_50 | 75 | 1500 | 132.1341 | 419.6477 | 31.4869 | 533.0067 | OK |  |
| lisips | lisips_400 | 75 | 12000 | 138.7637 | 485.0265 | 28.6095 | 550.6109 | OK |  |
| lpscl | lpscl_36 | 36 | 864 | 92.5948 | 414.7743 | 22.3242 | 357.7561 | OK |  |
| lpscl | lpscl_rich_164 | 164 | 21246 | 93.3428 | 348.2297 | 26.8049 | 536.5349 | OK |  |
| llzo | llzo_200 | 200 | 9640 | 363.2056 | 628.6908 | 57.7717 | 1448.8311 | OK |  |
