# Stage 4 Unified Benchmark Evaluation: `s4_low_lr_short`

- Model type: `mace_ckpt`
- Checkpoint: `/home/ubuntu/dmy/stage4_single_ft/out_stage4_ft/low_lr_short/models/s4_low_lr_short.model`
- SHA256: `8d95f93297b78acee63da557a526004e24db9860102ccf25257c8c50474b8ffd`
- Device: `cuda`

| Benchmark | Subset | Frames | Li Atoms | RMSE (meV/A) | ref_RMS (meV/A) | Rel (%) | P99 (meV/A) | Status | Error |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| lgps | lgps_50 | 75 | 1500 | 17.063 | 408.8656 | 4.1733 | 70.7312 | OK |  |
| lgps | lgps_400 | 75 | 12000 | 29.7806 | 482.8521 | 6.1677 | 114.8965 | OK |  |
| lisips | lisips_50 | 75 | 1500 | 26.48 | 419.6477 | 6.3101 | 107.2976 | OK |  |
| lisips | lisips_400 | 75 | 12000 | 33.3637 | 485.0265 | 6.8787 | 123.9157 | OK |  |
| lpscl | lpscl_36 | 36 | 864 | 29.3621 | 414.7743 | 7.079 | 98.7987 | OK |  |
| lpscl | lpscl_rich_164 | 164 | 21246 | 55.4341 | 348.2297 | 15.9188 | 252.6637 | OK |  |
| llzo | llzo_200 | 200 | 9640 | 80.9417 | 628.6908 | 12.8746 | 284.4836 | OK |  |
