# Stage 4 Unified Benchmark Evaluation: `pet_omat_s_zs`

- Model type: `pet_omat_s`
- Checkpoint: `/home/ubuntu/.cache/huggingface/hub/blobs/f2/f257b9c5c39179b9350d254c4704dd1eca76d4c1a2aa55fbbbde5f4773ff64ae`
- SHA256: `7fc9c9158a6d39c4b272f6c4c45c6313eb902aefdef8014113884e434d14a589`
- Device: `cuda`

| Benchmark | Subset | Frames | Li Atoms | RMSE (meV/A) | ref_RMS (meV/A) | Rel (%) | P99 (meV/A) | Status | Error |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| lgps | lgps_50 | 75 | 1500 | 12.1164 | 408.8656 | 2.9634 | 50.0989 | OK |  |
| lgps | lgps_400 | 75 | 12000 | 18.7109 | 482.8521 | 3.8751 | 78.8886 | OK |  |
| lisips | lisips_50 | 75 | 1500 | 13.8805 | 419.6477 | 3.3077 | 66.102 | OK |  |
| lisips | lisips_400 | 75 | 12000 | 17.6553 | 485.0265 | 3.6401 | 70.1197 | OK |  |
| lpscl | lpscl_36 | 36 | 864 | 10.6511 | 414.7743 | 2.5679 | 38.9315 | OK |  |
| lpscl | lpscl_rich_164 | 164 | 21246 | 31.5878 | 348.2297 | 9.071 | 152.6991 | OK |  |
| llzo | llzo_200 | 200 | 9640 | 15.5604 | 628.6908 | 2.4751 | 53.7784 | OK |  |
