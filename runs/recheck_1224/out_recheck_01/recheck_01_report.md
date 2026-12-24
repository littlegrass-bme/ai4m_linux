# Recheck 01: SevenNet Paired & MACE Cl Support Report

## SevenNet (7net-l3i5) Weights & Hashes
- Model arg: `7net-l3i5`
- Device: `cuda`
- Base checkpoint path: `/home/ubuntu/miniforge3/envs/mlip_ts/lib/python3.12/site-packages/sevenn/pretrained_potentials/SevenNet_l3i5/checkpoint_l3i5.pth`
- Base checkpoint SHA-256: `a7ff190d41efe5b8317a03d20a468e4036a1a3e64e0b14fdbab64ac3f4bfc09d`
- FT checkpoint path: `/home/ubuntu/dmy/models/stage3_ft/sevenn_ompa/sevenn_ompa_ft.pt`
- FT checkpoint SHA-256: `77b5af585399d8e6a2acd70e4593480c3b5a800e4b618917015d7d085058d70d`

## MACE Element Table & Cl (Z=17) Support
| Model | Checkpoint SHA-256 (prefix) | N_elem | Supports Cl (17) | Supports La (57) | Atomic Numbers |
|---|---|---:|---|---|---|
| mace_omat0 | `da5d9b08c147155a` | 4 | False | False | `[3, 15, 16, 32]` |
| mace_mpa0 | `865690f54c5b8844` | 4 | False | False | `[3, 15, 16, 32]` |
| mace_omat0_rand | `160d474a173983f7` | 4 | False | False | `[3, 15, 16, 32]` |

## Force Evaluation Summary (Li component RMSE, meV/A)
| Dataset | Subset | Frames | Model | RMSE (meV/A) | ref_RMS (meV/A) | Rel (%) | Status |
|---|---|---:|---|---:|---:|---:|---|
| lgps | all | 150 | sevenn_7net-l3i5_zs_recheck | 64.6808 | 475.2006 | 13.6113 | OK |
| lgps | LGPS_400 | 75 | sevenn_7net-l3i5_zs_recheck | 66.1205 | 482.8521 | 13.6937 | OK |
| lgps | LGPS_50 | 75 | sevenn_7net-l3i5_zs_recheck | 51.7413 | 408.8656 | 12.6548 | OK |
| lpscl | all | 200 | sevenn_7net-l3i5_zs_recheck | 110.7972 | 351.067 | 31.5601 | OK |
| lpscl | Li6PS5Cl | 36 | sevenn_7net-l3i5_zs_recheck | 46.1032 | 414.7743 | 11.1153 | OK |
| lpscl | Li_rich | 164 | sevenn_7net-l3i5_zs_recheck | 112.6446 | 348.2297 | 32.3478 | OK |
| lgps | all | 150 | sevenn_ompa_ft_recheck | 40.0199 | 475.2006 | 8.4217 | OK |
| lgps | LGPS_400 | 75 | sevenn_ompa_ft_recheck | 41.0077 | 482.8521 | 8.4928 | OK |
| lgps | LGPS_50 | 75 | sevenn_ompa_ft_recheck | 31.0041 | 408.8656 | 7.5829 | OK |
| lpscl | all | 200 | sevenn_ompa_ft_recheck | 130.9016 | 351.067 | 37.2868 | OK |
| lpscl | Li6PS5Cl | 36 | sevenn_ompa_ft_recheck | 60.126 | 414.7743 | 14.4961 | OK |
| lpscl | Li_rich | 164 | sevenn_ompa_ft_recheck | 132.9851 | 348.2297 | 38.1889 | OK |
| lgps | all | 150 | orig_s3_sevenn_zs | 64.6808 | 475.2006 | 13.6113 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lgps/pred_sevenn_ompa_zs.npz) |
| lgps | LGPS_400 | 75 | orig_s3_sevenn_zs | 66.1205 | 482.8521 | 13.6937 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lgps/pred_sevenn_ompa_zs.npz) |
| lgps | LGPS_50 | 75 | orig_s3_sevenn_zs | 51.7413 | 408.8656 | 12.6548 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lgps/pred_sevenn_ompa_zs.npz) |
| lgps | all | 150 | orig_s3_sevenn_ft | 40.0199 | 475.2006 | 8.4217 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lgps/pred_sevenn_ompa_ft.npz) |
| lgps | LGPS_400 | 75 | orig_s3_sevenn_ft | 41.0077 | 482.8521 | 8.4928 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lgps/pred_sevenn_ompa_ft.npz) |
| lgps | LGPS_50 | 75 | orig_s3_sevenn_ft | 31.004 | 408.8656 | 7.5829 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lgps/pred_sevenn_ompa_ft.npz) |
| lpscl | all | 200 | orig_s3_sevenn_zs | 110.7972 | 351.067 | 31.5601 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_sevenn_ompa_zs.npz) |
| lpscl | Li6PS5Cl | 36 | orig_s3_sevenn_zs | 46.1032 | 414.7743 | 11.1153 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_sevenn_ompa_zs.npz) |
| lpscl | Li_rich | 164 | orig_s3_sevenn_zs | 112.6446 | 348.2297 | 32.3478 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_sevenn_ompa_zs.npz) |
| lpscl | all | 200 | orig_s3_sevenn_ft | 130.9016 | 351.067 | 37.2868 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_sevenn_ompa_ft.npz) |
| lpscl | Li6PS5Cl | 36 | orig_s3_sevenn_ft | 60.126 | 414.7743 | 14.4961 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_sevenn_ompa_ft.npz) |
| lpscl | Li_rich | 164 | orig_s3_sevenn_ft | 132.9851 | 348.2297 | 38.1889 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_sevenn_ompa_ft.npz) |
| lpscl | Li6PS5Cl | 36 | mace_omat0_ft_recheck | - | - | - | ValueError: 17 is not in list |
| lpscl | Li_rich | 164 | mace_omat0_ft_recheck | - | - | - | ValueError: 17 is not in list |
| lpscl | Li6PS5Cl | 36 | mace_mpa0_ft_recheck | - | - | - | ValueError: 17 is not in list |
| lpscl | Li_rich | 164 | mace_mpa0_ft_recheck | - | - | - | ValueError: 17 is not in list |
| lpscl | Li6PS5Cl | 36 | mace_omat0_rand_ft_recheck | - | - | - | ValueError: 17 is not in list |
| lpscl | Li_rich | 164 | mace_omat0_rand_ft_recheck | - | - | - | ValueError: 17 is not in list |
| lpscl | all | 200 | orig_s3_mace_omat0_zs | 45.3229 | 351.067 | 12.9101 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_mace_omat0_zs.npz) |
| lpscl | Li6PS5Cl | 36 | orig_s3_mace_omat0_zs | 22.8998 | 414.7743 | 5.521 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_mace_omat0_zs.npz) |
| lpscl | Li_rich | 164 | orig_s3_mace_omat0_zs | 46.0041 | 348.2297 | 13.2109 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_mace_omat0_zs.npz) |
| lpscl | all | 200 | orig_s3_mace_mpa0_zs | 70.4221 | 351.067 | 20.0594 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_mace_mpa0_zs.npz) |
| lpscl | Li6PS5Cl | 36 | orig_s3_mace_mpa0_zs | 64.4063 | 414.7743 | 15.528 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_mace_mpa0_zs.npz) |
| lpscl | Li_rich | 164 | orig_s3_mace_mpa0_zs | 70.6559 | 348.2297 | 20.29 | EXISTING_NPZ(/home/ubuntu/dmy/runs/stage3_ft/offline_eval/lpscl/pred_mace_mpa0_zs.npz) |
