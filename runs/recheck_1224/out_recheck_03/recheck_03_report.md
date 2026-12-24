# Recheck 03: Li10SiP2S12 (lisips_val_150) Cross-Element Evaluation

- Input: `/home/ubuntu/dmy/recheck_1224/lisips_val_150.extxyz`

| Subset | Frames | Model | RMSE (meV/A) | ref_RMS (meV/A) | Rel (%) | SHA256 | Status |
|---|---:|---|---:|---:|---:|---|---|
| all | 150 | orb_v3_omat_zs | 18.1165 | 478.2038 | 3.7884 | `` | OK |
| LiSiPS_400 | 75 | orb_v3_omat_zs | 18.3908 | 485.0265 | 3.7917 | `` | OK |
| LiSiPS_50 | 75 | orb_v3_omat_zs | 15.7511 | 419.6477 | 3.7534 | `` | OK |
| all | 150 | sevenn_l3i5_zs | 66.3682 | 478.2038 | 13.8786 | `` | OK |
| LiSiPS_400 | 75 | sevenn_l3i5_zs | 67.2551 | 485.0265 | 13.8663 | `` | OK |
| LiSiPS_50 | 75 | sevenn_l3i5_zs | 58.7926 | 419.6477 | 14.01 | `` | OK |
| all | 150 | sevenn_ompa_ft | 50.513 | 478.2038 | 10.5631 | `77b5af585399d8e6` | OK |
| LiSiPS_400 | 75 | sevenn_ompa_ft | 50.9872 | 485.0265 | 10.5123 | `77b5af585399d8e6` | OK |
| LiSiPS_50 | 75 | sevenn_ompa_ft | 46.5459 | 419.6477 | 11.0917 | `77b5af585399d8e6` | OK |
| all | 150 | mace_omat0_zs | 41.3148 | 478.2038 | 8.6396 | `` | OK |
| LiSiPS_400 | 75 | mace_omat0_zs | 42.2235 | 485.0265 | 8.7054 | `` | OK |
| LiSiPS_50 | 75 | mace_omat0_zs | 33.1602 | 419.6477 | 7.9019 | `` | OK |
| all | 150 | mace_omat0_ft | - | - | - | `da5d9b08c147155a` | ValueError: 14 is not in list |
| all | 150 | mace_omat0_rand_ft | - | - | - | `160d474a173983f7` | ValueError: 14 is not in list |
| all | 150 | mace_mpa0_zs | 72.7303 | 478.2038 | 15.2091 | `` | OK |
| LiSiPS_400 | 75 | mace_mpa0_zs | 73.2245 | 485.0265 | 15.097 | `` | OK |
| LiSiPS_50 | 75 | mace_mpa0_zs | 68.6482 | 419.6477 | 16.3585 | `` | OK |
| all | 150 | mace_mpa0_ft | - | - | - | `865690f54c5b8844` | ValueError: 14 is not in list |
| all | 150 | mattersim_5m_zs | 77.46 | 478.2038 | 16.1981 | `` | OK |
| LiSiPS_400 | 75 | mattersim_5m_zs | 78.446 | 485.0265 | 16.1735 | `` | OK |
| LiSiPS_50 | 75 | mattersim_5m_zs | 69.0674 | 419.6477 | 16.4584 | `` | OK |
| all | 150 | mattersim_5m_ft | 86.9939 | 478.2038 | 18.1918 | `facfdaef9e8eca14` | OK |
| LiSiPS_400 | 75 | mattersim_5m_ft | 87.0316 | 485.0265 | 17.9437 | `facfdaef9e8eca14` | OK |
| LiSiPS_50 | 75 | mattersim_5m_ft | 86.6914 | 419.6477 | 20.6581 | `facfdaef9e8eca14` | OK |
