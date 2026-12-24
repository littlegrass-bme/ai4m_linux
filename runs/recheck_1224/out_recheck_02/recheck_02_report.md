# Recheck 02: Equal 50 ps MSD & D Recomputation

- Truncated duration: `50.0 ps`
- Equilibration discarded: `5.0 ps`
- Primary MSD fit window (lag tau): `[10,35] ps` (multi-origin time-averaged MSD)
- Drift correction primary mode: `host` (host = non-Li skeleton mean displacement removed)
- Note: No diffusion accuracy is reported because no matched DFT/reference D exists for this configuration.

## Primary Summary Table (Units: D in 10^-5 cm^2/s)
| Scheme | Drift | T (K) | N_atoms | Full (ps) | Trunc (ps) | Eff (ps) | dt (ps) | D (10^-5 cm^2/s) | R^2 | Sens Range [5-25,10-35,10-45] | Sub std | Sub CV% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| orb_v3_single_100ps | host | 700 | 100 | 100.0 | 50.0 | 45.0 | 0.05 | 1.0383 | 0.992168 | [1.0364, 1.2397] | 0.3353 | 21.45 |
| orb_v3_single_100ps | host | 900 | 100 | 100.0 | 50.0 | 45.0 | 0.05 | 2.6456 | 0.998985 | [2.4484, 2.6456] | 0.7872 | 28.95 |
| orb_v3_single_100ps | host | 1100 | 100 | 100.0 | 50.0 | 45.0 | 0.05 | 3.6183 | 0.997753 | [3.4234, 3.847] | 0.7827 | 22.42 |
| orb_v3_single_100ps | host | 1300 | 100 | 100.0 | 50.0 | 45.0 | 0.05 | 6.0892 | 0.999731 | [5.6331, 6.0892] | 0.9752 | 17.19 |
| committee_3m_50ps | host | 700 | 100 | 50.0 | 50.0 | 45.0 | 0.05 | 1.1192 | 0.998771 | [1.1192, 1.1346] | 0.4769 | 63.73 |
| committee_3m_50ps | host | 900 | 100 | 50.0 | 50.0 | 45.0 | 0.05 | 1.6417 | 0.966015 | [1.6417, 2.2669] | 0.4557 | 20.34 |
| committee_3m_50ps | host | 1100 | 100 | 50.0 | 50.0 | 45.0 | 0.05 | 2.8795 | 0.998739 | [2.8795, 3.3168] | 0.2361 | 7.55 |
| committee_3m_50ps | host | 1300 | 100 | 50.0 | 50.0 | 45.0 | 0.05 | 4.2248 | 0.99898 | [3.8956, 4.312] | 0.4237 | 10.7 |
| orb_v3_single_100ps | none | 700 | 100 | 100.0 | 50.0 | 45.0 | 0.05 | 1.0367 | 0.992168 | [1.0358, 1.24] | 0.3335 | 21.36 |
| orb_v3_single_100ps | none | 900 | 100 | 100.0 | 50.0 | 45.0 | 0.05 | 2.6387 | 0.999034 | [2.4337, 2.6387] | 0.7955 | 29.36 |
| orb_v3_single_100ps | none | 1100 | 100 | 100.0 | 50.0 | 45.0 | 0.05 | 3.5537 | 0.997473 | [3.3572, 3.7583] | 0.7809 | 22.64 |
| orb_v3_single_100ps | none | 1300 | 100 | 100.0 | 50.0 | 45.0 | 0.05 | 6.088 | 0.999701 | [5.6207, 6.088] | 0.9855 | 17.44 |
| committee_3m_50ps | none | 700 | 100 | 50.0 | 50.0 | 45.0 | 0.05 | 1.0841 | 0.998325 | [1.0841, 1.1048] | 0.4779 | 64.15 |
| committee_3m_50ps | none | 900 | 100 | 50.0 | 50.0 | 45.0 | 0.05 | 1.6317 | 0.966357 | [1.6317, 2.251] | 0.4453 | 19.97 |
| committee_3m_50ps | none | 1100 | 100 | 50.0 | 50.0 | 45.0 | 0.05 | 2.8418 | 0.99877 | [2.8363, 3.2653] | 0.2279 | 7.39 |
| committee_3m_50ps | none | 1300 | 100 | 50.0 | 50.0 | 45.0 | 0.05 | 4.213 | 0.999143 | [3.8926, 4.2758] | 0.4094 | 10.49 |

## 1100 K vs 900 K Inversion Check
| Scheme | Drift | Window (ps) | D(900K) | D(1100K) | D(1100)-D(900) | 1100K < 900K? |
|---|---|---|---:|---:|---:|---|
| orb_v3_single_100ps__host | host | [5,25] | 2.4888 | 3.4234 | 0.9346 | False |
| orb_v3_single_100ps__host | host | [10,35] | 2.6456 | 3.6183 | 0.9727 | False |
| orb_v3_single_100ps__host | host | [10,45] | 2.4484 | 3.847 | 1.3986 | False |
| committee_3m_50ps__host | host | [5,25] | 2.2669 | 2.8833 | 0.6164 | False |
| committee_3m_50ps__host | host | [10,35] | 1.6417 | 2.8795 | 1.2378 | False |
| committee_3m_50ps__host | host | [10,45] | 1.7441 | 3.3168 | 1.5727 | False |
| orb_v3_single_100ps__none | none | [5,25] | 2.4862 | 3.3572 | 0.871 | False |
| orb_v3_single_100ps__none | none | [10,35] | 2.6387 | 3.5537 | 0.915 | False |
| orb_v3_single_100ps__none | none | [10,45] | 2.4337 | 3.7583 | 1.3246 | False |
| committee_3m_50ps__none | none | [5,25] | 2.251 | 2.8363 | 0.5853 | False |
| committee_3m_50ps__none | none | [10,35] | 1.6317 | 2.8418 | 1.2101 | False |
| committee_3m_50ps__none | none | [10,45] | 1.7389 | 3.2653 | 1.5264 | False |

## Sensitivity Detail (all fit windows)
| Scheme | Drift | T (K) | Window (ps) | n_pts | D (10^-5 cm^2/s) | R^2 |
|---|---|---:|---|---:|---:|---:|
| orb_v3_single_100ps | host | 700 | [5,25] | 401 | 1.2397 | 0.997415 |
| orb_v3_single_100ps | host | 700 | [10,35] | 501 | 1.0383 | 0.992168 |
| orb_v3_single_100ps | host | 700 | [10,45] | 701 | 1.0364 | 0.993628 |
| orb_v3_single_100ps | host | 900 | [5,25] | 401 | 2.4888 | 0.999678 |
| orb_v3_single_100ps | host | 900 | [10,35] | 501 | 2.6456 | 0.998985 |
| orb_v3_single_100ps | host | 900 | [10,45] | 701 | 2.4484 | 0.99236 |
| orb_v3_single_100ps | host | 1100 | [5,25] | 401 | 3.4234 | 0.999696 |
| orb_v3_single_100ps | host | 1100 | [10,35] | 501 | 3.6183 | 0.997753 |
| orb_v3_single_100ps | host | 1100 | [10,45] | 701 | 3.847 | 0.996893 |
| orb_v3_single_100ps | host | 1300 | [5,25] | 401 | 5.9578 | 0.999927 |
| orb_v3_single_100ps | host | 1300 | [10,35] | 501 | 6.0892 | 0.999731 |
| orb_v3_single_100ps | host | 1300 | [10,45] | 701 | 5.6331 | 0.993681 |
| committee_3m_50ps | host | 700 | [5,25] | 401 | 1.1234 | 0.998337 |
| committee_3m_50ps | host | 700 | [10,35] | 501 | 1.1192 | 0.998771 |
| committee_3m_50ps | host | 700 | [10,45] | 701 | 1.1346 | 0.992458 |
| committee_3m_50ps | host | 900 | [5,25] | 401 | 2.2669 | 0.994707 |
| committee_3m_50ps | host | 900 | [10,35] | 501 | 1.6417 | 0.966015 |
| committee_3m_50ps | host | 900 | [10,45] | 701 | 1.7441 | 0.983844 |
| committee_3m_50ps | host | 1100 | [5,25] | 401 | 2.8833 | 0.999684 |
| committee_3m_50ps | host | 1100 | [10,35] | 501 | 2.8795 | 0.998739 |
| committee_3m_50ps | host | 1100 | [10,45] | 701 | 3.3168 | 0.987092 |
| committee_3m_50ps | host | 1300 | [5,25] | 401 | 3.8956 | 0.999058 |
| committee_3m_50ps | host | 1300 | [10,35] | 501 | 4.2248 | 0.99898 |
| committee_3m_50ps | host | 1300 | [10,45] | 701 | 4.312 | 0.997197 |
| orb_v3_single_100ps | none | 700 | [5,25] | 401 | 1.24 | 0.997428 |
| orb_v3_single_100ps | none | 700 | [10,35] | 501 | 1.0367 | 0.992168 |
| orb_v3_single_100ps | none | 700 | [10,45] | 701 | 1.0358 | 0.993598 |
| orb_v3_single_100ps | none | 900 | [5,25] | 401 | 2.4862 | 0.999663 |
| orb_v3_single_100ps | none | 900 | [10,35] | 501 | 2.6387 | 0.999034 |
| orb_v3_single_100ps | none | 900 | [10,45] | 701 | 2.4337 | 0.991734 |
| orb_v3_single_100ps | none | 1100 | [5,25] | 401 | 3.3572 | 0.999772 |
| orb_v3_single_100ps | none | 1100 | [10,35] | 501 | 3.5537 | 0.997473 |
| orb_v3_single_100ps | none | 1100 | [10,45] | 701 | 3.7583 | 0.997053 |
| orb_v3_single_100ps | none | 1300 | [5,25] | 401 | 5.9402 | 0.999923 |
| orb_v3_single_100ps | none | 1300 | [10,35] | 501 | 6.088 | 0.999701 |
| orb_v3_single_100ps | none | 1300 | [10,45] | 701 | 5.6207 | 0.993393 |
| committee_3m_50ps | none | 700 | [5,25] | 401 | 1.1048 | 0.998366 |
| committee_3m_50ps | none | 700 | [10,35] | 501 | 1.0841 | 0.998325 |
| committee_3m_50ps | none | 700 | [10,45] | 701 | 1.1023 | 0.991731 |
| committee_3m_50ps | none | 900 | [5,25] | 401 | 2.251 | 0.9947 |
| committee_3m_50ps | none | 900 | [10,35] | 501 | 1.6317 | 0.966357 |
| committee_3m_50ps | none | 900 | [10,45] | 701 | 1.7389 | 0.983721 |
| committee_3m_50ps | none | 1100 | [5,25] | 401 | 2.8363 | 0.999688 |
| committee_3m_50ps | none | 1100 | [10,35] | 501 | 2.8418 | 0.99877 |
| committee_3m_50ps | none | 1100 | [10,45] | 701 | 3.2653 | 0.987315 |
| committee_3m_50ps | none | 1300 | [5,25] | 401 | 3.8926 | 0.998921 |
| committee_3m_50ps | none | 1300 | [10,35] | 501 | 4.213 | 0.999143 |
| committee_3m_50ps | none | 1300 | [10,45] | 701 | 4.2758 | 0.997476 |
