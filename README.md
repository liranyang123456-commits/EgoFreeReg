# EgoFreeReg

Code, benchmark generators, entity-disjoint split manifests, and evaluation logs for
**"EgoFreeReg: Ego-Motion Decoupled Rigid-to-Deformable 3D Registration for Free-View Augmented and Mixed Reality"** (IEEE TVCG submission).

EgoFreeReg registers known meshes of rigid and deforming targets in a fixed world frame from an RGB-D stream of a moving camera. It (1) estimates camera motion from the static background with observability-gated damping and calibrated covariance, (2) routes each target for rigidity with scores invariant to rigid camera-pose error, and (3) registers rigid targets with an object-centered SE(3) solver and deforming targets with a coarse-to-fine polyrigid model.

The currently adopted public configuration is **`egofreereg_v7`** (`config_hash: c1efb9451581`, locked in `outputs/splits_v3/adopted_v7_lock.json`, superseding `egofreereg_v6_s3only`), which enables the v4–v7 Stage 1–3 refinements (including Fisher damping on the static plane, calibrated covariance, strict ORB/SIFT recovery, null-space rigid alignment, clip-streak PCA-aligned slender-shaft re-acquisition with plain `q68` scoring, and adaptive two-sided open-shell matching) while keeping `s1_rec_guard` disabled. Preserved **`egofreereg_v6_s3only`** (`outputs/splits_v3/adopted_v6_s3only_lock.json`) and legacy **`egofreereg_full` (v2)** logs remain available alongside the updated evaluations for reproducibility.

## Evaluation Protocol & Splits

- **Entity-disjoint v2 splits (`configs/benchmark_splits_v3.json`, `egofreereg/eval/splits.py`).** The 42-sequence **EgoFreeAR-Bench v2** suite (18 frames, 320x240) is partitioned by connected components of background scene, YCB rigid object, and deformable mesh/CT patient into `dev` (**16** sequences: `scene0707_00`, `c3vd_desc_t4_a_down`, `003_cracker_box`, `armchair`, `4dct_P107`, `lungct_case001`, `simple_muscle`) and `test_holdout` (**26** sequences: `scene0708_00`, `scene0709_00`, `c3vd_sigmoid_t2_a`, `c3vd_trans_t2_a`, `004_sugar_box`, `006_mustard_bottle`, `avocado`, `fox`, `4dct_P112`, `4dct_P113`, `4dct_P113_deep`, `lungct_case002`, `lungct_case003`). The only documented shared asset is `surgical_grasper_3d`. Because v2 hyperparameters were originally tuned on all 42 sequences, `test_holdout` is a retrospective entity-disjoint holdout.
- **Prospective stress suites.** `scripts/build_stress_suite_v3.py` builds **`stress_v3`** (**14** entity-disjoint sequences across six regimes: degenerate plane, rapid recovery, coarse mesh `50/182/710` vertices, intermittent deformation, mild vs. large deformation, and unseen counterfactual twins with `035_power_drill`). `scripts/build_stress_v6_probes.py` builds **`stress_v6_probes`** (**4** sequences: interior concave open shell and clipped slender shaft).
- **Noise ladder (`scripts/run_benchmark_suite.py`).** `clean` `(0.0, 0.0, 0)`, `low` `(0.0025, 0.01, 0)`, `mid`/`noisy` `(0.005, 0.02, 1)`, and `high` `(0.01, 0.05, 2)` for `(depth_rel_sigma, dropout, mask_jitter_px)`.

## Key Results (`egofreereg_v7`)

### Same-Machine Remote A100 `test_holdout` Comparisons (n = 26)

Logged in `outputs/real_world_eval/remote_holdout_sota_v7_summary.json` and `sota_holdout_{clean,mid}_{cpd,spare,gpu,ego}.jsonl` (official `OAReg` via `extended_sota.py` with `n_steps=80`, `max_pts=1024`; mean over sequences, median in parentheses; lower is better except `Rtr`). Pipelines sharing `stage1_v4` (`stage1v4_plus_*`, `egofreereg_s1s2s3v4`, `egofreereg_v6_s3only`, `egofreereg_v7`) report identical camera `ATE` by construction. `‡` indicates `stage1v4_plus_spare` reports `0.00 mm` rigid warp on all 11 Track-A and twin sequences (`<= 2.55e-13 mm`, consistent with rigid pre-alignment fallback or zero non-rigid warp; per-frame exit codes were not logged) and `3.90–21.81 mm` on Track-B/C.

| Noise | Method | ATE (mm) | Rigid ADD (mm) | Deform. EPE (mm) | Spur (n) | Rtr (%) | Ratio vs. `v7` (ADD / EPE) | s/seq |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | `stage1v4_plus_cpd` | 15.98 | 25.97 (23.43) | 23.35 (18.65) | 17.57 (26) | 46.2 | 4.60x (26/26) / 4.07x (25/26) | 5.3 |
| clean | `stage1v4_plus_ndp` | 15.98 | 18.08 (12.39) | 8.31 (6.65) | 1.31 (26) | 46.2 | 2.79x (26/26) / 1.35x (21/26) | 107.2 |
| clean | `stage1v4_plus_spare`‡ | 15.98 | 29.82 (22.38) | 13.08 (9.84) | 8.83 (15) | 46.2 | 4.00x (24/26) / 2.10x (24/26) | 25.2 |
| clean | `oareg_official_plainvo` | 40.99 | 28.45 (18.33) | 28.83 (17.23) | 12.68 (26) | 46.2 | 4.33x (25/26) / 3.72x (24/26) | 43.9 |
| clean | `stage1v4_plus_oareg_official` | 15.98 | 22.95 (18.95) | 15.04 (14.09) | 12.54 (26) | 46.2 | 3.87x (25/26) / 2.65x (25/26) | 64.6 |
| clean | `egofreereg_full` (v2) | 24.65 | 10.17 (7.75) | 8.89 (4.81) | 0.15 (7) | 92.2 | 1.18x (19/26) / 1.34x (18/26) | 17.6 |
| clean | `egofreereg_s1s2s3v4` | 15.98 | 9.05 (6.56) | 7.74 (5.28) | 0.48 (11) | 89.5 | 1.02x (9/26) / 1.27x (11/26) | 27.8 |
| clean | `egofreereg_v6_s3only` (prior) | 15.98 | 8.81 (6.98) | **6.93 (4.36)** | 0.032 (2) | 97.5 | 1.01x (1/26) / 1.00x (0/26) | 27.8 |
| clean | **`egofreereg_v7`** | **15.98** | **8.76 (6.98)** | **6.93 (4.36)** | **0.003 (1)** | **98.9** | 1.00 (ref) | 44.8 |
| mid | `stage1v4_plus_cpd` | 18.41 | 58.52 (25.83) | 56.69 (19.99) | 39.51 (26) | 46.2 | 5.75x (26/26) / 5.95x (26/26) | 5.4 |
| mid | `stage1v4_plus_ndp` | 18.41 | 19.93 (13.08) | 11.83 (8.51) | 1.38 (26) | 46.2 | 2.39x (26/26) / 1.43x (25/26) | 42.2 |
| mid | `stage1v4_plus_spare`‡ | 18.41 | 29.37 (19.33) | 25.48 (16.80) | 6.91 (15) | 46.2 | 3.08x (24/26) / 3.18x (26/26) | 25.4 |
| mid | `oareg_official_plainvo` | 44.10 | 26.66 (23.01) | 31.02 (19.77) | 12.39 (26) | 46.2 | 3.37x (26/26) / 3.90x (25/26) | 30.2 |
| mid | `stage1v4_plus_oareg_official` | 18.41 | 23.93 (22.01) | 21.02 (17.17) | 12.49 (26) | 46.2 | 3.14x (26/26) / 3.09x (26/26) | 36.0 |
| mid | `egofreereg_full` (v2) | 20.93 | 10.19 (7.18) | 9.16 (5.64) | 1.88 (26) | 53.1 | 1.24x (18/26) / 1.33x (16/26) | 25.2 |
| mid | `egofreereg_s1s2s3v4` | 18.41 | 9.82 (6.51) | 9.49 (6.46) | 0.43 (11) | 81.8 | 1.05x (7/26) / 1.34x (22/26) | 28.6 |
| mid | `egofreereg_v6_s3only` (prior) | 18.41 | **9.35 (6.94)** | **7.53 (5.14)** | 0.174 (4) | 86.4 | 0.99x (2/26) / 1.00x (0/26) | 27.8 |
| mid | **`egofreereg_v7`** | **18.41** | 9.42 (**6.94**) | **7.53 (5.14)** | **0.081 (3)** | **90.2** | 1.00 (ref) | 49.1 |

- All external baseline geometric-mean error ratios satisfy two-sided paired Wilcoxon `p < .001` except `stage1v4_plus_ndp` clean EPE (`p = 0.007`). Witness-view overlay errors (`Wit. R / D`) for `egofreereg_v7` are `11.59 / 6.52 px` (`clean`) and `11.99 / 6.38 px` (`mid`), with `0.47` and `0.46 FPS` respectively (run times reflect fluctuating concurrent load on the shared A100 host).
- **Per-track comparison vs. `stage1v4_plus_ndp`:** on `mid` `TrackB_Surgical_AR` (n = 6), `egofreereg_v7` outperforms `stage1v4_plus_ndp` on mean/median EPE (`4.41 (2.53)` vs. `5.29 (3.09) mm`), ADD (`9.28` vs. `15.81 mm`), `Spur` (`0.324` vs. `0.793 mm`), and `Rtr` (`89.7%` vs. `50.0%`). On `clean` `TrackB_Surgical_AR`, `v7` achieves lower median EPE (`2.09` vs. `2.79 mm`) and `Spur` (`0.000` vs. `0.679 mm`) with slightly higher mean EPE (`5.67` vs. `5.17 mm`). On `clean` `TrackC_Medical_LargeDeform` (n = 9), mean EPE is comparable (`5.92` vs. `5.89 mm`) with lower median (`4.30` vs. `4.64 mm`); on `mid`, `v7` leads on both (`6.12 (4.89)` vs. `6.74 (5.30) mm`).
- Remote A100 and local CPU shard runs show minor cross-platform numerical differences (e.g., `clean` `egofreereg_v7` ADD `8.76` vs. `8.58 mm`, EPE `6.93` vs. `7.60 mm`), so all paired comparisons are computed strictly within the same machine and batch.

### Retrospective `test_holdout` Four-Noise Ladder (n = 26, Frozen Local CPU)

Logged in `outputs/splits_v3/holdout_v7_confirm_summary.json` and `holdout_v6_confirm_summary.json` (mean over sequences, median in parentheses; lower is better except `Rtr`).

| Noise | Method | ATE (mm) | Rigid ADD (mm) | Deform. EPE (mm) | Spur (n) | Rtr (%) | bBr |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | `egofreereg_full` (v2) | 22.38 | 10.13 (7.75) | 10.50 (4.85) | 0.22 (7) | 91.6 | 1.0 |
| clean | `egofreereg_v5_bal` | 19.23 | 8.70 (6.49) | 8.27 (5.32) | 0.03 (2) | 98.2 | 0.3 |
| clean | `egofreereg_v6_s2only` | 19.23 | 8.72 (6.49) | 8.28 (5.32) | 0.16 (4) | 97.6 | 0.5 |
| clean | `egofreereg_v6_s3only` | 19.23 | 8.66 (6.49) | **7.60 (4.38)** | 0.05 (2) | 98.2 | 0.3 |
| clean | `egofreereg_v6` | 19.23 | 8.66 (6.49) | 7.65 (4.43) | 0.18 (4) | 97.6 | 0.5 |
| clean | `egofreereg_v7_s2only` | 19.23 | **8.58 (6.49)** | 8.27 (5.32) | 0.04 (**1**) | **99.1** | **0.0** |
| clean | **`egofreereg_v7`** | **19.23** | **8.58 (6.49)** | **7.60 (4.38)** | 0.04 (**1**) | **99.1** | **0.0** |
| low | `egofreereg_full` (v2) | 23.85 | 10.94 (7.77) | 9.90 (4.87) | 0.76 (26) | 65.8 | 10.3 |
| low | `egofreereg_v5_bal` | 18.19 | 9.15 (7.67) | 8.45 (5.42) | 0.16 (3) | 92.8 | 1.5 |
| low | `egofreereg_v6_s2only` | 18.19 | 9.04 (7.41) | 8.45 (5.43) | 0.31 (5) | 93.0 | 1.5 |
| low | `egofreereg_v6_s3only` | 18.19 | 9.15 (7.67) | **7.52 (4.83)** | **0.15 (3)** | 92.8 | 1.5 |
| low | `egofreereg_v6` | 18.19 | 9.01 (7.22) | 7.53 (4.76) | 0.24 (5) | 93.0 | 1.5 |
| low | `egofreereg_v7_s2only` | 18.19 | 8.97 (7.65) | 8.45 (5.42) | 0.24 (4) | **94.8** | **0.8** |
| low | **`egofreereg_v7`** | **18.19** | **8.94 (7.65)** | **7.52 (4.83)** | 0.21 (4) | **94.8** | **0.8** |
| mid | `egofreereg_full` (v2) | 26.54 | 12.39 (7.03) | 10.67 (5.51) | 1.85 (26) | 52.4 | 14.9 |
| mid | `egofreereg_v5_bal` | 17.65 | **9.11 (6.80)** | 8.90 (6.25) | 0.35 (4) | 86.9 | 1.4 |
| mid | `egofreereg_v6_s2only` | 17.65 | 9.27 (6.97) | 8.90 (6.24) | 0.20 (4) | **88.7** | **0.7** |
| mid | `egofreereg_v6_s3only` | 17.65 | 9.20 (6.96) | 7.75 (5.19) | 0.22 (4) | 86.9 | 1.4 |
| mid | `egofreereg_v6` | 17.65 | 9.30 (6.98) | **7.74** (5.24) | 0.17 (5) | **88.7** | **0.7** |
| mid | `egofreereg_v7_s2only` | 17.65 | 9.20 (6.96) | 8.90 (6.25) | 0.20 (**3**) | **88.7** | 0.8 |
| mid | **`egofreereg_v7`** | **17.65** | 9.19 (6.96) | 7.75 (**5.19**) | **0.13 (3)** | **88.7** | 0.8 |
| high | `egofreereg_full` (v2) | 27.41 | 14.24 (10.66) | 13.34 (7.52) | 2.64 (26) | 46.4 | 16.9 |
| high | `egofreereg_v5_bal` | 20.29 | 11.71 (9.99) | 10.56 (8.37) | 0.28 (7) | **80.9** | **0.9** |
| high | `egofreereg_v6_s2only` | 20.29 | **11.51 (9.59)** | 10.65 (8.30) | 0.49 (8) | 77.8 | 2.0 |
| high | `egofreereg_v6_s3only` | 20.29 | 11.73 (9.86) | **9.39 (7.13)** | **0.13 (6)** | **80.9** | **0.9** |
| high | `egofreereg_v6` | 20.29 | 11.55 (9.90) | 9.43 (**7.13**) | 0.34 (8) | 77.8 | 2.0 |
| high | `egofreereg_v7_s2only` | 20.29 | 11.70 (9.99) | 10.56 (8.37) | 0.27 (**6**) | 80.0 | 1.2 |
| high | **`egofreereg_v7`** | **20.29** | 11.71 (9.99) | **9.39 (7.13)** | 0.19 (**6**) | 80.0 | 1.2 |

- Paired geometric mean ratios (`egofreereg_full` / `egofreereg_v7`) across `clean/low/mid/high`: ADD `1.19x/1.37x/1.28x/1.18x` (`15/21/19/18` of 26 wins) and EPE `1.28x/1.30x/1.37x/1.27x` (`17/17/17/14` of 26 wins). Against `egofreereg_v5_bal`, `v7` lowers EPE by `1.19x/1.24x/1.24x/1.19x` while keeping `static_def_spur_max = 0.00 mm` on static deformable twins across all four noise levels.
- Relative to `v6`, `v7` resolves the clipped-shaft regressions on `c3vd_sigmoid_t2_a` L2 (`4dct_P113_deep` L2 `bBr` `5 -> 0` clean, `3 -> 0` mid, `13 -> 0` high), outperforming `v6_s3only` at `clean` (`ADD 8.66 -> 8.58`, `Spur 0.05 -> 0.04`, `Rtr 98.2% -> 99.1%`, `bBr 0.3 -> 0.0`) and `mid` (`ADD 9.20 -> 9.19`, `Spur 0.22 -> 0.13`, `Rtr 86.9% -> 88.7%`, `bBr 1.4 -> 0.8`), and improving `low` ADD (`9.15 -> 8.94`), `Rtr` (`92.8% -> 94.8%`), and `bBr` (`1.5 -> 0.8`) with slightly higher mean `Spur` under `low` (`0.15 -> 0.21`) and `high` (`0.13 -> 0.19`, `bBr 0.9 -> 1.2`).
- The Track-C gain vs. `v5_bal` is concentrated on `4dct_P113_deep` (e.g., clean L1/L2/L3 EPE `8.80/10.85/9.91 -> 3.43/4.37/5.84 mm`), while the other 6 Track-C sequences increase on clean (`7.15 -> 8.59 mm`) and stay close on low/mid/high (`6.68 -> 7.13`, `6.35 -> 6.38`, `6.57 -> 6.71 mm`).

### Same-Machine Remote A100 `dev` Comparisons (n = 16)

Logged in `outputs/real_world_eval/remote_dev_sota_v7_summary.json` (includes official `OAReg` via `extended_sota.py` with `n_steps=80`, `max_pts=1024`). `†` indicates 1 numerical divergence (`stage1v4_plus_spare`, `clean`).

| Noise | Method | ATE (mm) | Rigid ADD (mm) | Deform. EPE (mm) | Spur (n) | Rtr (%) | s/seq |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | `egofreereg_v6_s3only` (prior) | 4.80 | 3.22 (2.49) | 4.92 (5.41) | 0.04 (1) | 99.8 | 14.12 |
| clean | **`egofreereg_v7`** | **4.80** | **3.24 (2.49)** | **4.92 (5.41)** | **0.04 (1)** | **99.8** | 41.72 |
| clean | `egofreereg_s1s2s3v4` | 4.80 | 4.26 (2.49) | 5.15 (5.72) | 0.25 (5) | 96.1 | 16.62 |
| clean | `egofreereg_full` (v2) | 15.93 | 8.03 (3.14) | 8.68 (5.72) | 0.01 (2) | 98.7 | 12.48 |
| clean | `stage1v4_plus_cpd` | 4.80 | 25.83 (16.75) | 23.51 (14.19) | 18.21 (16) | 43.8 | 3.40 |
| clean | `stage1v4_plus_ndp` | 4.80 | 17.47 (7.65) | 8.34 (7.18) | 1.59 (16) | 43.8 | 26.45 |
| clean | `stage1v4_plus_spare`† | 4.80 | 24.69 (13.49) | 11.22 (6.17) | 7.45 (9) | 43.8 | 9.77 |
| clean | `oareg_official_plainvo` | 27.89 | 31.40 (14.35) | 28.29 (9.74) | 14.19 (16) | 43.8 | 26.95 |
| clean | `stage1v4_plus_oareg_official` | 4.80 | 21.87 (10.23) | 16.33 (7.71) | 14.49 (16) | 43.8 | 27.72 |
| mid | `egofreereg_v6_s3only` (prior) | 8.72 | 4.83 (4.95) | 5.96 (6.70) | 0.11 (2) | 98.0 | 18.01 |
| mid | **`egofreereg_v7`** | **8.72** | **4.83 (4.96)** | **5.96 (6.70)** | **0.11 (2)** | **98.0** | 60.90 |
| mid | `egofreereg_s1s2s3v4` | 8.72 | 6.02 (5.33) | 6.25 (7.08) | 0.19 (4) | 96.5 | 15.77 |
| mid | `egofreereg_full` (v2) | 21.05 | 11.12 (6.26) | 10.58 (6.03) | 2.23 (16) | 46.1 | 21.77 |
| mid | `stage1v4_plus_cpd` | 8.72 | 73.23 (16.87) | 77.33 (14.94) | 52.43 (16) | 43.8 | 3.50 |
| mid | `stage1v4_plus_ndp` | 8.72 | 17.25 (7.54) | 8.76 (8.58) | 1.64 (16) | 43.8 | 137.59 |
| mid | `stage1v4_plus_spare` | 8.72 | 22.64 (9.65) | 13.23 (9.20) | 3.63 (9) | 43.8 | 9.98 |
| mid | `oareg_official_plainvo` | 39.64 | 29.09 (13.50) | 25.72 (13.26) | 15.40 (16) | 43.8 | 111.90 |
| mid | `stage1v4_plus_oareg_official` | 8.72 | 22.74 (12.52) | 22.57 (11.21) | 15.63 (16) | 43.8 | 122.32 |

- Paired geometric mean ratios (baseline / `egofreereg_v7`): on `clean`, `8.44x/4.76x` vs. `stage1v4_plus_cpd`, `4.31x/1.71x` vs. `stage1v4_plus_ndp`, `5.58x/1.95x` vs. `stage1v4_plus_spare` (non-divergent), `7.95x/3.89x` vs. `oareg_official_plainvo`, and `6.44x/2.92x` vs. `stage1v4_plus_oareg_official`; on `mid`, `8.82x/6.89x`, `2.73x/1.47x`, `2.95x/2.01x`, `5.01x/3.43x`, and `4.18x/3.02x` respectively.
- On `mid` `TrackB_Surgical_AR` (n = 3), `stage1v4_plus_ndp` attains lower mean EPE (`2.07` vs. `4.37 mm`, driven by `4dct_P107` L3: `2.80` vs. `10.77 mm`), while `v7` achieves lower median EPE (`1.21` vs. `1.73 mm`), lower ADD (`4.32/4.88` vs. `6.60/6.34 mm`), lower `Spur` (`0.00` vs. `0.78 mm`), and higher `Rtr` (`93.1%` vs. `50.0%`). Elevated `mid` GPU runtimes (`111.90–137.59 s/seq`) and `v7` remote CPU runtimes (`41.72` and `60.90 s/seq`) reflect heavy concurrent load on the shared A100 host.

### Prospective Stress Suites (`stress_v3` & `stress_v6_probes`)

Mean per-regime errors (`egofreereg_full` -> `egofreereg_v7` for `stress_v3`, `v5_bal` -> `v7` for `stress_v6_probes`), logged in `outputs/splits_v3/v7_stress_{clean,mid}/` and `v7_probes_{clean,mid,high}/`.

| Suite / Regime (n) | Noise | Key Change | Spur | Rtr (%) |
| :--- | :--- | :--- | ---: | ---: |
| `Stress_Degenerate_Plane` (3) | clean / mid | ATE `222.29 -> 127.35` / `228.28 -> 125.08` mm | `0.57 -> 0.00` / `1.56 -> 0.34` | `46.1 -> 99.0` / `50.0 -> 73.5` |
| `Stress_Rapid_Recovery` (2) | clean / mid | ATE `105.69 -> 10.00` / `113.62 -> 5.89` mm | `0.07 -> 0.00` / `1.18 -> 0.00` | `57.4 -> 97.1` / `50.0 -> 63.2` |
| `Stress_Coarse_Mesh` (3: `50/182/710v`) | clean / mid | ADD `12.50 -> 1.45` / `12.53 -> 1.90` mm | `1.41 -> 0.00` / `2.78 -> 0.00` | `20.6 -> 50.0` / `50.0 -> 50.0` |
| `Stress_Intermittent_Deform` (2) | clean / mid | EPE `10.34 -> 10.65` / `19.98 -> 10.90` mm | `0.00 -> 0.00` / `1.96 -> 0.00` | `50.0 -> 89.1` / `50.0 -> 65.2` |
| `Stress_Mild_vs_Large_Deform` (2) | clean / mid | EPE `5.00 -> 4.89` / `5.24 -> 5.01` mm | `0.38 -> 0.52` / `2.06 -> 0.00` | `63.2 -> 69.1` / `41.2 -> 72.1` |
| `Stress_Counterfactual_Unseen` (2) | clean / mid | EPE `15.12 -> 6.86` / `18.32 -> 5.43` mm | `0.00 -> 0.00` / `0.93 -> 0.00` | `100.0 -> 100.0` / `7.4 -> 100.0` |
| `Stress_Concave_OpenShell` (2) | clean / mid / high | EPE `20.85 -> 7.08` / `22.00 -> 6.92` / `19.71 -> 6.77` mm | `0.00` / `0.00` / `0.00` | `98.5` / `98.5` / `95.6` |
| `Stress_Clipped_Shaft` (2) | clean / mid / high | ADD `5.83` / `5.63` / `5.74` (v2: `15.10/15.60/44.77`) mm | `0.00` / `0.00` / `0.00` | `100.0` / `100.0` / `100.0` |

### Extended Real-World Stage 1-v4 Validation

Logged in `outputs/real_world_eval/{c3vd_real_v4,extended_real_sem_v4,bonn_rx_check_local,real_sem_pnp_local}.json` (camera-tracking only; no 3D deformable ground truth exists on these streams):

- **C3VD (3 sequences, strides 1/2/3).** `stage1_v4` yields mean ATE `0.34 / 0.71 / 0.76 mm` (vs. `plain_vo` `0.45 / 0.72 / 1.72 mm`) and reduces median Mahalanobis residuals vs. `stage1_full` from `15.26 -> 2.37` (`s=1`), `26.46 -> 4.06` (`s=2`), and `24.58 -> 2.77` (`s=3`).
- **6 dynamic RGB-D segments (`tum_walking_xyz`, `tum_walking_rpy`, `bonn_balloon`).** With `semantic_comb` masks vs. unmasked `plain_vo`, `stage1_v4` lowers mean ATE `180.63 -> 70.20 mm`, mean SE(3) ATE `62.22 -> 26.25 mm`, mean held-out reprojection `14.50 -> 13.43 px`, and mean median Mahalanobis residual `325.70 -> 16.98` (median across the 6 segments: `87.32 -> 4.26` vs. `stage1_full` `semantic_comb`; mean `305.96`). Because the observability gate fired on `0.0%` of frames and all frame transitions succeeded via optical flow without wide-baseline recovery on these C3VD and dynamic RGB-D sequences, `stage1_full` and `stage1_v4` yield identical trajectories (save `0.01 mm/°/px` rounding differences on C3VD `trans_t2_a`), and the gain appears in covariance calibration. Against local `sift_pnp` (`semantic_comb`, raw ATE), `stage1_v4` is lower on 3/4 non-`xyz` segments (`rpy_seg1` `26.03 vs. 32.16`, `rpy_seg2` `19.08 vs. 24.74`, `bonn_seg2` `129.54 vs. 203.34`; `bonn_seg1` `124.57 vs. 92.18`).
- **Bonn `balloon` out-of-sample `R_x` alignment.** Using a rigid frame alignment fitted on frames `300–430` and evaluated on disjoint segments, `stage1_v4` drops `seg1` ATE `124.64 -> 23.41 mm` (ARE `0.53°`; `plain_vo` `72.82 mm`) and `seg2` ATE `129.34 -> 85.54 mm` (ARE `0.55°`; `plain_vo` `98.28 mm`).

## Archived v2 Reference Numbers (Full 42 Sequences)

Preserved from `outputs/benchmark_suite_v2/` (mean, median in parentheses; `†` excludes finite SPARE divergences `>=1000 mm` on non-watertight `simple_muscle`). Pipelines sharing a front-end have identical camera `ATE` by construction (`PlainVO-Poly`, `CPD`, `NDP`, and `SPARE` share unmasked odometry; `Stage 1+SPARE` shares `EgoFreeReg`'s poses); on Track-A and the counterfactual twins, `SPARE` reports `0.00 mm` rigid warp (consistent with rigid pre-alignment fallback or zero non-rigid warp; per-frame exit codes were not logged).

| Track | Metric | CamFrame-Rigid | PlainVO-Poly | CPD | NDP | SPARE | Stage 1+SPARE | EgoFreeReg (v2) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Track-A (12) | ATE (mm) | 537 (639) | 84.4 (38.1) | 84.4 (38.1) | 84.4 (38.1) | 84.4 (38.1) | 51.2 (4.04) | 51.2 (4.04) |
| Track-A (12) | Rigid ADD (mm) | 131 (131) | 35.7 (16.3) | 65.1 (42.0) | 61.2 (42.1) | 76.8 (57.5) | 61.7 (54.7) | 13.7 (3.52) |
| Track-A (12) | Deform. EPE (mm) | 166 (145) | 40.8 (19.5) | 76.3 (51.3) | 56.3 (23.4) | 59.1 (28.1) | 24.0 (22.2) | 16.7 (8.95) |
| Twins (6) | Rigid ADD (mm) | 85.1 (1.07) | 5.99 (6.07) | 36.4 (35.9) | 18.2 (7.07) | 20.2 (4.11) | 17.9 (1.91) | 1.66 (1.69) |
| Twins (6) | Deform. EPE (mm) | 118 (8.17) | 7.35 (7.24) | 41.3 (36.8) | 9.47 (8.88) | 12.3 (6.20) | 6.85 (2.86) | 4.27 (3.89) |
| Track-B (9) | Rigid ADD (mm) | 25.1 (26.9) | 12.4 (12.1) | 18.5 (18.1) | 11.0 (9.89) | 17.7 (17.5) | 17.0 (15.8) | 9.99 (10.3) |
| Track-B (9) | Deform. EPE (mm) | 21.4 (18.3) | 8.83 (7.11) | 13.5 (14.3) | 6.43 (4.36) | 9.70 (9.76) | 9.01 (7.47) | 6.64 (4.64) |
| Track-C (15) | Rigid ADD (mm) | 24.1 (27.7) | 11.2 (10.3) | 19.4 (17.8) | 13.6 (11.3) | 16.9 (15.9) | 14.9 (13.0) | 8.55 (8.03) |
| Track-C (15) | Deform. EPE (mm) | 24.0 (18.5) | 8.39 (7.32) | 15.2 (16.0) | 9.17 (8.48) | 10.2† (8.11) | 7.01† (6.37) | 5.59 (4.35) |

## Known Limitations

- Same-machine external baselines on `test_holdout` and `dev` cover `clean` and `mid` sensing; the `low`/`high` `test_holdout` noise levels compare internal EgoFreeReg configurations only. Recent 3D trackers/estimators such as FoundationPose and MegaSaM are not yet evaluated.
- Real-world videos lack 3D deformable object ground truth, so real-sensor validation covers camera tracking, reprojection, and covariance calibration only.
- Multi-frame field-of-view exits of slender shafts combined with heavy sensing noise (e.g., `c3vd_sigmoid_t2_a` L2 at high noise) can still cause single-frame routing excursions, and planar low-texture degeneration still exhibits substantial drift (`Stress_Degenerate_Plane` ATE `125–127 mm`).
- `egofreereg_v7` slightly raises clean EPE on non-`4dct_P113_deep` Track-C holdout sequences (`7.15 -> 8.59 mm`). While `v7` outperforms `stage1v4_plus_ndp` on `mid` `TrackB_Surgical_AR` in `test_holdout` (n = 6: `4.41` vs. `5.29 mm` mean EPE), the smaller `dev` split (n = 3) shows a mean-EPE gap (`4.37` vs. `2.07 mm`, driven by `4dct_P107` L3).
- Monocular Depth Anything V2 inputs remain uncalibrated (v2 Track-A/B/C ADD `219/57.7/64.3 mm`), and prototype CPU throughput is ~`0.46–0.47 FPS` on the shared remote A100 host (`test_holdout`, `mid`/`clean`), ~`0.40–0.63 FPS` on `dev`, and ~`0.44–0.49 FPS` on local CPU shards (`test_holdout`).

## Repository Layout

```text
configs/
  benchmark_splits_v3.json      entity-disjoint v2 dev/test_holdout manifest, stress regimes, real-world roles
egofreereg/
  geometry/   SE(3) utilities, polyrigid blending, ray-casting rasteriser
  sim/        asset loaders (ScanNet, YCB, C3VD, 4D-CT, LungCT, TUM/Bonn) and sequence generator
  methods/    stage1_ego_decouple.py, stage2_strain_router.py, stage3_dual_reg.py,
              external_sota.py, extended_sota.py, pipeline.py
  eval/       metrics.py, splits.py
scripts/
  run_benchmark_suite.py        builds v2 sequences, runs methods/ablations with split/noise/lockfile support
  build_track_c_and_merge.py    generates Track-C sequences and merges benchmark_v2.npz
  build_stress_suite_v3.py      renders prospective stress_v3.npz (14 sequences)
  build_stress_v6_probes.py     renders prospective stress_v6_probes.npz (4 sequences)
  verify_splits_and_bench.py    verifies split disjointness and summarizes stress_v3 runs
  run_deformation_sweep.py      deformation-amplitude sweep (outputs/deformation_sweep)
  run_real_world_validation.py  Stage 1 validation on TUM RGB-D and C3VD
  eval_real_v4_local.py         local Stage 1-v4 validation on TUM (xyz, rpy) and Bonn balloon
  run_remote_c3vd_sota_v4.py    remote A100 C3VD v4, semantic TUM/Bonn, and dev SOTA evaluation
  run_remote_holdout_sota.py    remote A100 same-machine test_holdout SOTA evaluation (clean/mid)
  run_extended_datasets.py      availability probe and loader helper for extended real datasets
  export_qualitative.py, merge_qualitative_results.py, audit_simulator.py,
  check_mesh_density.py, check_mesh_discretization.py, check_polyrigid_capacity.py,
  profile_sota_once.py, smoke_check_v3.py, paper_stats.py
  launch_local.py, launch_job.sh, launch_shards.sh, launch_v2_benchmark.sh,
  stop_one.sh, stop_jobs.sh     local/server shard launch and stop helpers
outputs/      JSON/JSONL evaluation logs only: splits_v3/ (locks, dev/stress/probe/holdout runs),
              real_world_eval/ (C3VD v4, TUM/Bonn, dev and test_holdout SOTA clean/mid), benchmark_suite_v3_{clean,noisy},
              v3_local_ablation, legacy benchmark_suite_v2/noisy_v2/mono/timing, deformation_sweep,
              audit/simulator_self_audit.json, mesh_density_check.json, mesh_discretization.json,
              polyrigid_capacity.json
tools/remote_sync.py            optional SSH sync helper (reads credentials from local .env, never committed)
```

## Environment & Reproduction

Install dependencies via `environment.yml`, `requirements.txt`, or `pyproject.toml`. Manuscript sources, rendered figures, and videos are intentionally not distributed here.

```bash
# Render stress suites and verify entity-disjoint splits
python scripts/build_stress_suite_v3.py
python scripts/build_stress_v6_probes.py
python scripts/verify_splits_and_bench.py

# Evaluate adopted v7 on retrospective test_holdout (mid noise)
python scripts/run_benchmark_suite.py \
  --sequences outputs/sequences/benchmark_v2.npz \
  --split test_holdout --sensor_noise mid \
  --methods egofreereg_v7 --out_dir outputs/splits_v3/repro_holdout_mid

# Local real-world Stage 1-v4 validation and remote same-machine SOTA benchmarks
python scripts/eval_real_v4_local.py
python scripts/run_remote_c3vd_sota_v4.py --part sota_dev --noise mid
python scripts/run_remote_holdout_sota.py --noise mid \
  --methods stage1v4_plus_cpd,stage1v4_plus_ndp,stage1v4_plus_spare,oareg_official_plainvo,stage1v4_plus_oareg_official,egofreereg_v7 \
  --out_name sota_holdout_mid_repro.jsonl
```

## External Baselines & Dataset Paths

Published external baselines are invoked via `egofreereg/methods/external_sota.py` (`pycpd` for CPD, official `DeformationPyramid` on GPU, and C++ OpenMP `SPARE` with 45 s per-frame timeout fallback) and `egofreereg/methods/extended_sota.py` (official `OAReg` `Siren` + `barycenter_kneighbors_graph` with isolated module loading, `n_steps=80`, `max_pts=1024`, and `torch.cdist` L1 correntropy Chamfer loss). Point these environment variables to local third-party assets (**not** redistributed here): `EGOFREEREG_SCANNET`, `EGOFREEREG_YCB`, `EGOFREEREG_DEFORM`, `EGOFREEREG_C3VD`, `EGOFREEREG_4DCT`, `EGOFREEREG_LUNGCT`, `EGOFREEREG_TUM`, `EGOFREEREG_TUM_RPY`, `EGOFREEREG_BONN`, `EGOFREEREG_EXT_REAL`, `EGOFREEREG_THIRD_PARTY`, `EGOFREEREG_DA2_DIR`, plus runtime toggles `EGOFREEREG_DEVICE`, `EGOFREEREG_SEG_DEVICE`, and `EGOFREEREG_THREADS`.

## Authors & Contact

- **Ranyang Li** (Corresponding author, `lry@haut.edu.cn`) — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China
- **Nan Wei** — Department of Respiratory Medicine, Henan Provincial People's Hospital, Zhengzhou 450003, China
- **Zhipeng Lin** — State Key Laboratory of Virtual Reality Technology and Systems, Beihang University, Beijing 100191, China
- **Wufeng Liu** — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China
- **Chao Fan** — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China
- **JunJun Pan** — State Key Laboratory of Virtual Reality Technology and Systems, Beihang University, Beijing 100191, China

## License

The code is released under the MIT License (see `LICENSE`). This repository contains only code and numerical evaluation logs (JSON/JSONL); third-party datasets, raw assets, and derived images or videos are **not** redistributed here. Download each dataset directly from its original source under its own terms:

| Source | Terms |
|---|---|
| [C3VD](https://durrlab.github.io/C3VD/) colonoscopy phantom data | CC BY-NC-SA 4.0 |
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) benchmark | CC BY 4.0 |
| Bonn RGB-D Dynamic (`rgbd_bonn_balloon`) | see dataset release terms |
| ScanNet indoor scenes | [ScanNet Terms of Use](https://kaldir.vc.in.tum.de/scannet/ScanNet_TOS.pdf) (non-commercial research and education) |
| [YCB](https://registry.opendata.aws/ycb-benchmarks/) object models | CC BY 4.0 |
| [Learn2Reg LungCT](https://zenodo.org/records/3835682) | CC BY 4.0 |
| [Multi-breath 4DCT](https://doi.org/10.5281/zenodo.10105598) of lung cancer patients | CC BY 4.0 |
| [Kaolin](https://github.com/NVIDIAGameWorks/kaolin) sample meshes | see the Kaolin repository |
