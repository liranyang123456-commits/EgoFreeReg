# EgoFreeReg

Code, benchmark generator, and evaluation logs for
**"EgoFreeReg: Ego-Motion Decoupled Rigid-to-Deformable 3D Registration for Free-View Augmented and Mixed Reality"** (IEEE TVCG submission).

EgoFreeReg registers known meshes of rigid and deforming targets in a fixed world frame from an RGB-D stream of a moving camera. It (1) estimates the camera motion from the static background only, (2) tests each target for rigidity with scores that a rigid camera-pose error does not change, and (3) registers rigid targets with an object-centered SE(3) solver and deforming targets with a coarse-to-fine polyrigid model. The repository also includes **EgoFreeAR-Bench v2**, a 42-sequence rendered benchmark generator with full-surface 3D ground truth, eight unseen witness cameras, counterfactual twins with a single source of motion, surgical AR with mild respiration, and medical targets with large deformation.

## Key Results & Scope

Across **EgoFreeAR-Bench v2** (42 sequences, 18 frames each, 320x240) and real sensor streams (**TUM RGB-D** dynamic office and **C3VD** colonoscopy phantoms), logged in `outputs/`:

- **Free-view gauge collapse.** Camera-frame registration averages 1.86 px in the tracking view yet degrades to 20.3 px in unseen witness views on Track-A. EgoFreeReg has similar errors in both (2.19 px tracking vs. 2.48 px witness).
- **Comparison with controlled and published pipelines (42 sequences).** Across all 42 sequences, EgoFreeReg has the best mean rank (`2.03` over 9 pipelines across 5 metrics). Relative to the four controlled reference pipelines, geometric mean error ratios favor EgoFreeReg by 2.21x--4.43x on rigid ADD and 1.74x--4.99x on deforming EPE. Against published non-rigid baselines, EgoFreeReg has lower pooled error than CPD (TPAMI'10: 5.15x ADD, 4.06x EPE), NDP (NeurIPS'22: 3.15x ADD, 1.88x EPE), SPARE (TPAMI'25: 4.21x ADD, 2.33x non-divergent EPE), and Stage 1 + SPARE (3.43x ADD, 1.54x non-divergent EPE).
- **Large-deformation medical validation (Track-C, n=15).** On Learn2Reg LungCT single-lobe organs, deep-inspiration 4D-CT, and anatomical muscle retraction (2.8--5.7 mm non-rigid amplitude), EgoFreeReg has the lowest mean and median rigid and deforming error and beats All-Rigid on 15/15 sequences (1.24x EPE, p < .001).
- **Real-world Stage 1 validation.** On TUM RGB-D `fr3/walking_xyz` (dynamic pedestrians + DeepLabV3 semantic person mask), Stage 1 lowers camera ATE from 514 mm to 74.9 mm (-85.4%) on Segment 1 and from 262 mm to 47.0 mm (-82.1%) on Segment 2, reducing held-out reprojection drift to 4.10--5.65 px. On three real C3VD colonoscopy phantom sequences, Stage 1 outperforms plain VO on `desc_t4_a_down` (0.37 -> 0.26 mm) and `trans_t2_a` (0.82 -> 0.53 mm), while staying sub-millimeter on `sigmoid_t2_a` (0.15 vs. 0.22 mm; Fisher gate triggered on 0.0% of frames).
- **Known limitations.** (i) On mild-deformation Track-B (0.3--0.4 mm), official NDP achieves slightly lower mean/median EPE (6.43/4.36 vs. 6.64/4.64 mm, p = .91); (ii) SPARE incurs finite numerical divergences on non-watertight `simple_muscle` (clean Stage 1+SPARE L1, clean SPARE L2/L3, noisy SPARE L2); (iii) sensor noise (0.5% depth) drops Track-A router accuracy from 91.9% to 51.2%; (iv) rapid head-turns (L3, up to 61.5 px background motion per frame) remain challenging (ATE 194 mm; the unmasked variant reaches 77.6 mm there); (v) coarse rigid meshes mislead the router (50- and 182-vertex instrument meshes are routed mostly to the deformable branch; see `outputs/mesh_density_check.json` and `outputs/mesh_discretization.json`); (vi) the monocular Depth Anything V2 extension fails (Track-A/B/C ADD 219/57.7/64.3 mm); (vii) prototype throughput is 3.9 FPS (local single-thread CPU) and 0.40 FPS (cloud CPU shards; NDP on A100 GPU runs at 0.06 FPS).

## Logged Summary Numbers

Mean over sequences (median in parentheses). Lower is better. `†` excludes finite SPARE numerical divergences (`>=1000 mm`) on non-watertight `simple_muscle`.

| Track | Metric | CamFrame-Rigid | PlainVO-Poly | CPD | NDP | SPARE | Stage 1+SPARE | EgoFreeReg |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| Track-A (12) | ATE (mm) | 537 (639) | 84.4 (38.1) | 84.4 (38.1) | 84.4 (38.1) | 84.4 (38.1) | 51.2 (4.04) | 51.2 (4.04) |
| Track-A (12) | Rigid ADD (mm) | 131 (131) | 35.7 (16.3) | 65.1 (42.0) | 61.2 (42.1) | 76.8 (57.5) | 61.7 (54.7) | 13.7 (3.52) |
| Track-A (12) | Deform. EPE (mm) | 166 (145) | 40.8 (19.5) | 76.3 (51.3) | 56.3 (23.4) | 59.1 (28.1) | 24.0 (22.2) | 16.7 (8.95) |
| Twins (6) | Rigid ADD (mm) | 85.1 (1.07) | 5.99 (6.07) | 36.4 (35.9) | 18.2 (7.07) | 20.2 (4.11) | 17.9 (1.91) | 1.66 (1.69) |
| Twins (6) | Deform. EPE (mm) | 118 (8.17) | 7.35 (7.24) | 41.3 (36.8) | 9.47 (8.88) | 12.3 (6.20) | 6.85 (2.86) | 4.27 (3.89) |
| Track-B (9) | Rigid ADD (mm) | 25.1 (26.9) | 12.4 (12.1) | 18.5 (18.1) | 11.0 (9.89) | 17.7 (17.5) | 17.0 (15.8) | 9.99 (10.3) |
| Track-B (9) | Deform. EPE (mm) | 21.4 (18.3) | 8.83 (7.11) | 13.5 (14.3) | 6.43 (4.36) | 9.70 (9.76) | 9.01 (7.47) | 6.64 (4.64) |
| Track-C (15) | Rigid ADD (mm) | 24.1 (27.7) | 11.2 (10.3) | 19.4 (17.8) | 13.6 (11.3) | 16.9 (15.9) | 14.9 (13.0) | 8.55 (8.03) |
| Track-C (15) | Deform. EPE (mm) | 24.0 (18.5) | 8.39 (7.32) | 15.2 (16.0) | 9.17 (8.48) | 10.2† (8.11) | 7.01† (6.37) | 5.59 (4.35) |

All per-sequence metrics and summaries are stored as JSON/JSONL files in `outputs/` and can be queried via `scripts/paper_stats.py`.

## Repository Layout

```text
egofreereg/
  geometry/   SE(3) utilities, polyrigid blending, ray-casting rasteriser
  sim/        asset loaders (ScanNet, YCB, C3VD, 4D-CT, LungCT) and sequence generator
  methods/    stage1_ego_decouple.py, stage2_strain_router.py, stage3_dual_reg.py,
              external_sota.py, extended_sota.py, pipeline.py
  eval/       metrics
scripts/
  run_benchmark_suite.py        builds the 42 v2 sequences, runs methods/ablations, writes outputs/benchmark_suite_v2
  build_track_c_and_merge.py    generates Track-C large-deformation sequences and merges benchmark_v2.npz
  run_deformation_sweep.py      deformation-amplitude sweep (outputs/deformation_sweep)
  run_real_world_validation.py  Stage 1 validation on TUM RGB-D and C3VD (outputs/real_world_eval)
  run_extended_datasets.py      availability probe and evaluation helper for extended real datasets
  export_qualitative.py         exports method outputs and sequence bundles
  merge_qualitative_results.py  replaces one method's results in exported bundles
  audit_simulator.py            simulator self-check (outputs/audit)
  check_mesh_density.py         instrument mesh-density check
  check_mesh_discretization.py  canonical rigidity score check across mesh densities
  check_polyrigid_capacity.py   upper-bound fit capacity check of the polyrigid model
  profile_sota_once.py          single-frame / single-sequence profiler for CPD, NDP, and SPARE
  smoke_check_v3.py             sanity run on one Track-A (L2) and one Track-B (L2) sequence
  paper_stats.py                statistics computation helpers over outputs/ JSON/JSONL logs
  launch_local.py, launch_job.sh, launch_shards.sh, launch_v2_benchmark.sh,
  stop_one.sh, stop_jobs.sh     local/server shard launch and stop helpers
outputs/      JSON/JSONL evaluation logs only (benchmark_suite_v2, benchmark_suite_noisy_v2,
              benchmark_suite, benchmark_suite_noisy, benchmark_mono, benchmark_timing,
              deformation_sweep, real_world_eval/real_world_summary.json, audit/simulator_self_audit.json,
              mesh_density_check.json, mesh_discretization.json, polyrigid_capacity.json)
tools/remote_sync.py   optional SSH sync helper (reads credentials from a local .env, never committed)
```

## Environment & Reproduction

Install dependencies using `environment.yml`, `requirements.txt`, or `pyproject.toml`. Note that the manuscript sources, rendered figures, and supplementary video are intentionally not distributed in this repository—only the code, benchmark generator, and evaluation logs needed for reproduction.

## External Baselines & Dataset Paths

Published external non-rigid baselines are invoked via `egofreereg/methods/external_sota.py` (`pycpd` for CPD, official `DeformationPyramid` on GPU, and official C++ OpenMP `SPARE` binary with 45 s per-frame timeout fallback). Point the following environment variables to local copies of third-party assets (**not** redistributed here): `EGOFREEREG_SCANNET`, `EGOFREEREG_YCB`, `EGOFREEREG_DEFORM`, `EGOFREEREG_C3VD`, `EGOFREEREG_4DCT`, `EGOFREEREG_TUM`, `EGOFREEREG_THIRD_PARTY`, and `EGOFREEREG_DA2_DIR`.

## Authors & Contact

- **Ranyang Li** (Corresponding author, `lry@haut.edu.cn`) — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China
- **Nan Wei** — Henan Provincial People's Hospital, People's Hospital of Zhengzhou University, Zhengzhou 450003, China
- **Zhipeng Lin** — State Key Laboratory of Virtual Reality Technology and Systems, Beihang University, Beijing 100191, China
- **Wufeng Liu** — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China
- **Chao Fan** — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China
- **JunJun Pan** — State Key Laboratory of Virtual Reality Technology and Systems, Beihang University, Beijing 100191, China

## License

The code is released under the MIT License (see `LICENSE`). This repository contains only code and numerical evaluation logs (JSON/JSONL); third-party datasets, raw assets, and derived images or videos are **not** redistributed here. To reproduce the experiments, download each dataset directly from its original source under its own terms:

| Source | Terms |
|---|---|
| [C3VD](https://durrlab.github.io/C3VD/) colonoscopy phantom data | CC BY-NC-SA 4.0 |
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) benchmark | CC BY 4.0 |
| ScanNet indoor scenes | [ScanNet Terms of Use](https://kaldir.vc.in.tum.de/scannet/ScanNet_TOS.pdf) (non-commercial research and education) |
| [YCB](https://registry.opendata.aws/ycb-benchmarks/) object models | CC BY 4.0 |
| [Learn2Reg LungCT](https://zenodo.org/records/3835682) | CC BY 4.0 |
| [Multi-breath 4DCT](https://doi.org/10.5281/zenodo.10105598) of lung cancer patients | CC BY 4.0 |
| [Kaolin](https://github.com/NVIDIAGameWorks/kaolin) sample meshes | see the Kaolin repository |
