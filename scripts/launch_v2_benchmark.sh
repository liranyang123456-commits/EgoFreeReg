#!/usr/bin/env bash
set -euo pipefail
cd /data/ego_free_view_reg
PY=/data/miniconda/envs/torch/bin/python
PY_MONO=/data/ego_motion_3DGaussian/.venv/bin/python
SEQ=outputs/sequences/benchmark_v2.npz
OUT=outputs/benchmark_suite_v2
OUT_GPU=outputs/benchmark_suite_v2_gpu
OUT_MONO=outputs/benchmark_suite_v2_mono
OUT_NOISY=outputs/benchmark_suite_noisy_v2
mkdir -p "$OUT" "$OUT_GPU" "$OUT_MONO" "$OUT_NOISY"

# Wave 1: 21 parallel CPU shards (hide GPU so torch.cuda.synchronize never allocates CUDA context)
N_CPU=21
for i in $(seq 0 $((N_CPU-1))); do
  setsid nohup env CUDA_VISIBLE_DEVICES="" EGOFREEREG_DEVICE=cpu EGOFREEREG_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" -u scripts/run_benchmark_suite.py \
    --num_frames 18 --sequences "$SEQ" --out_dir "$OUT" \
    --shard "$i/$N_CPU" --methods all --exclude ndp_neurips22,egofreereg_mono_da2 \
    > "$OUT/run.shard$i.log" 2>&1 < /dev/null &
done

# Wave 2: 6 parallel GPU shards for NDP (NeurIPS'22; ~22 MB VRAM each)
N_GPU=6
for i in $(seq 0 $((N_GPU-1))); do
  setsid nohup env EGOFREEREG_DEVICE=cuda EGOFREEREG_THREADS=1 OMP_NUM_THREADS=1 \
    "$PY" -u scripts/run_benchmark_suite.py \
    --num_frames 18 --sequences "$SEQ" --out_dir "$OUT_GPU" \
    --shard "$i/$N_GPU" --methods ndp_neurips22 \
    > "$OUT_GPU/run.ndp.$i.log" 2>&1 < /dev/null &
done

# Wave 3: 1 GPU shard for Depth-Anything-V2 Mono extension (uses .venv with transformers)
setsid nohup env EGOFREEREG_DEVICE=cuda EGOFREEREG_THREADS=2 OMP_NUM_THREADS=2 \
  "$PY_MONO" -u scripts/run_benchmark_suite.py \
  --num_frames 18 --sequences "$SEQ" --out_dir "$OUT_MONO" \
  --shard 0/1 --methods egofreereg_mono_da2 \
  > "$OUT_MONO/run.mono.log" 2>&1 < /dev/null &

# Wave 4: 7 parallel CPU shards for noisy-sensor stress test (7 key pipelines x 42 seqs => 6 seqs/shard)
N_NOISY=7
for i in $(seq 0 $((N_NOISY-1))); do
  setsid nohup env CUDA_VISIBLE_DEVICES="" EGOFREEREG_DEVICE=cpu EGOFREEREG_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" -u scripts/run_benchmark_suite.py \
    --num_frames 18 --sequences "$SEQ" --out_dir "$OUT_NOISY" --sensor_noise noisy \
    --shard "$i/$N_NOISY" --methods cam_centric_rigid_track,no_ego_ed_nrr,naive_vo_icp_polyrigid,oareg_neural_nrr,spare_tpami25,stage1_plus_spare,egofreereg_full \
    > "$OUT_NOISY/run.shard$i.log" 2>&1 < /dev/null &
done

sleep 2
echo "LAUNCHED: $N_CPU CPU + $N_GPU NDP-GPU + 1 Mono-GPU + $N_NOISY Noisy = 32 shards"
ps aux | grep run_benchmark_suite.py | grep -v grep | wc -l
