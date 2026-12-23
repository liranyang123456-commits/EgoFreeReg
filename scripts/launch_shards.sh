#!/usr/bin/env bash
# Registration stages run on the CPU by default (set EGOFREEREG_DEVICE=cuda to use the GPU for Branch B).
export EGOFREEREG_DEVICE=${EGOFREEREG_DEVICE:-cpu}
# One thread per process by default: with several processes on a machine with a CPU quota, larger thread
# pools (PyTorch, OpenCV, BLAS) only slow each other down.
export EGOFREEREG_THREADS=${EGOFREEREG_THREADS:-1}
export OMP_NUM_THREADS=$EGOFREEREG_THREADS OPENBLAS_NUM_THREADS=$EGOFREEREG_THREADS MKL_NUM_THREADS=$EGOFREEREG_THREADS
# The interpreter is taken from EGOFREEREG_PYTHON (default: python).
PY=${EGOFREEREG_PYTHON:-python}
# usage: launch_shards.sh <out_dir> <n_shards> <extra args...>
OUT=$1; N=$2; shift 2
mkdir -p "$OUT"
for i in $(seq 0 $((N-1))); do
  setsid nohup nice -n 5 "$PY" scripts/run_benchmark_suite.py --num_frames 18 --out_dir "$OUT" --shard $i/$N "$@" > "$OUT/run.shard$i.log" 2>&1 < /dev/null &
done
sleep 3
echo "launched $N shards -> $OUT"
