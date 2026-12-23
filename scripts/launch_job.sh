#!/usr/bin/env bash
# Registration stages run on the CPU by default (set EGOFREEREG_DEVICE=cuda to use the GPU for Branch B).
export EGOFREEREG_DEVICE=${EGOFREEREG_DEVICE:-cpu}
# One thread per process by default: with several processes on a machine with a CPU quota, larger thread
# pools (PyTorch, OpenCV, BLAS) only slow each other down.
export EGOFREEREG_THREADS=${EGOFREEREG_THREADS:-1}
export OMP_NUM_THREADS=$EGOFREEREG_THREADS OPENBLAS_NUM_THREADS=$EGOFREEREG_THREADS MKL_NUM_THREADS=$EGOFREEREG_THREADS
# The interpreter is taken from EGOFREEREG_PYTHON (default: python).
PY=${EGOFREEREG_PYTHON:-python}
# usage: launch_job.sh <log_file> <script.py> [args...]   (runs one script in the background)
LOG=$1; shift
mkdir -p "$(dirname "$LOG")"
setsid nohup nice -n 5 "$PY" "$@" > "$LOG" 2>&1 < /dev/null &
sleep 1
echo "launched: $* -> $LOG"
