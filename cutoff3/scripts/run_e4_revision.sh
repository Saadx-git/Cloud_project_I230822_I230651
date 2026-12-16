#!/usr/bin/env bash
# R1 revision live runs (~2.5-3 h). Every run also records host CPU, clock, temperature, load-generator CPU and
# the CPU/memory of KEDA, Prometheus and metrics-server (host.csv, top.csv).
#  1. third seed of B2 (Prophet @500m) on the 100-minute slice (R1 T4)
#  2. real-time check (R1 T1): the 30-minute flash-crowd onset (18:50-19:20) replayed at 1x (60 s per trace
#     minute, 300 s scale-down window) and at 4x (15 s, 75 s) with the same seed, for HPA, persistence and the hybrid
set -euo pipefail
cd "$(dirname "$0")/.."
PY=venv/bin/python
LOG=results/e4_revision.log
$PY experiments/e4_live.py --capacity 4.0 --seed 3 --tag=-s3 --runs prophet@500m 2>&1 | tee -a $LOG
for STEP in 60 15; do
  $PY experiments/e4_live.py --capacity 4.0 --seed 1 --start "1998-07-07 18:50" --minutes 30 --step $STEP \
      --tag=-w30-p$STEP --runs hpa,persistence@100m,prophet_lstm@100m 2>&1 | tee -a $LOG
done
$PY experiments/e4_analyze.py 2>&1 | tee -a $LOG
$PY experiments/e5_statistics.py 2>&1 | tail -5 | tee -a $LOG
echo ALL_DONE | tee -a $LOG
