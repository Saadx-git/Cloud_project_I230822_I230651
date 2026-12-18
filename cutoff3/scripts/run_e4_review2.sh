#!/usr/bin/env bash
# Live runs asked for by the second review (~3 h; can be stopped and started again, finished runs are skipped).
#   ./scripts/run_e4_review2.sh        T1 and T8 on 30-minute slices
#   ./scripts/run_e4_review2.sh all    also T4 (~50 min) and T3 (five real-time seeds, ~9 h)
#   ./scripts/run_e4_review2.sh t4budgets   T4 at 50m and 250m only (~1.6 h)
# The CPU clock must be fixed first (until the next reboot):
#   sudo sh -c 'echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; \
#               echo 1 > /sys/devices/system/cpu/intel_pstate/no_turbo; echo 100 > /sys/devices/system/cpu/intel_pstate/min_perf_pct'
# Undo: reboot, or write powersave / 0 / 11 to the same files.
# Pod capacity C is measured on one pod immediately before every run.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=results/e4_review2.log
live() { systemd-inhibit --what=sleep:idle venv/bin/python experiments/e4_live.py --capacity auto --locked "$@" 2>&1 | tee -a $LOG; }
THREE=hpa,persistence@100m,prophet_lstm@100m
[ -e results/.e4_review2_image ] || { ./scripts/build_images.sh && touch results/.e4_review2_image; }  # current budget.py
ONSET=(--start "1998-07-07 18:50" --minutes 30)  # flash-crowd onset, the slice of the real-time check
if [ "${1:-}" = t4budgets ]; then  # T4 at 50m and 250m (~1.6 h, after `all`)
  # deadline = E2 median latency at that budget x (live median at 100m and 1.0 GHz / E2 median at 100m): about half late
  for B in 50 250; do
    D=$(venv/bin/python -c 'import json,statistics as s,sys
live=s.median(json.loads(l)["wall_ms"] for l in open(sys.argv[1]) if "\"decision\"" in l)/1000
e2={r["budget_cores"]: r["lat_p50_ms"]/1000 for r in json.load(open("results/e2_overhead.json"))["rows"]
    if r["model"]=="prophet_lstm" and not r["fast"]}
print(round(e2[int(sys.argv[2])/1000]*live/e2[0.1],2))' results/e4/bursty-prophet_lstm-100m-cal-w30-p15-s1/scaler.log $B)
    for M in abandon kill; do
      live "${ONSET[@]}" --seed 1 --deadline "$D" --on-miss $M --tag=-cal-w30-p15-$M --runs prophet_lstm@${B}m
    done
  done
  echo T4B_DONE | tee -a $LOG; exit 0
fi
# T1: the three scalers with calibrated capacity, paired by seed
for S in 1 2 3; do live "${ONSET[@]}" --seed $S --tag=-cal-w30-p15-s$S --runs $THREE; done                  # ~2.4 h
# T8: second trace for the end-to-end check of the simulator (NASA weekday morning); hybrid at 500m, where
# the cold start is shorter: no forecast is late at either limit, so the limit does not change the scaling
live --scenario diurnal --start "1995-08-22 08:00" --minutes 30 --seed 1 --tag=-cal-w30-p15-s1 --runs hpa,persistence@100m,prophet_lstm@500m  # ~40 min
echo CORE_DONE | tee -a $LOG
[ "${1:-}" = all ] || exit 0
# T4: deadline = median latency of the hybrid at 100m in the first T1 run (it depends on the clock), both miss policies
D=$(venv/bin/python -c 'import json,statistics as s,sys
r=[json.loads(l) for l in open(sys.argv[1]) if "\"decision\"" in l]
print(round(s.median(x["wall_ms"] for x in r)/1000,2))' results/e4/bursty-prophet_lstm-100m-cal-w30-p15-s1/scaler.log)
for M in abandon kill; do
  live "${ONSET[@]}" --seed 1 --deadline "$D" --on-miss $M --tag=-cal-w30-p15-$M --runs prophet_lstm@100m
done
# T3: real time (60 s per trace minute), flash-crowd onset, five paired seeds
for S in 1 2 3 4 5; do
  live "${ONSET[@]}" --step 60 --seed $S --tag=-cal-w30-p60-s$S --runs $THREE     # ~9 h
done
echo ALL_DONE | tee -a $LOG
