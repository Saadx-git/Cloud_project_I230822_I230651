# Does the Forecaster Matter? A Causal, Budget-Constrained Evaluation of Prophet–LSTM Autoscaling against Persistence for CPU-Bound Kubernetes Services

Code and reproducibility package for the paper. Final manuscript (IEEE LaTeX): [`final_manuscript/`](final_manuscript/).

## Paper → code

| Paper | What | Script (in `cutoff3/`) | Raw results |
|---|---|---|---|
| E1, Tables VII–VIII, Figs. 2, 4 | Causal vs. leaky forecast accuracy, Diebold–Mariano tests, staleness | `experiments/e1_train_and_accuracy.py`, `e6_revision_stats.py` | `results/e1_*`, `results/e6_revision.json` |
| E2, Fig. 3 | Controller cost under CPU limits 25m–unlimited | `experiments/e2_overhead.py`, `scripts/run_e2_lowbudget.sh` | `results/e2_overhead.json`, `results/e2/raw/` |
| E2, Tables IX, XI | Repeated cold starts, realistic pacing, kill vs. abandon | `experiments/e7_overhead.py` | `results/e7_overhead.json`, `results/e7/raw/` |
| E6, Table X | Periodic re-fitting | `experiments/e7_second_review.py` | `results/e7_refit.json` |
| E3, Table XII, Fig. 6 | Trace-driven HPA vs. predictive scaling | `experiments/e3_simulate.py` | `results/e3_*` |
| E4, Table XIV, Fig. 7 | Live kind/KEDA cluster, 3 seeds, real-time check, host monitoring | `experiments/e4_live.py`, `e4_analyze.py`, `scripts/run_e4_reps.sh`, `run_e4_revision.sh` | `results/e4/`, `results/e4_live.json` |
| E4, Table XV; equivalence tests | Measured pod capacity, TOST, simulator checks | `experiments/e7_second_review.py` | `results/e7_live.json`, `results/e7_tost.json` |
| E4/E6, Table XVI | Live runs with a fixed CPU clock on WorldCup98 (4× and real time) and NASA, live kill vs. abandon, end-to-end simulator check | `scripts/run_e4_review2.sh`, `experiments/e7_second_review.py calibrated realtime misspolicy` | `results/e4/*-cal-*`, `results/e7_calibrated.json`, `e7_realtime.json`, `e7_misspolicy.json` |
| E5, Table XIII, Fig. 5 | Bootstrap CIs, deadline sensitivity, live aggregation | `experiments/e5_statistics.py` | `results/e5_statistics.json` |
| E6, Tables XVII–XVIII, Fig. 8 | Simulator fidelity, block-length robustness | `experiments/e6_revision_stats.py` | `results/e6_revision.json` |
| E6, Tables XIX–XX | Longer horizons, pod start-up, tuned look-back, all forecasters | `experiments/e6_horizon.py`, `e7_second_review.py` | `results/e6_horizon.json`, `results/e7_horizon.json`, `models/*_tuned_*` |

**Reproduce the paper's tables and figures (≈1 min, no cluster needed)** from the committed raw results:

```bash
cd cutoff3
uv venv --python 3.11 venv && VIRTUAL_ENV=$PWD/venv uv pip install -r ../cutoff2_reproduction/requirements.lock.txt
venv/bin/python experiments/e5_statistics.py   # -> results/e5_statistics.json, report/tables/*.tex
venv/bin/python experiments/e6_revision_stats.py  # -> results/e6_revision.json, report/tables/e6_*.tex
venv/bin/python experiments/make_figures.py    # -> figures/*.pdf
```

Re-running the experiments themselves (training, CPU-limited containers, live cluster) is described step by step in
[`cutoff3/README.md`](cutoff3/README.md#reproduction).

## Team


Member 1:
Saad Azhar
23I-0822
Cloud-A

Member 2:
Syed Ali Ramish Abidi
23I-0651
Cloud-A

## Cutoff 2 — Paper reproduction
Reproduction of Guruge & Priyadarshana (2025), Prophet–LSTM Kubernetes autoscaling: see [`cutoff2_reproduction/`](cutoff2_reproduction/) (code, results, LaTeX report).

## Cutoff 3 — Methodology & preliminary results
**Research question:** can a Prophet–LSTM predictive autoscaler fit inside a Kubernetes controller's CPU budget, produce timely and causally valid forecasts, and improve on the reactive HPA?

See [`cutoff3/`](cutoff3/), which contains:
* a budget-aware KEDA external scaler (gRPC; CPU limit 100m–500m, deadline = control period, kill and persistence fallback);
* a trace-driven simulator;
* a live kind + Prometheus + KEDA testbed;
* experiments E1–E4 with raw results, figures, and the LaTeX report.

Main preliminary findings (single runs):
* **E1:** the base paper's evaluation is leaky. It understates the hybrid's RMSE by 40–43 %; under causal evaluation AR(10) beats it on both traces.
* **E2:** inference fits every budget, with no late forecasts. Cold start (median 252 s at 100m), memory and re-fitting are the real costs.
* **E3/E4:** request-rate scaling cuts under-provisioning compared with the CPU HPA (live Θ_U 12.1 % → 0.7 %), but persistence achieves the same gain. Prophet alone fails on flash crowds.

## Cutoff 4 — Day-80 complete draft
The final experiments extend `cutoff3/`: E4 repeated with three load-generator seeds plus a persistence control,
E2 down to 25m, and E5 statistics (block-bootstrap CIs, deadline sensitivity). See
[`cutoff3/README.md`](cutoff3/README.md#final-results-day-80-draft). The draft itself (two-column IEEE LaTeX) is in [`cutoff4_draft/`](cutoff4_draft/).

Findings:
* **Validity:** the published accuracy gain is an artefact of a leaky evaluation; AR(10) is the most accurate causal model.
* **Cost:** the hybrid fits even 25m for steady-state inference, but cold start (median 252 s at 100m), ≈0.7 GB of memory
  and re-training are the real costs, and deadlines ≤ 2 s are missed at 100m.
* **Benefit:** request-rate scaling beats the CPU HPA in every live seed (Θ_U 21.1 % → 0.9 %), but persistence
  achieves the same (0.8 %); the hybrid is not significantly better than persistence on bursty or ramping load.

## Revision R1
The manuscript was revised after review R1; the point-by-point response is in
[`final_manuscript/Rebuttals/R1_Response.md`](final_manuscript/Rebuttals/R1_Response.md). The simulator now applies the
HPA's 10 % tolerance to every autoscaler, which changes one earlier conclusion: under a shared replica policy the CPU HPA
and persistence are the same scaler, and the live HPA gap comes from a drifting CPU cost per request, not from forecasting.

A second review is answered in [`final_manuscript/Rebuttals/R2_Response.md`](final_manuscript/Rebuttals/R2_Response.md).
With a fixed CPU clock and a pod capacity measured before every run, the live HPA gap falls to 2 pp and is not
significant, and the hybrid under-provisions by 1.2 pp more than persistence. In real time (five seeds) the hybrid is
equivalent to persistence within 1 pp, and the HPA, acting every 15 s, under-provisions least (0.3 %) for 10 % more
pod-minutes. This replaces the live HPA numbers above.

License: MIT (see `LICENSE`). How to cite: `CITATION.cff`.

