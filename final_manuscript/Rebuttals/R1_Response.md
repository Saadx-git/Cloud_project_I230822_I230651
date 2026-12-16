# Response to Reviewer 1 (R1)

**Manuscript:** *Does the Forecaster Matter? A Causal, Budget-Constrained Evaluation of Prophet–LSTM Autoscaling against Persistence in Kubernetes* (revised title; see S1)
**Decision received:** Major Revision
**Revision date:** 12 December 2026

We thank the reviewer for a careful and technically detailed review. We addressed every point. Most points led to new analyses or experiments, and two of them led us to **correct our own results**.

* **Our simulator's replica policy was not fully shared** (prompted by T3/T7). In version 1, the predictive scalers ran without the HPA's 10 % tolerance band, even though the paper said the policy was shared. With the tolerance applied symmetrically, we show analytically and empirically that **the CPU-based HPA is itself a persistence forecaster**: when CPU is proportional to load, the two choose identical pod counts in 100 % of simulated minutes. The simulated advantage of request-rate scaling over the HPA in v1 was therefore an artefact of the asymmetry, and we removed that claim.
* **Part of the live HPA gap is a capacity-calibration effect** (prompted by T3/T6). The simulator, calibrated on the HPA runs only, reproduces the live HPA when each request costs 1/1.3 of the calibrated CPU. This is consistent with the laptop's varying clock speed. Θ_U is measured against the calibrated capacity, so it overstates the HPA's real shortfall. Its SLO violations were 0.74 % against 0.17 % for persistence, with 26 % fewer pod-minutes.

The central finding is unchanged under every variant we tested: **the Prophet–LSTM forecaster adds nothing over persistence on the WorldCup98 workloads**, helps slightly on smooth NASA load, and hurts on the NASA weekday cycle. The paper's main message is now sharper: a predictive autoscaler only beats the HPA if it beats persistence.

All new numbers come from scripts in the repository: `cutoff3/experiments/e6_revision_stats.py` (DM tests, staleness, bootstrap robustness, simulator fidelity, live paired intervals), `cutoff3/experiments/e6_horizon.py` (horizons and look-back), and `cutoff3/scripts/run_e4_revision.sh` (new live runs with host monitoring). The pre-revision results are kept in `cutoff3/results/v1_before_R1/`.

Section, table and figure numbers below refer to the revised manuscript, which we also restructured into the standard IEEE journal layout (see S4). Numbers inside the quoted reviewer comments refer to version 1.

---

## T1. Time compression (4×) in the live experiments

> **Comment.** Compression warps the phase relationship between monitoring lag, actuation delay and workload; metrics-server/Prometheus run at fixed wall-clock intervals; compression handicaps HPA's sub-minute reactivity. (1) Run at least one real-time (1×) live set on a critical sub-window. (2) Model scrape lag and metrics-server quantisation in E3.

**Response.** We agree that our original argument ("compression favours anticipation") was incomplete. We did both things the reviewer asked.

1. *Real-time live check.* We replayed the 30-minute flash-crowd onset (18:50–19:20) at **1× (60 s per trace minute, 300 s scale-down window, 60 s Prometheus rate window)** and at **4× (15 s, 75 s, 15 s)** with the same load-generator seed, for HPA, persistence@100m and Prophet–LSTM@100m. Results (one seed per speed):

   | Scaler | Θ_U 4× → 1× (%) | Θ_O 4× → 1× (%) | Pod-min 4× → 1× | SLO viol. 4× → 1× (%) | Mean clock 4× / 1× (GHz) |
   |---|---|---|---|---|---|
   | HPA | 20.7 → 1.0 | 3.8 → 49.9 | 148 → 274 | 0.46 → 2.98 | 1.85 / **1.18** |
   | Persistence@100m | 1.8 → 4.1 | 6.4 → 4.9 | 194 → 186 | 0.05 → 0.15 | 1.86 / 1.88 |
   | Prophet–LSTM@100m | 2.3 → 3.1 | 6.5 → 4.4 | 194 → 187 | 0.04 → 0.10 | 1.89 / 1.90 |

   * **For the request-rate scalers, time compression does not change the conclusion.** Both under-provision 1–2 pp more in real time, use the same pod-minutes (±4 %) and keep SLO violations ≤ 0.15 %. The hybrid's CPU per decision (207 vs. 209 ms) and p95 latency (2.35 vs. 2.37 s) do not depend on the replay speed. The hybrid is 1.0 pp ahead of persistence in real time and 0.5 pp behind when compressed. With one seed per speed we do not claim this reversal is systematic; it is about the size of the largest paired difference in the 100-minute runs.
   * **The HPA changed a lot, and the host logs show why.** During its real-time run the mean core clock was 1.18 GHz, against 1.85–1.90 GHz in the other five runs. The same load cost the work pods 485m of CPU instead of 295–311m, i.e. 1.6× more CPU per request, which matches the clock ratio (1.59). So the HPA scaled out for CPU that was not caused by demand: Θ_O 50 %, and the slower requests produced more SLO violations. This is a direct observation of the CPU-cost effect that the fidelity analysis (T3) inferred, and it confirms the reviewer's concern that the host matters. It matters for the CPU-based HPA, not for the request-rate scalers.
2. *Metric lag in the simulator.* The simulator now has an HPA metric-lag parameter (`Policy.obs_lag`). We fitted lag, pod start-up delay and CPU-cost ratio jointly on the live HPA trajectories (Section VI-E). A lag of 0 fits best: at 15 s per trace minute, metrics-server's 15 s window and the 15 s HPA sync put the observation inside the same trace minute. We also re-ran E3 with one step of HPA metric lag plus one step of pod start-up for every scaler. Hybrid vs. persistence stays non-significant on `ramp` (+0.19 pp [−0.22, +0.49]) and `bursty` (+0.18 pp [−0.28, +0.86]).

One observation from the reviewer does not hold for our set-up. The HPA did not lose sub-minute reactivity relative to KEDA: both are driven by the same HPA controller, with a 15 s sync, in both cases.

**Manuscript change.** Section IV-A (system); Section V-F (E4 parameters); new paragraph in Section VI-D (*real-time check*); Section VIII (Threats to Validity): the time-compression paragraph was rewritten and the "conservative" claim removed.

---

## T2. Cold start mixed into the scored live window; 86 s readiness of persistence

> **Comment.** Prophet–LSTM@100m runs the persistence fallback for the first 23.7 % of the run, so Table VII mixes cold start and steady state. Separate them; explain 86 s live vs. 27 s offline for persistence.

**Response.** This was a misreading caused by one sentence of ours ("During that time the scaler serves the persistence fallback"), which we have rewritten. **The scored window never contained the cold start.** The orchestrator (`e4_live.py: install()`) deploys the scaler and polls `/healthz` until the model is loaded. Only then does it apply the ScaledObject and start the 100-minute replay. "Ready after" is measured *before* the replay. The scaler logs show that **all 100 decisions of every scored run came from the model (0 % late, 0 % fallback, reason `ok` = 100 %)**. Table VII is therefore already the warm-start measurement the reviewer asked for.

*86 s vs. 27 s.* The two numbers measure different things. Offline E2 times only the forecaster worker inside `docker --cpus`. The live figure runs from the end of the Deployment roll-out to the first `ready` answer. It therefore also contains (i) the start of the gRPC server process and its imports (grpc, pandas), which run in parallel with the worker inside the same 100m quota, and (ii) the readiness probe itself, a `kubectl exec python …` call every 3 s that also runs inside the 100m quota. In the new runs we log the container start time and the worker's own spawn-to-ready time. Breakdown from the new runs:

* **Persistence@100m** (ready after 85–98 s): about 17 s pass before the worker is spawned (container start and gRPC-server imports). The worker then needs 68 s until it is ready, of which 60 s are import and first call, using only 2.4 s of CPU. It runs at about 4 % of a core because it shares the 100m quota with the starting server process and the 3-second `kubectl exec` readiness probe.
* **Prophet–LSTM@100m** (394–400 s): about 25 s before spawn, then 361–367 s for import, model load and first forecast, using 25 s of CPU (about 7 % of a core).

The offline 27 s therefore corresponds to the worker phase alone, measured without the competing processes. The manuscript now reports this breakdown (Section VI-D).

**Manuscript change.** Section VI-D, first paragraph (warm-start protocol stated explicitly; cold-start breakdown added).

---

## T3. Simulator (E3) not validated against the live cluster; Θ_U 1.43 % vs 21.10 %

> **Comment.** A 15× divergence in HPA Θ_U shows the simulator omits CPU clipping, metrics lag, start-up delays and KEDA jitter. Validate E3 against E4 on the same slice; calibrate E3.

**Response.** This comment led to the most important correction in the revision.

* *The 1.43 % vs. 21.10 % comparison mixes two different workloads.* E3 `bursty` is the full 300-minute window (peak 226k req/min mapped to 10 pods), while E4 is a 100-minute sub-slice (peak 137.6k mapped to 10 pods) at a different scale. On the *exact* E4 slice and parameters, the v1 simulator gives the HPA a Θ_U of 3.3 %, not 1.43 %.
* *CPU clipping was already modelled.* `simulate.py` has always capped HPA utilisation at the 200 % limit. On this slice the cap never binds.
* *Fidelity validation (new Section VI-E, Table XII, Fig. 8).* We replay the E4 slice in the simulator and compare it with the three live seeds of each scaler. Results:
  * **Predictive scalers.** We fed each live run's own published forecasts through the simulator. It then reproduces that run's pod trajectory to 0.16 pods (hybrid) and 0.21 pods (persistence) RMSE per trace minute, closer than the live seeds match each other (0.37–0.38). The hybrid's simulated Θ_U is 0.98 % vs. 0.93 % live. This requires the HPA tolerance to be applied to the forecast metric, as KEDA's HPA does.
  * **HPA.** The simulator reproduces the live HPA (**Θ_U 22.9 % vs. 21.1 % live; RMSE 0.29 pods, below the 0.72 pods between live seeds**) only when each request costs **1/1.3 of the calibrated CPU**. This means the pods' true capacity was about 30 % above the calibrated C ≈ 4 req/s. The per-seed ratios (1.37, 1.33, 1.11) track the spread of the live HPA results (27.1, 24.0, 12.1 %). Lag and start-up delay alone could not reproduce the live HPA.
* *Consequence, stated in the paper.* Θ_U is measured against the calibrated capacity. The live HPA held CPU at its 70 % target of the pods' *true* capacity, so its live Θ_U overstates its real shortfall. Its SLO violations (0.74 ± 0.32 %) are above persistence's (0.17 ± 0.14 %), but it used 26 % fewer pod-minutes. We now present the live HPA comparison as a **trade-off caused by the CPU signal's calibration**, not as a forecasting effect.
* *Replica-policy asymmetry found during this validation (see also T7).* The v1 simulator applied the 10 % tolerance to the HPA only. With the tolerance applied to every scaler (as KEDA's HPA does live), the simulated HPA and persistence produce **identical replica counts in 100 % of minutes in all four scenarios**. This follows from the policy equations (new Proposition 1 with proof in Section III-C). All E3 tables and figures were regenerated with the corrected, symmetric policy.

**Manuscript change.** New Section VI-E *Simulator Fidelity and Robustness* (Tables XII–XIII, Fig. 8); new Section III (exact policy in Section III-B, Proposition 1 "the CPU HPA is a persistence forecaster" in Section III-C); E3 results (Section VI-C, Tables IX–X, Fig. 6) regenerated; E4 text (Section VI-D) and Discussion RQ3 rewritten; abstract and conclusion updated.

---

## T4. No significance tests for E1 and E4; RMSE vs. MAE on FIFA; n = 2 for B2

> **Comment.** Report Diebold–Mariano tests (HAC) for Table IV; address RMSE 728 vs. 763 but MAE 375 vs. 374 on FIFA; complete the third seed of B2; add paired intervals for E4.

**Response.**

1. *DM tests.* All 20 pairwise DM tests (squared and absolute loss; Newey–West variance with the Bartlett kernel, L = 13/14 lags, plus a 60-lag robustness variant) are in `results/e6_revision.json`. The ten most relevant are in the new Table VIII.
   * NASA: AR(10) is significantly better than every other forecaster (DM ≤ −14.9, p < 0.001). The hybrid is better than persistence but not than MA(5).
   * FIFA: the hybrid is significantly worse than persistence and AR(10) under both losses (p < 0.001).
2. *RMSE vs. MAE on FIFA.* The reviewer is right. AR(10) beats persistence only on squared error (DM p = 0.02; p = 0.05 with a 60-lag window). Absolute errors are equal (MAE 374.6 vs. 374.3, p = 0.85; median AE 225 vs. 220). We no longer claim AR(10) is "the most accurate on both traces"; on FIFA we call AR(10) and persistence tied, with AR(10) slightly better on the largest steps. No conclusion depends on that ranking.
3. *Third B2 seed.* Run. Seed 3 reproduces the collapse (Θ_U 79.0 %, 91.2 % SLO violations); over the three seeds Θ_U = 78.1 ± 0.9 % and SLO violations 90.9 ± 0.8 %. The paired difference to the HPA is +57.0 pp [+38.9, +75.0]. Table XI now has n = 3 for every row. In v1 we had repeated B2 with two seeds only, because both showed the same collapse (Θ_U 77.1 % and 78.0 %); for symmetry, the third seed has now been run under the identical protocol.
4. *Live paired intervals.* t-based 95 % intervals over the three same-seed pairs (new text in Section VI-D). Results (mean paired difference, t-based 95 % CI, n = 3):

   | Comparison | ΔΘ_U (pp) | ΔSLO violations (pp) | ΔPod-minutes |
   |---|---|---|---|
   | Persistence@100m − HPA | −20.3 [−40.1, −0.6] | −0.57 [−1.71, +0.57] | +196 [+62, +330] |
   | Prophet–LSTM@100m − HPA | −20.2 [−39.5, −0.8] | −0.27 [−0.94, +0.40] | +201 [+51, +351] |
   | Prophet–LSTM@100m − Persistence@100m | +0.16 [−0.94, +1.25] | +0.30 [−0.29, +0.89] | +5 [−11, +22] |
   | Prophet–LSTM@500m − Persistence@100m | −0.12 [−0.39, +0.16] | +0.10 [−0.12, +0.32] | +17 [−0, +34] |
   | Prophet@500m − HPA | +57.0 [+38.9, +75.0] | +90.2 [+87.3, +93.0] | −459 [−589, −328] |
 As expected with n = 3, the intervals are wide, so the live runs establish feasibility and direction. Significance rests on the simulator, which we now validate against the live runs (T3).

**Manuscript change.** Section V-E (statistical analysis, rewritten); new Table VIII (DM tests) and paragraph *Significance* in Section VI-A; Table XI (n = 3); Section VI-D paired intervals.

---

## T5. Moving-block bootstrap block length; multiple comparisons

> **Comment.** Justify the block length (Politis–White) or report l ∈ {15, 30, 60}; apply Holm/BH across the comparisons; check NASA *steady* and *diurnal*.

**Response.** We did both. For each of the 28 paired comparisons (4 scenarios × 7 pairs) we compute the Politis–White automatic block length, with the Patton–Politis–White correction, and the intervals for ℓ = 15, 30 and 60. We increased the number of resamples to 10,000 and apply Holm (and, as a check, Benjamini–Hochberg) adjustment to the two-sided bootstrap p-values. The automatic lengths range from 1 to 63 minutes.

* All conclusions are unchanged for every block length.
* **NASA *steady*** and **NASA *diurnal*** remain significant after Holm adjustment for every block length. Under the corrected symmetric policy the effects are −0.55 pp [−0.85, −0.26] (hybrid better; Holm p = 0.006–0.011 for ℓ = 15/30/60, 0.003 for ℓ_PW) and +0.66 pp [+0.39, +0.93] (hybrid worse; Holm p = 0.003 for every ℓ). (Under the v1 policy they were −0.57 and +0.36 pp, also Holm-significant.)
* The hybrid-vs-persistence differences on `ramp` and `bursty` are non-significant for every ℓ (Holm p = 1.0).

**Manuscript change.** Section V-E; caption of Table X; new Table XIII (block-length sensitivity and Holm-adjusted p).

---

## T6. Single-host contention; KEDA/Prometheus overhead not accounted for

> **Comment.** Report host CPU, frequency/thermal throttling and load-generator CPU at peak; quantify the KEDA and Prometheus stack vs. metrics-server.

**Response.** Every new live run now records host CPU utilisation, mean and minimum core clock, maximum thermal-zone temperature and load-generator CPU every 2 s (`host.csv`). Every 15 s it also records the CPU and memory of KEDA, Prometheus, metrics-server, the control plane, the scaler and the work pods (`top.csv`). Results over the seven new runs:

| Quantity | Range over runs |
|---|---|
| Host CPU utilisation, mean (p95; max) | 13–22 % (≤ 38 %; ≤ 86 %) |
| Load-generator CPU, mean (max) | 2.1–2.7 % (≤ 8.7 %) of the host |
| Mean core clock (momentary minimum) | 1.18–1.90 GHz (0.39 GHz) |
| Max thermal-zone temperature | 65–73 °C |
| KEDA: CPU mean (max); memory | 4–6m (≤ 9m); 81–106 MiB |
| Prometheus: CPU mean (max); memory | 2–4m (≤ 7m); 37–53 MiB |
| metrics-server (used by the CPU HPA): CPU; memory | 3–4m; 24–26 MiB |
| Kubernetes control plane: CPU; memory | 82–129m; 531–575 MiB |
| Scaler pod: memory (persistence / hybrid@100m) | 140 / 680 MiB |

So the host is never saturated, and the load generator does not compete for CPU. The monitoring stack that request-rate scaling needs (KEDA + Prometheus, about 10m and 150 MiB) is small next to the control plane and next to the forecaster itself.

We also found direct evidence of exactly the effect the reviewer suspected. Clock speed matters more than contention here: the i5-1035G1 runs between 1.0 and 3.6 GHz (nominal), and the logged mean core clock ranged from 1.18 to 1.90 GHz between runs, with momentary drops to 0.39 GHz, which changes the CPU cost per request. The real-time check (T1) shows this directly: at 1.18 GHz the same load cost the work pods 1.6× more CPU. The simulator fidelity analysis (T3) shows that a ~30 % lower CPU cost per request than calibrated reproduces the live HPA. We now say this explicitly. It affects the CPU-based HPA, whose signal is CPU, but not the request-rate scalers, whose signal is the request count.

**Manuscript change.** Section V-F (host monitoring added to the setup); new paragraph *Host load and control-plane cost* in Section VI-D; Section VIII: construct validity (KEDA + Prometheus cost reported; budget covers the scaler only).

---

## T7. Equations; exact replica rule; tolerance with AverageValue

> **Comment.** Θ_O appears garbled; non-standard #{·} notation; write the exact piecewise update rule (tolerance, N_min, stabilisation) and verify it against Kubernetes v1.32 and the KEDA AverageValue semantics.

**Response.** The LaTeX source of Θ_O was correct; the garbling comes from PDF text extraction of the inline `\tfrac`. We nevertheless rewrote all four metrics as numbered display equations with indicator functions, and state explicitly that Θ_U and Θ_O are both normalised by demand r_t (with max(r_t, 1) guarding empty minutes), as in the base paper's notebook and Dang-Quang & Yoo [9].

We also wrote out the exact replica algorithm (Eqs. 1–3): the per-pod usage ratio ρ_t for CPU and for the KEDA `AverageValue` metric, the tolerance test against the current replica count, the ceiling, the [N_min, N_max] = [1, 20] bounds, immediate scale-up and the stabilisation window. The reviewer's suspicion was correct: **the v1 simulator did not apply the tolerance to the predictive scalers, while KEDA's HPA does.** We fixed the simulator (`Policy.pred_tolerance`, now on by default; tolerance compared against the current replica count, as in Kubernetes) and regenerated all E3 results. This led to the Proposition in Section VI-C and to the correction described under T3.

**Manuscript change.** Section III-B (Eqs. 1–3), Section III-C (Proposition 1 with proof), new notation table (Table II); Section V-D (Eqs. 4–6).

---

## T8. Single horizon (t+1), look-back = 1, 1990s traces

> **Comment.** A look-back-1 LSTM is predisposed to collapse to persistence; at t+1 with 2–3 s start-up there is no lead-time advantage. Test look-back ∈ {5, 10, 15} and h ∈ {3, 5} with matching start-up delays; otherwise narrow the claims.

**Response.** We ran the requested experiment (new Section VI-F, Tables XIV–XV).

* *Tuned look-back.* We added an LSTM with look-back L ∈ {5, 10, 15} on the Prophet residual, 2×50 units, with a direct multi-output head for h = 1…5, trained on the training split only. L is selected on the validation part of the training split, so the test split is never used for selection.
* *Multi-step horizons with matching start-up.* We forecast h = 1…5 minutes ahead with persistence, direct AR(10), the released hybrid (applied recursively) and the tuned hybrid. We simulate start-up delays of h − 1 control periods (h ∈ {1, 3, 5}), so a pod requested now serves h minutes later.

Results:

* **A real look-back makes the hybrid more accurate, but not a better scaler.**
  * On NASA, the tuned hybrid (L = 15 selected) is the most accurate forecaster at every horizon (RMSE 0.76× persistence at h = 5, vs. 0.78 for direct AR(10) and 0.87 for the released hybrid).
  * On FIFA (L = 10 selected), it only reaches persistence (0.99–1.11, not significant), while direct AR(10) is better (0.90–0.96, significant).
  * In scaling, the tuned hybrid is worse than persistence in most cases: its less upward-biased forecasts request 9–17 % fewer pods on NASA. A lower squared error does not imply less under-provisioning, because Θ_U penalises only under-forecasts.
* **With slow start-up, forecasting begins to matter, and simple models capture the gain.**
  * The oracle's headroom over persistence grows with the horizon (`bursty`: 0.34 pp at h = 1 → 1.70 pp at h = 5).
  * On FIFA, direct AR(10) captures a small, significant part of it (`ramp` −0.45/−0.60 pp; `bursty` −0.27/−0.28 pp at h = 3/5). Neither hybrid beats persistence significantly on FIFA at any horizon, and the tuned hybrid is significantly worse on `bursty` at h = 3 and 5.
  * On NASA `steady`, the released hybrid's advantage grows with the horizon (−0.55, −1.33, −2.18 pp at h = 1, 3, 5). This is the one setting where the hybrid clearly pays off.
  * On NASA `diurnal`, every forecaster is significantly worse than persistence at every horizon.

So the reviewer was right that t+1 and look-back 1 favour persistence. The revised conclusion is correspondingly more precise: at t+1 the forecaster does not matter; with multi-minute start-up a forecaster can matter, but on bursty load the gain goes to a half-millisecond AR(10), and the hybrid pays off only on smooth seasonal load.

We also narrowed the title, abstract and conclusions to the evaluated setting: Prophet–LSTM, request-rate autoscaling, h ≤ 5 minutes, two public web traces. The traces are the base paper's, which an audit must use. We list modern traces and microservice benchmarks as future work.

**Manuscript change.** New Section VI-F; title, abstract, Discussion (Section VII-C, "When Can a Forecaster Pay Off?"), Section VIII and Section IX rescoped.

---

## T9. Staleness / need for re-fitting

> **Comment.** Plot rolling/weekly test RMSE to determine whether re-fitting is actually required.

**Response.** New Fig. 4: daily RMSE relative to persistence across the chronological test splits (17 NASA days, 26 FIFA days).

* AR(10) is stable on both traces (0.81–0.84 and 0.89–1.02 of persistence; no significant trend).
* The hybrid is stable on NASA (0.87 → 0.89, Spearman ρ = 0.13, p = 0.61), but **degrades steadily on FIFA from 1.15× to 2.04× persistence's RMSE** (ρ = 0.75, p < 0.001).

Re-fitting is therefore necessary precisely on the bursty workload the hybrid is meant for. Its cost (14–36 min of 100m CPU) means it must run outside the controller.

**Manuscript change.** New paragraph *Re-fitting is needed on non-stationary load* and Fig. 4 in Section VI-B.

---

## S1. Over-broad framing

**Response.** Agreed. The title, abstract, discussion and conclusion are now scoped to Prophet–LSTM, request-rate autoscaling, horizons up to 5 minutes and the two evaluated traces. The general takeaway is framed as a methodological one, as the reviewer suggested: because the CPU HPA *is* a persistence forecaster under a shared policy, persistence must be the control in every predictive-autoscaling evaluation. New title: *Does the Forecaster Matter? A Causal, Budget-Constrained Evaluation of Prophet–LSTM Autoscaling against Persistence in Kubernetes*. The conclusion now reads "yes, it fits, but it rarely pays" and is explicitly limited to the evaluated setting.

**Manuscript change.** Title, abstract, Sections VII and IX.

## S2. Anonymisation; audit findings F1–F9

**Response.**

1. *Anonymisation.* The current version follows our course's required template, which includes author names and profiles. If the target venue uses double-blind review, we will remove the author block, profiles and acknowledgements, and replace the repository URL with an anonymised mirror (anonymous.4open.science).
2. *Audit findings.* New Table IV lists all nine findings (F1–F9), with their consequences and how this study handles each. The paper is now self-contained.

**Manuscript change.** New Table IV (Section V-B).

## S3. Kill-on-miss vs. a non-destructive timeout

**Response.** Agreed. The scaler already implements both policies (`ON_MISS=kill|abandon`, `scaler/budget.py`). We now state that all experiments use kill-on-miss as a worst case. Under *abandon* the late fractions of Fig. 5 are unchanged (they depend only on latency), but a miss costs one control period of fallback instead of a full cold start. Cold start is unavoidable only at Pod start-up and after a crash. The Discussion now recommends abandon-on-miss with kill only for hung or crashed workers.

**Manuscript change.** Section IV-B *Decision Procedure* with the new Algorithm 1, which shows both miss policies; paragraph *Deadline sensitivity* in Section VI-B; Discussion (Section VII-A, RQ2).

## S4. Figures and layout

**Response.** All figures were regenerated as vector PDFs.

* Fig. 2 (E1 accuracy): value labels now sit on a white background, so the persistence line no longer crosses them.
* Fig. 3 (E2 overhead): period labels moved outside the plot area; shorter axis label.
* Fig. 5 (deadline sensitivity; Fig. 7 in v1): one distinct colour per CPU budget (previously four budgets shared one blue).
* Fig. 7 (live E4; Fig. 8 in v1): legend moved above the plot.
* Table XI (E4 repetitions; Table VII in v1): the header is now in a single row.
* Every table and figure is now referenced in the text, before or next to the place where it appears.
* Section layout: the paper now follows the standard structure of IEEE journal papers in this area (we used Agarwal, Rodriguez and Buyya, *IEEE Trans. Services Computing*, 17(5), 2024, as a model; it is now also cited in Section II-B and Table I). The v1 sections, which followed our course template, were reorganised without removing any content:
  * Introduction, now containing the motivation, the research questions, the contributions and a paper-organisation paragraph;
  * II Background and Related Work, ending with the research gap;
  * III Problem Formulation and System Model, with a notation table (Table II), the replica policy and Proposition 1;
  * IV Budget-Aware Predictive Scaler, with the decision procedure as Algorithm 1;
  * V Evaluation Methodology, with an experiment overview (Table III) and the experimental setup;
  * VI Results, organised by research question, each subsection closing with a boxed key finding;
  * VII Discussion;
  * VIII Threats to Validity and Limitations;
  * IX Conclusion and Future Work.

  This also removes the float-order artefact in the section numbering.

**Manuscript change.** `cutoff3/experiments/make_figures.py`; whole-paper restructuring (all sections).
