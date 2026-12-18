# Response to the second review (`Reviews/R1.pdf`)

**Manuscript:** *Does the Forecaster Matter? A Causal, Budget-Constrained Evaluation of Prophet–LSTM Autoscaling against Persistence for CPU-Bound Kubernetes Services* (title narrowed, see S1)
**Decision received:** Major Revision
**Revision date:** 18 December 2026

We thank the reviewer for a precise review. This file answers the second review; the answer to the first one is in `R1_Response.md`. For each point we give the comment (shortened), our response, and the change in the manuscript.

**What the review changed in our results**

* **The live HPA gap was mostly our calibration error (T1).** The logged CPU use of the pods shows a real capacity of 5.6–5.9 req/s instead of the calibrated 4.0. Scored against the measured capacity, the HPA's Θ_U in the compressed check run is 0.6 %, not 20.7 %. The runs that the reviewer asked for (fixed clock, capacity measured before every run, three paired seeds) confirm it: the gap between persistence and the HPA is 2.0 pp and not significant, instead of 20.3 pp.
* **The hybrid is worse than persistence in these runs (T1, T2).** It under-provisions by 1.2 pp more in all three seeds. The logs point to its inference latency, which the simulator ignores.
* **In real time the picture changes (T3).** Over five paired seeds at 60 s per trace minute the hybrid is equivalent to persistence within 1 pp (−0.45 pp, 90 % CI [−0.82, −0.08]). The HPA, which reads CPU every 15 s while the request-rate scalers act once a minute, under-provisions least (0.3 vs. 2.8–3.2 %) for 10 % more pod-minutes.
* **Two claims did not survive Holm correction (T5).** The gain of AR(10) over persistence on `bursty` at h = 3 and 5 is no longer called significant. The gain on `ramp` still is.
* **Re-fitting does not rescue the hybrid (T7).** It lowers under-provisioning by over-forecasting, with a larger RMSE and 10 % more pods.
* **"Abandon" had a bug (T4).** Our implementation queued a new request behind every late one. We fixed it, tested it and measured both policies.

**Status**

| Point | Status |
|---|---|
| T2, T5, T7, S1, S2, S3 | Done |
| T6 | Done: ten starts per budget at 25m–1000m, at 15 s and at 60 s pacing |
| T4 | Done in E2 (CPU-limited containers) and live (E4) at 50m, 100m and 250m, one run per policy and budget |
| T1 | Done: nine paired live runs with a fixed CPU clock and capacity measured before every run |
| T8 | Done on one NASA `diurnal` slice, one seed per scaler; other programs used the host during two of the three runs |
| T3 | Done: boot times, simulator, and five paired real-time seeds with a fixed clock (15 runs) |
| S4 | Done: paths and version labels removed; the placeholder funding statement removed |

All runs that the review asked for have now been executed, the T3 and T4 runs on 18 December 2026 with `cutoff3/scripts/run_e4_review2.sh all` (17 runs) and `t4budgets` (4 runs), and the remaining T6 containers on the same day. The script refuses to start unless the CPU clock is fixed, and measures the pod capacity before every run. In all 21 live runs the clock stayed at or below 1.01 GHz and the mean host load was 17–22 %.

---

## T1. Live HPA results confounded by clock drift and throttling

> **Comment.** The clock moved between 1.18 and 1.90 GHz, so the live HPA comparison is confounded. Pin the governor and disable turbo, or recalibrate C immediately before each run under locked clocks, and report paired HPA results.

**Response.** We agree, and the logs show that the problem was larger than we had reported.

1. *Measured capacity.* The six runs of the real-time check logged the CPU use of the pods, so the capacity they really had can be computed (CPU request divided by CPU per request):

   | Scaler | Replay | Clock (GHz) | Capacity (req/s) | Θ_U nominal → measured (%) | Θ_O nominal → measured (%) |
   |---|---|---|---|---|---|
   | HPA | 4× | 1.85 | 5.95 | 20.7 → **0.6** | 3.8 → 24.1 |
   | HPA | real time | 1.18 | 3.62 | 1.0 → 1.4 | 49.9 → 36.2 |
   | Persistence | 4× | 1.86 | 5.89 | 1.8 → 0.0 | 6.3 → 53.8 |
   | Persistence | real time | 1.88 | 5.64 | 4.1 → 0.0 | 4.9 → 42.1 |
   | Prophet–LSTM | 4× | 1.89 | 5.68 | 2.2 → 0.0 | 6.5 → 48.1 |
   | Prophet–LSTM | real time | 1.90 | 5.75 | 3.1 → 0.0 | 4.4 → 45.8 |

   The HPA was following the true capacity; our calibrated value (4.0) was about 45 % too low.
2. *Drift within a run.* In the real-time HPA run the clock stayed at 0.94 GHz for the first 20 minutes and then rose to 1.89 GHz. Pod capacity went from 2.8 to 6.5 req/s in the same run. An average per run is therefore not enough, which supports the reviewer's request for a fixed clock.
3. *Consequence.* We no longer read the live HPA Θ_U as a property of the HPA. The comparison between the hybrid and persistence is not affected, because both scale on the request rate with the same target per pod.
4. *Paired runs with a fixed clock (done).* Turbo was disabled and the CPU held at its 1.0 GHz base clock. C was measured on one pod immediately before every run. The 30-minute flash-crowd onset was replayed with three seeds per scaler:

   | Scaler | C before run (req/s) | C in run (req/s) | Θ_U (%) | Θ_U, C in run (%) | Θ_O (%) | Pod-minutes | SLO violations (%) |
   |---|---|---|---|---|---|---|---|
   | HPA | 2.92 ± 0.14 | 2.91 ± 0.07 | 3.8 ± 2.3 | 3.7 ± 0.4 | 6.4 ± 1.9 | 191 ± 8 | 5.1 ± 1.7 |
   | Persistence@100m | 2.96 ± 0.03 | 2.94 ± 0.06 | 1.8 ± 0.6 | 2.1 ± 0.7 | 8.0 ± 1.3 | 198 ± 3 | 4.9 ± 0.9 |
   | Prophet–LSTM@100m | 3.02 ± 0.03 | 2.96 ± 0.03 | 2.9 ± 0.6 | 3.6 ± 0.5 | 7.1 ± 0.8 | 194 ± 3 | 5.0 ± 0.8 |

   | Paired difference in Θ_U | Seeds 1, 2, 3 (pp) | Mean (pp) | 95 % CI | p (Holm, 18 comparisons) |
   |---|---|---|---|---|
   | Persistence − HPA | −2.57, −3.54, +0.13 | −1.99 | [−6.71, +2.73] | 0.21 (1.00) |
   | Hybrid − HPA | −1.31, −2.34, +1.13 | −0.84 | [−5.26, +3.58] | 0.50 (1.00) |
   | Hybrid − persistence | +1.27, +1.20, +1.00 | +1.15 | [+0.81, +1.50] | 0.005 (0.09) |

   The HPA gap is gone. No difference in pod-minutes or SLO violations is significant.
5. *The hybrid's extra under-provisioning.* Acted on at once in the simulator, the hybrid's published forecasts give no higher Θ_U than those of persistence (1.5–2.4 vs. 1.5–2.6 %). At 1.0 GHz a forecast takes 3.8 s (median). The HPA reads the metric every 15 s, and 8 of the hybrid's 12 scale-ups arrived 18 s or more after the start of their period, against at most 3.3 s for 10 of the 11 of persistence. No forecast was late by its 15 s deadline. We found this explanation after the runs and did not test it separately.
6. *Limits.* At 1.0 GHz requests take longer, so SLO violations are higher for all scalers than in the earlier runs. The clock never exceeded 1.0 GHz, but 21–28 % of the 2 s samples were below 0.9 GHz, about equally for all scalers. The seeds vary the arrival noise of one 30-minute slice only.

**Manuscript change.** Abstract. Section V-F (fixed-clock setup). Section VI-D: new paragraphs *The HPA gap disappears when capacity is measured*, *With a fixed clock and a measured capacity, the HPA gap is gone* and *A forecast that is not late can still act late*, new Tables XV and XVI, Finding 4. Sections VII-A, VII-B and VII-D. Section VIII (internal validity): the HPA results of the runs without a fixed clock should not be read as a property of the HPA itself. Section IX.

---

## T2. Equivalence claimed from non-significance

> **Comment.** "Indistinguishable on bursty", a live CI of [−0.94, +1.25] with n = 3, a reversal with n = 1, and "tied" on FIFA rest on non-significance. Use TOST with a stated margin, or n ≥ 10.

**Response.** We agree. We added two one-sided tests (TOST) with a margin of 1 pp of Θ_U. **We chose the margin after the experiments**, so we also report the smallest margin at which each comparison passes.

| Comparison (Θ_U) | Difference (pp) | 90 % CI | TOST p at 1 pp | Smallest margin (pp) |
|---|---|---|---|---|
| Live, hybrid@100m − persistence (n = 3) | +0.16 | [−0.59, +0.90] | 0.040 | 0.90 |
| Live, hybrid@500m − persistence (n = 3) | −0.12 | [−0.30, +0.07] | 0.003 | 0.30 |
| Simulated, `bursty` | +0.16 | [−0.23, +0.68] | – | 0.68 |
| Simulated, `ramp` | +0.23 | [−0.12, +0.45] | – | 0.45 |

* At a stricter margin of 0.5 pp the 100m comparison fails (p = 0.15). The manuscript says that a live difference of up to 0.9 pp is not excluded.
* Pod-minutes at 500m are *not* equivalent (90 % CI [+0.7, +3.8] %), and we say so.
* *AR(10) vs. persistence on FIFA.* AR(10) is significantly better in squared error. In absolute error the two are equivalent within 0.7 % of persistence's MAE (90 % CI [−0.55, +0.70] %). "Tied" was replaced by these two statements.
* *The n = 1 reversal.* We now state that this check cannot rank the two scalers. The five real-time seeds (T3) do: there the hybrid is equivalent to persistence at the 1 pp margin (90 % CI [−0.82, −0.08]).
* *The new fixed-clock runs do not support equivalence.* On the 30-minute onset at 1.0 GHz the hybrid's Θ_U is 1.15 pp higher (90 % CI [+0.92, +1.39]), outside the 1 pp margin (T1, item 5). The abstract no longer claims equivalence; the text limits it to the 100-minute slice with a free clock.
* The wording "indistinguishable" is gone. Everything else is called "no significant difference".

**Manuscript change.** Section V-E (equivalence paragraph, reference to Schuirmann 1987), Section VI-A, Section VI-D, Section VII-A, Section VIII (conclusion validity).

---

## T3. Four-fold time compression

> **Comment.** Measure pod boot times in kind, and run at least five paired seeds at 60 s per trace minute.

**Response.**

1. *Pod boot times (done).* We measured them in all existing live runs. In 114 scale-ups the requested pods were ready after 4.1 s (median), 6.3 s (95th percentile) and at most 6.5 s, sampled every 2 s. This is below half of the compressed 15 s period and about a tenth of the 60 s period. A pod requested for the next period is ready within it in both cases. Start-up is still four times longer relative to the load under compression, and the manuscript says so.
2. *Simulator at both speeds (done).* See T8: the runs at 60 s are predicted more accurately than the compressed ones, because the rate measured over 15 s carries more counting noise.
3. *Five paired seeds at 60 s (done).* With the clock fixed at 1.0 GHz and the capacity measured before every run, we replayed the 30-minute onset in real time with five seeds for the HPA, persistence@100m and the hybrid@100m (15 runs, Table XVI).

   | Paired difference (5 seeds) | Θ_U (pp) [95 % CI] | p (Holm, 18) | Pod-minutes | SLO violations (pp) |
   |---|---|---|---|---|
   | Persistence − HPA | +2.93 [+2.18, +3.68] | 0.005 | −19.6 | +2.0 |
   | Hybrid − HPA | +2.48 [+1.73, +3.23] | 0.008 | −18.7 | +1.6 |
   | Hybrid − persistence | −0.45 [−0.93, +0.03] | 0.36 | +0.9 (n.s.) | −0.45 (n.s.) |

   * *Hybrid vs. persistence.* The sign reverses from +1.15 pp at 15 s per trace minute to −0.45 pp, lower in all five seeds but not significant. The 90 % CI [−0.82, −0.08] lies within the 1 pp margin, so the two are equivalent in real time. The hybrid's forecast still takes 3.7 s, and 16 of its 23 scale-ups reach the Deployment 17–21 s into the period (persistence: all 21 within 6 s), but that is a third of a 60 s period instead of more than a 15 s one. This agrees with the latency explanation of T1 but does not prove it, because the Prometheus window and the stabilisation also change with the speed.
   * *HPA.* In real time it under-provisions least (Θ_U 0.3 ± 0.1 %) and violates the SLO 1.6–2.0 pp less often, but uses about 10 % more pod-minutes and over-provisions 6 pp more. It reads CPU every 15 s at any replay speed, so in real time it reacts four times within a trace minute, while the request-rate scalers act once per minute. The manuscript states that this compares control periods as much as signals, that Proposition 1 assumes one control period for both, and that we did not run the request-rate scalers with a 15 s period in real time.
   * *Simulator.* It predicts the pod-minutes of both request-rate scalers within 3 % but under-predicts those of the HPA by 9–12 %, because it lets the HPA act once per minute (Finding 5 now says so).

**Manuscript change.** Abstract. Section V-F (fixed-clock item). Section VI-D: new paragraphs *Pod start-up is short compared with the control period* and *In real time the delay matters less, and the HPA under-provisions least*; real-time paragraph reworded; Table XVI extended by the real-time block; Finding 4. Section VI-E and Finding 5. Sections VII-A, VII-B, VII-D, VIII and IX.

---

## T4. Abandon-on-miss recommended without evaluation

> **Comment.** All experiments use *kill*; *abandon* is never executed, and the claim of at most two periods of fallback ignores queued CPU contention. Run E2 and E4 with *abandon* at 50m, 100m and 250m, and report miss rates, queued worker contention and fallback duration.

**Response.** The reviewer was right on both counts. While preparing the runs we found a bug in our *abandon* code: it sent a new request behind every late one, so a slow worker built up exactly the backlog that the reviewer describes. At most one request is now outstanding, and a test covers it. We then ran both policies for 60 control periods each at deadlines that bind (the median latency measured in E2):

| CPU | D (s) | P (s) | Policy | Late answers | Periods without worker | Fallback (%) | Longest fallback (periods) | Quota used (%) | Throttled (%) |
|---|---|---|---|---|---|---|---|---|---|
| 50m | 5 | 15 | abandon | 44 | 0 | 73 | 17 | 36 | 96 |
| | | | kill | 2 | 58 | 100 | 60 | 100 | 100 |
| 100m | 2.65 | 15 | abandon | 17 | 0 | 28 | 3 | 17 | 92 |
| | | | kill | 4 | 55 | 98 | 35 | 97 | 100 |
| 250m | 0.95 | 15 | abandon | 23 | 0 | 38 | 5 | 6 | 82 |
| | | | kill | 8 | 41 | 82 | 30 | 81 | 100 |
| 50m | 5 | 5 | abandon | 49 | 1 | 83 | 16 | 95 | 99 |
| | | | kill | 1 | 59 | 100 | 60 | 100 | 100 |

* *Abandon* gave less fallback than *kill* in all four settings.
* Our claim of "one period, two if the answer is still running" was **wrong** and has been removed. Misses can follow one another, for up to 17 periods at 50m.
* *Abandon* does not create capacity. When a forecast takes about a whole period (last setting), the worker uses 95 % of its quota and 83 % of the periods still fall back. The recommendation now says: set the deadline clearly above the median latency, and then abandon rather than kill.
* *Live (E4).* We ran the hybrid at the fixed clock on the 30-minute onset, once per policy and budget. At 100m D = 3.79 s, its median latency in the first fixed-clock run; at 50m and 250m D is the E2 median scaled by the same live-to-offline ratio of 1.43 (7.15 s and 1.36 s):

  | CPU | D (s) | Policy | Late answers | Restarts | Fallback (%) | Θ_U (%) | Pod-min | SLO viol. (%) |
  |---|---|---|---|---|---|---|---|---|
  | 50m | 7.15 | abandon | 30 of 30 | 0 | 100 | 5.4 | 184 | 6.3 |
  | | | kill | 2 of 30 | 2 | 100 | 7.2 | 180 | 6.1 |
  | 100m | 3.79 | abandon | 15 of 30 | 0 | 50 | 3.9 | 194 | 4.8 |
  | | | kill | 3 of 30 | 3 | 100 | 4.2 | 186 | 6.8 |
  | 250m | 1.36 | abandon | 29 of 30 | 0 | 97 | 4.3 | 185 | 6.9 |
  | | | kill | 7 of 30 | 7 | 100 | 4.9 | 185 | 7.2 |

  Under *kill* every new worker needed 10 periods (150 s) before it could answer, and its first answer missed the deadline again, so the scaler never left the fallback. This confirms the E2 mechanism in the cluster. Both runs under-provision slightly more than the three hybrid runs without a binding deadline (2.5–3.7 %).

  At 50m and 250m the scaled deadlines turned out to lie just below the typical latency. Under CFS the latency is close to the forecast's CPU time (about 360 ms at 1.0 GHz) divided by the limit: 7.2 s at 50m and 1.4 s at 250m, with little spread. *Abandon* therefore fell back in 30 and 29 of 30 periods, still without a restart. Under *kill* a new worker needed about 22 periods (330 s) at 50m and 3–4 periods (45–60 s) at 250m, so the restart cost grows as the budget shrinks. The five runs that (almost) only published the fallback had Θ_U of 4.2–7.2 % with the same published decisions, so single live runs differ by up to 3 pp for reasons other than the policy. They also show that a deadline near the median latency is fragile: a change of D by a few per cent moves the miss share from almost none to almost all.
* *Limits.* Each E2 row and each live run is one run, so the live runs do not rank the policies by provisioning. At 50m and 250m the live deadline was below the typical latency, so these runs test the regime where nearly every forecast is late, not the one where half of them are.

**Manuscript change.** Section IV-B and Algorithm 1 (one outstanding request), Section V-F, Section V-F (fixed-clock item), Section VI-B (paragraph on miss policies rewritten, new Table XI, new paragraph *The live cluster shows the same* with all three budgets), Finding 2, Sections VII-A and VII-D, Section VIII.

---

## T5. E6 compares too few forecasters and only Θ_U

> **Comment.** Add MA(5), seasonal naive, ETS and GBT at longer horizons. Report Θ_U, Θ_O, T_U and mean pods with 95 % block-bootstrap CIs for all forecasters.

**Response.** Done. Table XIX now has nine forecasters at h = 1…5, and Table XX has Θ_U, Θ_O, T_U and mean pods for all of them plus the HPA and the oracle at h = 1, 3, 5 in all four scenarios. It gives the paired ΔΘ_U against persistence with a 95 % block-bootstrap interval, and marks for each metric the differences that remain significant after Holm correction over 96 comparisons. The intervals for Θ_O, T_U and pods are in the released result file, because the table has no room for them.

* *Accuracy.* ETS matches AR(10) on both traces (0.79 and 0.91 of persistence's RMSE at h = 5). Boosted trees are the most accurate model on FIFA from h = 3 on (0.84 at h = 5). The released hybrid is behind all three on both traces.
* *Scaling.* Only AR(10) and ETS beat persistence significantly on FIFA, and only on `ramp` (−0.45 to −0.60 pp at h = 3 and 5). Boosted trees do not turn their accuracy into better provisioning.
* *Correction.* We had called the AR(10) gain on `bursty` (−0.27 and −0.28 pp) significant. It is not after Holm correction, and neither is the loss of the tuned hybrid there. Both statements were changed.
* *Unchanged.* The hybrid pays off only on `steady` (−0.55, −1.33 and −2.18 pp). The seasonal naive forecast has an even lower Θ_U there, but with 58–63 % more pods.

**Manuscript change.** Section IV-C (two new reference forecasters), Section VI-F rewritten, Tables XIX and XX replaced, Finding 6 reworded.

---

## T6. E2 uses 30 decisions at 1 s pacing and one cold start

> **Comment.** Repeat E2 across at least 10 cold starts per CPU budget with 15 s and 60 s pacing, and report median and p95 cold-start and steady-state metrics.

**Response.** Done for the hybrid at 25m–1000m, with ten fresh containers per budget at 15 s and ten at 60 s pacing (five decisions per start; the first 60 s start at 100m makes 30). Persistence and the boosted trees have ten starts at 100m.

| Forecaster | CPU | Pacing | Cold start median / p95 (s) | Latency median / p95 (ms) | CPU median / p95 (ms) |
|---|---|---|---|---|---|
| Hybrid | 25m | 15 s | 907 / 964 | 8949 / 9910 | 270 / 296 |
| Hybrid | 50m | 15 s | 511 / 556 | 5049 / 5510 | 252 / 274 |
| Hybrid | 100m | 15 s | 252 / 271 | 2398 / 2698 | 242 / 273 |
| Hybrid | 250m | 15 s | 98 / 102 | 900 / 1009 | 235 / 268 |
| Hybrid | 500m | 15 s | 47 / 50 | 399 / 507 | 222 / 266 |
| Hybrid | 1000m | 15 s | 14.1 / 14.5 | 155 / 177 | 157 / 178 |
| Hybrid | 25m | 60 s | 924 / 964 | 9098 / 9908 | 273 / 297 |
| Hybrid | 50m | 60 s | 517 / 556 | 4998 / 5597 | 250 / 280 |
| Hybrid | 100m | 60 s | 261 / 278 | 2399 / 2700 | 247 / 274 |
| Hybrid | 250m | 60 s | 77 / 82 | 701 / 787 | 188 / 206 |
| Hybrid | 500m | 60 s | 31 / 33 | 223 / 313 | 145 / 174 |
| Hybrid | 1000m | 60 s | 14.0 / 14.8 | 134 / 146 | 135 / 148 |
| Persistence | 100m | 15 s | 30 / 31 | 0.4 / 0.5 | 0.4 / 0.5 |

* *Pacing.* Realistic pacing does not make a decision more expensive. From 25m to 1000m the median latency at 60 s pacing is at most 2 % above that at 15 s; at 100m it is 2.40 s at both, against 2.65 s at 1 s. At 250m–1000m the 60 s starts were 14–44 % faster, but at 250m and 500m their cold starts, which the pacing cannot affect, were also 21–34 % shorter, so we attribute this to the host during the two batches, not to the pacing.
* *Cold-start spread.* The p95 is at most 9 % above the median. The paper now quotes the median (252 s at 100m) instead of the single value of 270 s.
* *In-cluster difference.* Start-to-start variance does not explain the 356 s measured in the cluster, because the slowest of the ten offline starts took 275 s. The scaler logs attribute the difference to the container and server start and to the quota that the worker shares with the server process.
* *25m.* Ten starts now give a median cold start of 907 s (p95 964 s), against the single 868 s reported before.
* *Not done.* One controller that serves several deployments was not tested; this is now stated as a limitation.

**Manuscript change.** Section V-F, Section VI-B (cold-start item, new paragraph *Realistic pacing does not change the cost*, new Table IX), abstract, Finding 2, Sections VI-D, VII-A and VIII.

---

## T7. Effect of re-fitting not measured

> **Comment.** Simulate periodic re-fitting (24 h and 7 d) on WorldCup98 and quantify the compute cost.

**Response.** Done. We replayed the 26 test days with four schedules. A re-fit is a new Prophet fit plus one warm-started LSTM epoch, and each day is scored as its own scenario.

| Schedule | CPU per re-fit (s) | RMSE vs. pers. (h = 1) | Θ_U (%) | ΔΘ_U vs. pers. (pp) | Θ_O (%) | Pods |
|---|---|---|---|---|---|---|
| Persistence | – | 1.00 | 0.62 | – | 24.1 | 4.92 |
| Hybrid, never | – | 1.24 | 3.88 | +3.25 [+1.70, +4.96] | 19.1 | 4.45 |
| Weekly, last 7 days | 8.9 | 1.62 | 0.37 | −0.25 [−0.40, −0.09] | 33.0 | 5.39 |
| Daily, last 7 days | 6.9 | 2.01 | 0.51 | −0.11 [−0.46, +0.31] | 37.8 | 5.67 |
| Weekly, all data | 60.1 | 1.20 | 1.17 | +0.54 [+0.19, +0.95] | 23.8 | 4.90 |
| Daily, all data | 60.2 | 1.24 | 2.22 | +1.59 [+0.12, +3.49] | 24.5 | 4.88 |

* Without re-fitting the hybrid degrades badly (Θ_U 28.8 % at h = 5).
* No schedule makes it more accurate than persistence. The one schedule with a lower Θ_U than persistence achieves this by over-forecasting: more pods, higher Θ_O and a larger RMSE.
* At h = 5 no schedule beats persistence.
* *Cost.* A re-fit on 7 days took 200 s at a 100m limit. A re-fit on the full history needs 60 s of CPU, i.e. at least 10 minutes of a 100m controller's whole quota. Re-fitting has to run outside the controller.

We tested one re-fit recipe. Other recipes (more epochs, a tuned window) may behave differently.

**Manuscript change.** Section VI-B: new paragraph *Periodic re-fitting repairs provisioning, not accuracy* and Table X. Section V-F (parameters). Section VII-C.

---

## T8. Simulator fidelity checked on one slice with fitted parameters

> **Comment.** The check uses one slice, a post-hoc capacity ratio and replayed forecasts. Validate end to end on another slice (e.g. NASA diurnal) with independently calibrated parameters.

**Response.** We agree that the earlier check was partly circular. We added checks in which nothing is fitted to the predicted runs.

1. *Persistence.* With Poisson counting noise at the length of the measurement window as the only addition, the live Θ_U lies in the simulated 5–95 % range in all three settings: 0.78 % in [0.74, 2.10], 1.79 % in [1.53, 4.64] and, in real time, 4.12 % in [2.62, 4.73].
2. *Offline forecasts instead of replayed ones.* The real-time runs of persistence and the hybrid are predicted to 0.25 pods RMSE (Θ_U 4.04 vs. 4.12 % and 3.12 vs. 3.07 %). The compressed runs are predicted less well (0.47 and 0.66 pods), with Θ_U too high.
3. *HPA.* A constant measured capacity is **not** sufficient. It halves the pod error in the compressed run (1.6 → 0.8) but misses the real-time run (3.0), in which the capacity more than doubled midway. Applying the replica rule to the measured CPU reproduces the pod-minutes of both runs within 5 %. So the rule is right, and the missing part is the drift of the CPU signal.

4. *A second workload, end to end (done).* We replayed a NASA `diurnal` slice (22 August 1995, 08:00–08:30) live with a fixed clock. The simulator received only the capacity measured before each run and offline forecasts:

   | Scaler | Θ_U live / simulated (%) | Pod-minutes live / simulated | RMSE (pods) |
   |---|---|---|---|
   | HPA | 2.6 / 1.8 | 241 / 245 | 1.35 |
   | Persistence@100m | 1.4 / 1.8 | 244 / 245 | 0.65 |
   | Prophet–LSTM@500m | 2.4 / 2.8 | 225 / 222 | 0.65 |

   Pod-minutes agree within 2 %, and the simulator reproduces that the hybrid under-provisions more than persistence on this slice (+1.05 pp simulated, +1.04 live).
5. *Where it fails.* On the nine fixed-clock WorldCup98 runs the pod RMSE is 0.6–0.9 and pod-minutes are within 7 % in every run, but the simulator ranks the hybrid ahead of persistence (3.1 vs. 4.0 %), and live it is behind (2.9 vs. 1.8 %). It has no counting noise and no inference latency. The manuscript now says that the simulated results therefore favour slow forecasters.

**Limits of the NASA check.** It has one seed per scaler. During the persistence and hybrid runs a web browser raised the host load to 55 and 31 % (18 % in the HPA run), which cost the persistence run 19 % of its pod capacity. Both scalers act on the request rate, so we use their replica counts, but the table marks their SLO violations (12.0 and 6.4 %) as not comparable. The smooth weekend load on which the hybrid helps was not replayed live, so that gain is still a simulation result, and the limitations say so. Simulated HPA results are claimed for the idealised HPA only.

**Manuscript change.** Section VI-E: new paragraphs *Check without fitted parameters* and *End-to-end check on a second workload*, Table XVI (live and simulated), Table XVII and Fig. 8 show the simulator with nominal capacity, Finding 5 reworded. Section VIII (conclusion validity).

---

## S1. Scope of title and claims

> **Comment.** Narrow the title and claims to CPU-bound single-service workloads, or add a modern benchmark or trace.

**Response.** We narrowed the claims. The title now ends in "for CPU-Bound Kubernetes Services". The abstract, the limitations and the conclusion name the scope: one CPU-bound service that scales as a unit, two public web traces, horizons of up to five minutes. A modern microservice benchmark and trace are listed as future work.

**Manuscript change.** Title, abstract, Section VIII (external validity), Section IX.

---

## S2. One hybrid family does not support claims about complex forecasters

> **Comment.** Include at least one compact learned baseline (e.g. LightGBM or a small ONNX network) in E1–E3, or restrict the claims to Prophet–LSTM.

**Response.** We did both.

1. *Compact learned baseline.* We added gradient-boosted regression trees (scikit-learn's histogram-based implementation, the same family as LightGBM). They are compared on the full E1 test splits and in the four E3 scenarios at h = 1, 3 and 5, and their cost was measured as in E2. The results are in the extended E6 tables, not in the original E1 and E3 tables.

   | At 100m | CPU per decision (ms) | Cold start, median (s) | Memory (MB) |
   |---|---|---|---|
   | Prophet–LSTM | 242 | 252 | 701 |
   | Boosted trees | 3.5 | 87 | 180 |
   | Persistence | 0.4 | 30 | 90 |

   On NASA the trees are more accurate than the released hybrid at every horizon (0.83 vs. 0.87 of persistence's RMSE at h = 1). On FIFA they are level with persistence at h = 1 (1.03, not significant) and the most accurate model from h = 3 on. In scaling they do not beat persistence significantly in any scenario.
2. *Restricted claims.* The cost results are now attributed to Prophet–LSTM on Stan and TensorFlow, and the text says that they are not costs of learned forecasters in general. The gap statement names Prophet–LSTM instead of "a hybrid deep forecaster".

**Manuscript change.** Section II-E, Section IV-C, Section VI-B (new paragraph *A compact learned forecaster is much cheaper*, Table IX), Section VI-F (Tables XIX and XX), Section VIII.

---

## S3. Proposition 1 is an idealised special case

> **Comment.** Reframe it (constant CPU per request, no saturation, no lag) and separate signal effects from forecasting effects.

**Response.** Done. The subsection is now called *Special Case: An Idealised CPU HPA Is a Persistence Forecaster*. The three assumptions are numbered in the statement, and the text says which of them fail on a real cluster. A new equation splits any difference between a predictive scaler and the HPA into a forecasting effect (scaler minus persistence) and a signal effect (persistence minus HPA). Live, the hybrid's −20.2 pp against the HPA consists of −20.3 pp signal effect and +0.2 pp forecasting effect. With a fixed clock and measured capacity it is −0.8 pp: −2.0 pp signal effect and +1.15 pp from the forecaster, here its latency.

**Manuscript change.** Section III-C, Section VI-D, Section VII-B.

---

## S4. Placeholder, internal paths and version labels

> **Comment.** Complete the funding statement. Remove internal paths, footnote 3 and the "pre-revision"/v1 columns.

**Response.** All repository paths, the footnote and the v1 columns and labels were removed from the text, the captions, Table XVII and Fig. 8. The former v1 column now shows the current simulator with nominal capacity, which is the comparison a reader needs. Readers are pointed to the public repository once. The placeholder funding statement was removed from the Declarations.

**Manuscript change.** Sections V–VI, Table XVII, Fig. 8, Declarations.

---

## References

We checked all 43 references again. The title, journal, volume, issue, pages and year of the 42 entries with a DOI match Crossref. Crossref has no author list for Herbst et al. 2018, so its authors could not be compared there, and it lists only the first page of Newey and West 1987. Holm 1979 has no DOI and was not checked online. No cited paper is marked as retracted in OpenAlex. Where an abstract was available (29 of 43), we compared it with what we say about the paper. One statement went too far and was corrected: Kapoor and Narayanan show the loss of the complex model's advantage in their civil-war case study, not "often" or "in general". One reference was added (Schuirmann 1987, for TOST).
