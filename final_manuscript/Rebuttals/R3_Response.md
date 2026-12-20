# Response to the second-round review (`Reviews/R2.pdf`)

**Manuscript:** *Does the Forecaster Matter? A Causal, Budget-Constrained Evaluation of Prophet–LSTM Autoscaling against Persistence for CPU-Bound Kubernetes Services*
**Decision received:** Minor-to-moderate revision
**Revision date:** 21 December 2026

We thank the reviewer for checking the numbers against the tables. Earlier answers are in `R1_Response.md` and `R2_Response.md`. For each point we give the comment (shortened), what we did, and where the change is. Where we did not run the new experiment that was asked for, we say so, explain why, and describe the alternative fix we used. The reviewer offered that alternative in the same comment.

## Changes requested by the supervisor in this round

| Request | Done |
|---|---|
| Abstract of at most 280 words | 275 words. It now names the NASA weekend gain as simulation-only (C2) and the HPA's real-time advantage as faster actuation (C4) |
| At most 7–8 tables; drop unimportant ones | 20 tables → 8: related work, E1 accuracy, E2 cold start, E2 miss policies, E3 provisioning + bootstrap (merged), fixed-clock live runs, TOST summary (new, C5) and longer horizons (compact). Notation, design, audit, scenarios, environment, Diebold–Mariano, re-fitting, capacity, replica counts, fidelity, robustness, horizon accuracy and the old E3/bootstrap tables are now short paragraphs in the text |
| Improved results in bold | Bold marks the best causal forecaster (E1), significant gains over persistence after Holm correction (E3, horizons), the lower fallback share (miss policies), the lowest Θ_U in each live block, and equivalence at δ = 0.5 pp (TOST) |
| 23 → 13–14 pages | 13 pages, with all 43 references kept and renumbered in citation order |
| Introduction edited by the supervisor | Kept verbatim |

## Point-by-point response

### C1. Live miss-policy runs are single-seed and mis-targeted at 50m and 250m

**Not re-run. We used the reviewer's alternative.** Repeating the live runs with three seeds at three budgets means 18 runs. Each run needs a cold start of 10–15 min at 1.0 GHz plus the replay, which comes to about 8–10 hours. During that time the CPU clock must be locked with root rights and the laptop cannot be used. This was not feasible during the examination period.

**Change (Section VI-B, Threats to validity).** The live claim is now limited to confirming the mechanism at 100m. There, with D = 3.79 s (the measured 1.0 GHz median), *abandon* missed 15 of 30 periods with no restart. Under *kill*, every new worker needed 10 periods to start, so all 30 periods fell back. The text says that one run per policy does not rank the policies by provisioning. The 50m and 250m runs are moved to a short "saturation note". It explains that their deadlines (7.15 s and 1.36 s) were just below the CFS latency floor (7.2 s and 1.4 s), so they test saturation and not the 50 % regime. Their only use is to show that a *kill* restart grows from 3–4 periods at 250m to about 22 periods at 50m. The Θ_U values of these fallback-only runs are no longer reported. The ranking claim rests on E2 (the miss-policy table), which runs 60 periods per configuration in CPU-limited containers.

### C2. NASA diurnal check is single-seed and host-contaminated; NASA steady never replayed live

**Not re-run. We used the reviewer's alternative.** Three seeds × three scalers on an idle host takes about 4–5 hours with the clock locked. A live replay of NASA `steady` takes a further 2–3 hours. We could not run either during the examination period.

**Changes.**
* The abstract now says the hybrid "helps only on smooth NASA weekend load, in simulation only".
* Finding 5, the Conclusion ("…a small, workload-dependent one on NASA that was shown in simulation only") and Threats to validity also state that the NASA weekend gain was not replayed live.
* Section VI-E says that the NASA check has one seed per scaler and that a browser loaded the host during two of its runs. For that reason we use only its replica counts (pod-minutes within 2 %, hybrid loss +1.05 pp simulated vs. +1.04 pp live) and not its SLO violations. The fixed-clock table also marks those SLO values as not comparable.

### C3. The latency explanation for the 4× hybrid loss is not isolated

**Done, in the simulator (the reviewer's second option).** New script part: `python experiments/e7_second_review.py delay` writes `results/e7_delay.json`. For each of the three fixed-clock 4× seeds, it replays the forecasts that each scaler actually published live. A share q of periods acts on the previous period's value, which is what happens when a forecast reaches KEDA after its 15 s read. Means over the three seeds:

| Scaler | Live Θ_U | Sim, no delay | Sim, q = 8/12 | Sim, q = 1 |
|---|---|---|---|---|
| Persistence | 1.80 | 1.91 | 3.27 | 2.68 |
| Hybrid | 2.95 | 1.85 | **2.86** | 2.37 |

Acted on at once, the hybrid's own forecasts are no worse than persistence (1.85 vs. 1.91 %), so the forecasts themselves do not cause the penalty. When the measured share of late scale-ups (8 of 12) acts one sync late, the simulated hybrid matches its live result (2.86 vs. 2.95 %). The same delay applied to persistence costs +0.8 pp (q = 1) to +1.4 pp (q = 8/12), which brackets the observed +1.15 pp. Section VI-D ("Controlled test") reports this. A live test with a synthetic 4 s sleep in the persistence scaler was not run, for the same time reasons as C1.

### C4. The real-time HPA comparison confounds the signal with the control period

**Not re-run. We used the reviewer's alternative.** Five more real-time seeds with request-rate scalers at a 15 s period would take about 5 hours with the clock locked.

**Changes.**
* The abstract says: "In real time the HPA under-provisions least because it acts four times per minute, an effect of faster actuation rather than of the CPU signal."
* Finding 4 says: "The HPA's real-time advantage reflects its four times faster actuation, not its CPU signal."
* Section VI-D states that the comparison violates assumption A3 (the same period) of Proposition 1.
* The Discussion assigns the effect to the period part of the second term of the decomposition, Eq. (4).
* The Conclusion lists the 15 s real-time run as future work.

### C5. Post-hoc equivalence margin

**Done.**
* **Justification (Section V-E), independent of the hybrid-versus-persistence interval.**
  * *Operational:* the HPA itself ignores a deviation of up to 10 % from its target (|ρ − 1| ≤ 0.1), so per period it treats shortfalls of up to about 9 % of demand as no difference. 1 pp of Θ_U is a ninth of that.
  * *Statistical:* 1 pp is about twice the seed-to-seed standard deviation of one scaler's live Θ_U (0.5–0.6 pp), the smallest difference that three to five runs can resolve.
* The text also says openly that the margin was fixed after the first live runs. That is why both margins are now reported.
* **New compact table (TOST summary, Section VI-D).** It gives the paired difference, the 90 % interval and the TOST p at δ = 0.5 and δ = 1 pp, for the four live comparisons and the two FIFA simulations:
  * 100m live: p = 0.154 / 0.040;
  * 500m live: p = **0.013** / 0.003;
  * fixed clock 4×: p = 0.992 / 0.901;
  * fixed clock real time: p = 0.391 / 0.017;
  * simulated `bursty`: passes only at δ = 1;
  * simulated `ramp`: passes at both margins.

  The text concludes that the live runs rule out differences above 1 pp, but not differences above 0.5 pp.

### C6. Title wrap, Table XVII symbol, resample count

**Done.**
* **Title:** in the 13-page version the full title is set above the author block on page 1 (checked in the compiled PDF).
* **Table XVII** (robustness) was removed during the table reduction. Its content is now one sentence in Section V-E (block lengths of 15 and 60 min and the automatic length change no conclusion), so the missing-symbol caption no longer exists.
* **Resample count:** the old Table XIII (E3 bootstrap, 2,000 resamples) was replaced by the merged E3 provisioning table. It is rebuilt (`compact_tables()` in `e7_second_review.py`) from the 10,000-resample, 30-min-block, Holm-adjusted results of `e6_revision_stats.py`. The manuscript now states 10,000 resamples everywhere. The longer-horizon table uses the same 10,000-resample block bootstrap. No table in the manuscript now uses the old 2,000-resample script (`e5_statistics.py`).

### Section 3. Rebuttal–manuscript mismatches

* **50m/250m deadlines:** this response and the manuscript now say the same thing. Both deadlines were scaled from E2, lay below the 1.0 GHz CFS latency floor, and are reported only as a saturation note (see C1).
* **Table XIII resample count:** fixed in the manuscript (see C6). The bootstrap results come from one source, with 10,000 resamples.
* **Title:** the rendered PDF now matches what the rebuttal says (see C6).

## Status

| Point | Status |
|---|---|
| C3, C5, C6, Section 3 | Done |
| C1 | Claim restricted to mechanism confirmation at 100m; 50m/250m moved to a saturation note. Three-seed live reruns not run (≈ 8–10 h with the CPU clock locked) |
| C2 | NASA steady gain labelled simulation-only in the abstract, Finding 5, Conclusion and Threats; NASA diurnal caveat stated. Idle-host three-seed rerun not run (≈ 4–5 h) |
| C4 | Abstract, Finding 4 and Discussion state that the HPA's real-time advantage is faster actuation. Five-seed 15 s real-time run not run (≈ 5 h) |

The three skipped experiments are listed as future work and can be run after the examinations without changing the code.
