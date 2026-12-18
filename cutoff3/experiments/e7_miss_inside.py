"""E7 (inside the container) - kill vs abandon when forecasts miss their deadline (second review, T4).

Drives the scaler's own BudgetedForecaster, one decision per control period, and logs every decision.
"""
import argparse
import json
import sys
import time

sys.path.insert(0, "/app")
from scaler.budget import BudgetedForecaster, cgroup_cpu  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["kill", "abandon"], required=True)
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--period", type=float, default=15.0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from pbscale import data
    import pandas as pd
    hist, sc = data.history_before("bursty", 1500), data.scenario_frame("bursty")
    full = pd.concat([hist, sc], ignore_index=True)
    y, k0 = full.y.to_numpy(float), len(hist)
    fc = BudgetedForecaster("prophet_lstm", "fifa", fast=False, on_miss=a.policy)
    while not fc._poll_ready(5):
        pass
    cg0, t0, rows = cgroup_cpu(), time.perf_counter(), []
    for i in range(a.n):
        k, w = k0 + 1 + i, time.perf_counter()
        r = fc.forecast(full.ds.iloc[k - 1500:k], y[k - 1500:k], a.deadline)
        cg = cgroup_cpu()
        rows.append(dict(t=w - t0, reason=r["reason"] or "ok", call_ms=1000 * (time.perf_counter() - w),
                         wall_ms=r.get("wall_ms"), cpu_ms=r.get("cpu_ms"), usage_ms=cg["usage_usec"] / 1000,
                         nr_periods=cg["nr_periods"], nr_throttled=cg["nr_throttled"], mem_mb=cg["memory_current"] / 2**20))
        time.sleep(max(0.0, t0 + (i + 1) * a.period - time.perf_counter()))
    cg1 = cgroup_cpu()
    fc.kill()
    json.dump(dict(vars(a), cpu_limit=cg0.get("cpu_limit_cores"), cold_starts=fc.cold_starts, decisions=rows,
                   usage_ms=(cg1["usage_usec"] - cg0["usage_usec"]) / 1000,
                   nr_periods=cg1["nr_periods"] - cg0["nr_periods"],
                   nr_throttled=cg1["nr_throttled"] - cg0["nr_throttled"]), open(a.out, "w"), indent=1)
