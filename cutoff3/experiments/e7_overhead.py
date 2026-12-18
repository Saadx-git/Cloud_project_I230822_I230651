"""E7 - Repeated cold starts, realistic pacing and deadline-miss policies under CPU limits (second review, T4 and T6).

  cold : 10 fresh containers per configuration, each = cold start + 5 decisions paced at 15 s
  pace : the same at 60 s (E2 used 1 s); the first start at 100m has 30 decisions
  miss : kill vs abandon, 60 control periods of 15 s, deadline = the configuration's median latency in E2, i.e.
         about half of the forecasts would be late; plus P = D = 5 s at 50m, where a forecast takes about one period
Up to five containers run at the same time (at most 1.8 cores of CPU limits on the 8 hardware threads).
Usage: python experiments/e7_overhead.py [--summarize-only]  -> results/e7/raw/*.json, results/e7_overhead.json,
report/tables/e7_cold.tex, e7_miss.tex
"""
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = f"{ROOT}/results/e7/raw"
REPS = 10


def docker(tag, budget, args):
    if os.path.exists(f"{RAW}/{tag}.json"):
        return
    cmd = ["docker", "run", "--rm", "--memory=2g", f"--cpus={budget}", "-e", "PBSCALE_DATA=/data", "-e", "HOME=/tmp",
           "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{ROOT}/upstream/repo/datasets:/data:ro", "-v", f"{RAW}:/out"]
    for d in ("experiments", "pbscale", "scaler", "models"):  # current code, same image and libraries as E2
        cmd += ["-v", f"{ROOT}/{d}:/app/{d}:ro"]
    subprocess.run(cmd + ["pbscale/scaler:c3", "python"] + args + ["--out", f"/out/{tag}.json"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("done", tag, flush=True)


def bench(model, budget, rep, n=5, interval=15):
    docker(f"cold-{model}-c{budget}-p{interval}-r{rep}", budget,
           ["/app/experiments/e2_bench_inside.py", "--model", model, "--n", str(n), "--interval", str(interval)])


def miss(budget, policy, deadline, period=15, n=60):
    docker(f"miss-{policy}-c{budget}-D{deadline}-P{period}", budget,
           ["/app/experiments/e7_miss_inside.py", "--policy", policy, "--deadline", str(deadline), "--period", str(period),
            "--n", str(n)])


def e2_median(budget):
    rows = json.load(open(f"{ROOT}/results/e2_overhead.json"))["rows"]
    r = next(r for r in rows if r["model"] == "prophet_lstm" and not r["fast"] and r["budget_cores"] == budget)
    return round(r["lat_p50_ms"] / 1000, 2)


def streams():
    reps = range(1, REPS + 1)
    return [
        [lambda r=r: bench("prophet_lstm", "0.05", r) for r in reps]
        + [lambda r=r: bench("prophet_lstm", "0.025", r, 5, 60) for r in reps[:5]]
        + [lambda r=r: bench("prophet_lstm", "1.0", r, 5, 60) for r in reps],
        [lambda r=r: bench("prophet_lstm", "0.1", r) for r in reps]
        + [lambda r=r, m=m: bench(m, "0.1", r) for m in ("persistence", "gbt") for r in reps]
        + [lambda r=r: bench("prophet_lstm", "0.025", r, 5, 60) for r in reps[5:]]
        + [lambda r=r: bench("prophet_lstm", "0.5", r, 5, 60) for r in reps],
        [lambda r=r, b=b: bench("prophet_lstm", b, r) for b in ("0.25", "0.5", "1.0") for r in reps]
        + [lambda r=r: bench("prophet_lstm", "0.025", r) for r in reps],
        [lambda p=p, b=b: miss(b, p, e2_median(float(b))) for b in ("0.1", "0.25") for p in ("abandon", "kill")]
        + [lambda: bench("prophet_lstm", "0.1", 1, 30, 60)]  # r1 of 100m at 60 s has 30 decisions, the others 5
        + [lambda r=r: bench("prophet_lstm", "0.1", r, 5, 60) for r in reps[1:]]
        + [lambda r=r: bench("prophet_lstm", "0.25", r, 5, 60) for r in reps],
        [lambda p=p: miss("0.05", p, e2_median(0.05)) for p in ("abandon", "kill")]
        + [lambda p=p: miss("0.05", p, 5, 5) for p in ("abandon", "kill")]
        + [lambda r=r: bench("prophet_lstm", "0.05", r, 5, 60) for r in reps],
    ]


def summarize():
    out = dict(cold={}, miss={})
    groups = {}
    for p in sorted(glob.glob(f"{RAW}/cold-*.json")):
        groups.setdefault(os.path.basename(p).rsplit("-r", 1)[0][5:], []).append(json.load(open(p)))
    q = lambda v: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), min=float(min(v)), max=float(max(v)))  # noqa: E731
    for k, rs in groups.items():
        out["cold"][k] = dict(
            runs=len(rs), cold_s=q([(r["cold_start"]["load_wall_ms"] + r["cold_start"]["first_call_wall_ms"]) / 1000 for r in rs]),
            rss_mb=q([r["cold_start"]["rss_mb"] for r in rs]), decisions=sum(len(r["decisions"]["wall_ms"]) for r in rs),
            latency_s=q(np.concatenate([r["decisions"]["wall_ms"] for r in rs]) / 1000),
            cpu_ms=q(np.concatenate([r["decisions"]["cpu_ms"] for r in rs])))
    for p in sorted(glob.glob(f"{RAW}/miss-*.json")):
        r = json.load(open(p))
        why = [d["reason"] for d in r["decisions"]]
        run = longest = 0
        for w in why:
            run = 0 if w == "ok" else run + 1
            longest = max(longest, run)
        out["miss"][os.path.basename(p)[5:-5]] = dict(
            n=len(why), **{f"n_{x}": why.count(x) for x in ("ok", "deadline", "busy", "cold_start")},
            fallback_pct=100 * (1 - why.count("ok") / len(why)), longest_fallback_periods=longest,
            restarts=len(r["cold_starts"]) - 1, cpu_util_of_limit_pct=100 * r["usage_ms"] / 1000
            / (r["decisions"][-1]["t"] + r["period"]) / float(os.path.basename(p).split("-c")[1].split("-")[0]),
            throttled_pct=100 * r["nr_throttled"] / max(r["nr_periods"], 1),
            max_call_s=max(d["call_ms"] for d in r["decisions"]) / 1000)
    json.dump(out, open(f"{ROOT}/results/e7_overhead.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    tables(out)


def tables(out):
    tex = lambda name, head, rows: open(f"{ROOT}/report/tables/{name}.tex", "w").write(  # noqa: E731
        head + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    names = dict(prophet_lstm="Prophet--LSTM", gbt="Boosted trees", persistence="Persistence")
    rows = []
    for key in [f"prophet_lstm-c{b}-p{p}" for p in (15, 60) for b in ("0.025", "0.05", "0.1", "0.25", "0.5", "1.0")] + [
            "gbt-c0.1-p15", "persistence-c0.1-p15"]:
        r, (m, c, p) = out["cold"][key], key.split("-")
        lat = [1000 * r["latency_s"][q] for q in ("median", "p95")]
        cold = [f"{r['cold_s'][q]:.{0 if r['cold_s'][q] >= 20 else 1}f}" for q in ("median", "p95")]
        if r["runs"] == 1:
            cold[1] = "---"
        f = lambda v: f"{v:.0f}" if v >= 100 else f"{v:.1f}"  # noqa: E731
        rows.append(f"{names[m]} & {1000 * float(c[1:]):.0f}m & {p[1:]} & {r['runs']} & {cold[0]} & {cold[1]} & "
                    f"{f(lat[0])} & {f(lat[1])} & {f(r['cpu_ms']['median'])} & {f(r['cpu_ms']['p95'])} & "
                    f"{r['rss_mb']['median']:.0f} \\\\")
    tex("e7_cold", "\\begin{tabular}{@{}lrrrrrrrrrr@{}}\\toprule\n& & Pace & & \\multicolumn{2}{c}{Cold start (s)} & "
        "\\multicolumn{2}{c}{Latency (ms)} & \\multicolumn{2}{c}{CPU (ms)} & RSS \\\\ \\cmidrule(lr){5-6}"
        "\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\nForecaster & CPU & (s) & Starts & med. & p95 & med. & p95 & med. & p95 "
        "& (MB) \\\\ \\midrule\n", rows)
    rows = []
    for c, d, p in (("0.05", "5.0", "15"), ("0.1", "2.65", "15"), ("0.25", "0.95", "15"), ("0.05", "5", "5")):
        for pol in ("abandon", "kill"):
            r = out["miss"][f"{pol}-c{c}-D{d}-P{p}"]
            lead = f"{1000 * float(c):.0f}m & {float(d):g} & {p}" if pol == "abandon" else "& &"
            rows.append(f"{lead} & {pol} & {r['n_deadline']} & {r['n_cold_start'] + r['n_busy']} & {r['fallback_pct']:.0f} & "
                        f"{r['longest_fallback_periods']} & {r['cpu_util_of_limit_pct']:.0f} & {r['throttled_pct']:.0f} \\\\")
    tex("e7_miss", "\\begin{tabular}{@{}rrrlrrrrrr@{}}\\toprule\n& $D$ & $P$ & & Late & No & Fall- & Longest & Quota & Thrott- "
        "\\\\\nCPU & (s) & (s) & Policy & answer & worker & back (\\%) & (periods) & used (\\%) & led (\\%) \\\\ "
        "\\midrule\n", rows)


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    if "--summarize-only" not in sys.argv:
        with ThreadPoolExecutor(5) as ex:
            for f in [ex.submit(lambda s=s: [job() for job in s]) for s in streams()]:
                f.result()
    summarize()
