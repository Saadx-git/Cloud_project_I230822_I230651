"""E6 - Analyses added for the R1 revision (no new measurements; reads results/ only).

(a) Diebold-Mariano tests (HAC / Newey-West variance) for every pair of forecasters in E1, on squared and
    absolute errors (R1 T4).
(b) Forecast staleness: daily RMSE of every forecaster across the chronological test split, relative to
    persistence, with a Spearman trend test (R1 T9).
(c) E5b robustness: block-length sensitivity (15/30/60 min and the Politis-White automatic length) and
    Holm / Benjamini-Hochberg correction over the whole family of paired Theta_U comparisons (R1 T5).
(d) Simulator fidelity: the E3 simulator replayed on the exact E4 slice and parameters, compared with the
    live ready-pod trajectories; the HPA metric lag is calibrated on the HPA runs only and then checked on
    the predictive runs (R1 T1.2, T3).
(e) E3 re-run with the calibrated metric lag: does the ranking (and hybrid = persistence) still hold?

Usage: python experiments/e6_revision_stats.py  -> results/e6_revision.json, report/tables/e6_*.tex,
       figures/fig_e6_staleness.*, figures/fig_e6_fidelity.*
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from pbscale.simulate import Policy, simulate  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, TAB, FIG = f"{ROOT}/results", f"{ROOT}/report/tables", f"{ROOT}/figures"
NBOOT, PEAK = 10000, 10
FC = ["persistence", "moving_avg5", "ar10", "prophet", "prophet_lstm"]
LAB = {"persistence": "Persistence", "moving_avg5": "MA(5)", "ar10": "AR(10)", "prophet": "Prophet",
       "prophet_lstm": "Prophet--LSTM", "hpa": "HPA"}
COL = {"prophet_lstm": "#2a78d6", "hpa": "#eb6834", "prophet": "#1baf7a", "ar10": "#6250d6",
       "persistence": "#eda100", "moving_avg5": "#e87ba4"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "#e4e3df", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans"})


# ------------------------------------------------------------------ (a) Diebold-Mariano
def nw_lrv(d, L):
    """Newey-West (Bartlett) long-run variance of d."""
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (d[k:] @ d[:-k]) / n
    return v


def dm_test(e1, e2, power, L):
    d = np.abs(e1) ** power - np.abs(e2) ** power
    stat = d.mean() / np.sqrt(nw_lrv(d, L) / len(d))
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def diebold_mariano():
    out = {}
    for tr in ("nasa", "fifa"):
        df = pd.read_csv(f"{RES}/e1_forecasts_{tr}.csv.gz").dropna(subset=FC)
        y = df.y.to_numpy(float)
        n = len(y)
        L = int(np.floor(4 * (n / 100) ** (2 / 9)))  # Newey-West rule of thumb
        e = {k: y - df[k].to_numpy(float) for k in FC}
        res = {}
        for i, a in enumerate(FC):
            for b in FC[i + 1:]:
                r = {}
                for loss, pw in (("se", 2), ("ae", 1)):
                    s, p = dm_test(e[a], e[b], pw, L)
                    s60, p60 = dm_test(e[a], e[b], pw, 60)  # robustness: much wider HAC window
                    r[loss] = dict(dm=s, p=p, dm_L60=s60, p_L60=p60)
                res[f"{a}|{b}"] = r
        out[tr] = dict(n=n, nw_lag=L, pairs=res,
                       rmse={k: float(np.sqrt(np.mean(e[k] ** 2))) for k in FC},
                       mae={k: float(np.mean(np.abs(e[k]))) for k in FC},
                       median_ae={k: float(np.median(np.abs(e[k]))) for k in FC})
    return out


# ------------------------------------------------------------------ (b) staleness
def staleness():
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=False)
    for ax, tr in zip(axes, ("nasa", "fifa")):
        df = pd.read_csv(f"{RES}/e1_forecasts_{tr}.csv.gz", parse_dates=["ds"]).dropna(subset=FC)
        df["day"] = (df.ds - df.ds.min()).dt.days
        rows = []
        for d, g in df.groupby("day"):
            if len(g) < 720:  # skip partial days / outages
                continue
            y = g.y.to_numpy(float)
            rows.append({"day": int(d), **{k: float(np.sqrt(np.mean((y - g[k].to_numpy(float)) ** 2))) for k in FC}})
        t = pd.DataFrame(rows)
        res = {}
        for k in ("ar10", "prophet_lstm", "moving_avg5"):
            rel = t[k] / t.persistence
            rho, p = stats.spearmanr(t.day, rel)
            half = len(t) // 2
            res[k] = dict(rel_first_half=float(rel[:half].mean()), rel_second_half=float(rel[half:].mean()),
                          spearman_rho=float(rho), p=float(p), rel_min=float(rel.min()), rel_max=float(rel.max()))
            ax.plot(t.day + 1, rel, marker="o", ms=2.5, lw=1.1, color=COL[k], label=LAB[k].replace("--", "-"))
        ax.axhline(1, color="#52514e", lw=0.8, ls="--")
        ax.set_title(f"{'NASA-HTTP' if tr == 'nasa' else 'WorldCup98'} test split", fontsize=9)
        ax.set_xlabel("day since end of training")
        ax.set_ylabel("daily RMSE / persistence")
        out[tr] = dict(days=len(t), per_model=res, daily=t.to_dict(orient="list"))
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_e6_staleness.pdf")
    fig.savefig(f"{FIG}/fig_e6_staleness.png", dpi=200)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ (c) bootstrap robustness
def per_minute_u(y, ready):
    cap = y.max() / (PEAK * 0.7) * 0.7
    return 100 * np.maximum(y - ready * cap, 0) / np.maximum(y, 1.0)


def boot(d, B, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    k = int(np.ceil(n / B))
    starts = rng.integers(0, n - B + 1, size=(NBOOT, k))
    idx = (starts[:, :, None] + np.arange(B)[None, None, :]).reshape(NBOOT, -1)[:, :n]
    m = d[idx].mean(axis=1)
    p = min(1.0, 2 * min(np.mean(m <= 0), np.mean(m >= 0)))
    return dict(diff=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)),
                p=float(max(p, 1 / NBOOT)))


def politis_white(x):
    """Politis & White (2004) automatic block length for the circular/moving block bootstrap,
    with the correction of Patton, Politis & White (2009)."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if np.allclose(x, 0):
        return 1
    kn = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    mmax = int(np.ceil(np.sqrt(n))) + kn
    bmax = int(np.ceil(min(3 * np.sqrt(n), n / 3)))
    c = 2.0
    acv = np.array([x[: n - k] @ x[k:] / n for k in range(mmax + 1)])
    rho = acv[1:] / acv[0]
    thr = c * np.sqrt(np.log10(n) / n)
    mhat = mmax
    for m in range(1, mmax - kn + 1):
        if np.all(np.abs(rho[m - 1: m - 1 + kn]) < thr):
            mhat = m
            break
    M = min(2 * mhat, mmax)
    k = np.arange(-M, M + 1)
    lam = np.where(np.abs(k / M) <= 0.5, 1.0, np.where(np.abs(k / M) <= 1, 2 * (1 - np.abs(k / M)), 0.0))
    a = acv[np.abs(k)]
    G = np.sum(lam * np.abs(k) * a)
    g0 = np.sum(lam * a)
    D = 4 / 3 * g0 ** 2
    if D <= 0:
        return 1
    b = (2 * G ** 2 / D) ** (1 / 3) * n ** (1 / 3)
    return int(np.clip(np.ceil(b), 1, bmax))


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bh(p):
    p = np.asarray(p)
    n = len(p)
    o = np.argsort(p)[::-1]
    adj = np.empty_like(p)
    run = 1.0
    for r, i in enumerate(o):
        run = min(run, p[i] * n / (n - r))
        adj[i] = run
    return adj


def bootstrap_robustness():
    fam = []
    for sc in ("steady", "diurnal", "ramp", "bursty"):
        ts = pd.read_csv(f"{RES}/e3_timeseries_{sc}.csv.gz")
        y = ts.y.to_numpy(float)
        u = {k: per_minute_u(y, ts[k].to_numpy(float)) for k in ["hpa", "persistence", "ar10", "prophet", "prophet_lstm"]}
        for k in ["persistence", "ar10", "prophet", "prophet_lstm"]:
            for ref in ("hpa", "persistence"):
                if k == ref:
                    continue
                d = u[k] - u[ref]
                bpw = politis_white(d)
                r = dict(scenario=sc, scaler=k, ref=ref, n=len(d), b_pw=bpw)
                for B in (15, 30, 60, bpw):
                    r[f"B{B}" if B != bpw else "Bpw"] = boot(d, B)
                fam.append(r)
    for key in ("B15", "B30", "B60", "Bpw"):
        ps = [r[key]["p"] for r in fam]
        for r, ph, pb in zip(fam, holm(ps), bh(ps)):
            r[key]["p_holm"], r[key]["p_bh"] = float(ph), float(pb)
    return fam


# ------------------------------------------------------------------ (d) simulator fidelity
def fidelity():
    live = json.load(open(f"{RES}/e4_live.json"))
    cfg = json.load(open(f"{RES}/e4/bursty-hpa/config.json"))
    sl = pd.read_csv(f"{RES}/e4/slice_bursty.csv", parse_dates=["ds"])
    y = sl.y.to_numpy(float) * cfg["scale"]  # live req/s
    n = len(y)
    e3 = pd.read_csv(f"{RES}/e3_timeseries_bursty.csv.gz", parse_dates=["ds"])
    e3 = e3.set_index("ds").loc[sl.ds]
    fc = {"persistence": np.r_[y[0], y[:-1]],
          "prophet_lstm": e3.fc_prophet_lstm.to_numpy(float) * cfg["scale"]}
    groups = {"hpa": "bursty-hpa", "persistence": "bursty-persistence-100m", "prophet_lstm": "bursty-prophet_lstm-100m"}
    lv = {}
    for k, g in groups.items():
        runs = [r for r in live if re.fullmatch(fr"{g}(-s\d)?", r["run"])]
        lv[k] = dict(ready=np.array([r["series"]["ready"] for r in runs]),
                     ThU=np.array([r["metrics"]["Theta_U"] for r in runs]),
                     fc=[np.array([np.nan if v is None else v for v in r["series"].get("forecast_rps", [None] * n)],
                                  float) for r in runs])

    def sim(kind, lag, startup, k=1.0, tol=True, f=None):
        # k: true pod capacity / calibrated C. The HPA's CPU signal sees the true per-request CPU cost;
        # the request-rate scalers and the metrics use the calibrated C, as in the live runs.
        pol = Policy(capacity=cfg["capacity"] * (k if kind == "hpa" else 1.0), startup_steps=startup,
                     obs_lag=lag, max_pods=20, pred_tolerance=tol)  # live KEDA: HPA tolerance on the metric
        r = simulate(y, pol, kind, forecast=fc.get(kind) if f is None else f, init_pods=cfg["n0"])
        rd = r["ready"].astype(float)
        return rd, float(np.mean(100 * np.maximum(y - rd * 0.7 * cfg["capacity"], 0) / np.maximum(y, 1)))

    grid = {}
    for k in np.round(np.arange(1.0, 1.81, 0.05), 2):
        for lag in (0, 1, 2):
            for st in (0, 1):
                ready, thu = sim("hpa", lag, st, k)
                grid[f"k={k}|lag={lag}|startup={st}"] = dict(
                    rmse_pods=float(np.sqrt(np.mean((ready - lv["hpa"]["ready"].mean(0)) ** 2))), ThU=thu)
    best = min(grid, key=lambda q: grid[q]["rmse_pods"])
    kb, lag_b, st_b = (float(v.split("=")[1]) for v in best.split("|"))
    lag_b, st_b = int(lag_b), int(st_b)
    # per-seed capacity ratio that reproduces each live HPA run (lag/startup fixed at the calibrated values)
    per_seed_k = []
    for a in lv["hpa"]["ready"]:
        ks = np.round(np.arange(1.0, 1.81, 0.01), 2)
        per_seed_k.append(float(ks[np.argmin([np.sqrt(np.mean((sim("hpa", lag_b, st_b, q)[0] - a) ** 2)) for q in ks])]))
    out = dict(grid_hpa=grid, calibrated=dict(k=kb, obs_lag=lag_b, startup=st_b, per_seed_k=per_seed_k),
               per_scaler={})
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    for ax, k in zip(axes, ["hpa", "persistence", "prophet_lstm"]):
        r0, t0 = sim(k, 0, 0)  # nominal capacity, noise-free trace signal, offline forecasts: nothing taken from E4
        lm = lv[k]["ready"].mean(0)
        if k == "hpa":  # CPU signal not logged live: calibrated capacity ratio, compared with the seed mean
            r1, t1 = sim(k, lag_b, st_b, kb)
            rm_cal = float(np.sqrt(np.mean((r1 - lm) ** 2)))
        else:  # replay each live run's own published forecasts through the simulator, compare seed by seed
            reps = [sim(k, 0, st_b, f=f) for f in lv[k]["fc"]]
            r1, t1 = np.mean([a for a, _ in reps], axis=0), float(np.mean([b for _, b in reps]))
            rm_cal = float(np.mean([np.sqrt(np.mean((a - live_a) ** 2)) for (a, _), live_a in zip(reps, lv[k]["ready"])]))
        out["per_scaler"][k] = dict(
            live_ThU_mean=float(lv[k]["ThU"].mean()), live_ThU_sd=float(lv[k]["ThU"].std(ddof=1)),
            sim_E3_ThU=t0, sim_calibrated_ThU=t1,
            rmse_pods_E3=float(np.sqrt(np.mean((r0 - lm) ** 2))),
            rmse_pods_calibrated=rm_cal,
            rmse_pods_between_live_seeds=float(np.mean([np.sqrt(np.mean((a - lm) ** 2)) for a in lv[k]["ready"]])))
        x = np.arange(n)
        ax.plot(x, np.ceil(y / (0.7 * cfg["capacity"])), color="#bdbcb8", lw=1.0, label="needed")
        for a in lv[k]["ready"]:
            ax.plot(x, a, color=COL[k], lw=0.7, alpha=0.45)
        ax.plot(x, r0, color="#0b0b0b", lw=0.9, ls=":", label="sim, nominal C")
        ax.plot(x, r1, color="#0b0b0b", lw=0.9, ls="--", label="sim, calibrated / replayed")
        ax.set_title(f"{LAB[k].replace('--', '-')}: live (3 seeds) vs sim", fontsize=8.5)
        ax.set_xlabel("trace minute")
    axes[0].set_ylabel("ready pods")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_e6_fidelity.pdf")
    fig.savefig(f"{FIG}/fig_e6_fidelity.png", dpi=200)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ (e) E3 with calibrated lag
def e3_calibrated(lag, startup, tol=True):
    out = {}
    for sc in ("steady", "diurnal", "ramp", "bursty"):
        ts = pd.read_csv(f"{RES}/e3_timeseries_{sc}.csv.gz")
        y = ts.y.to_numpy(float)
        C = y.max() / (PEAK * 0.7)
        pol = Policy(capacity=C, obs_lag=lag, startup_steps=startup)
        rd = {"hpa": simulate(y, pol, "hpa")["ready"]}
        pol_p = Policy(capacity=C, startup_steps=startup, pred_tolerance=tol)
        for k in ["persistence", "ar10", "prophet_lstm"]:
            rd[k] = simulate(y, pol_p, "predictive", forecast=ts[f"fc_{k}"].to_numpy(float))["ready"]
        u = {k: per_minute_u(y, v.astype(float)) for k, v in rd.items()}
        out[sc] = dict(ThU={k: float(v.mean()) for k, v in u.items()},
                       pods={k: int(v.sum()) for k, v in rd.items()},
                       T_U={k: float(np.mean(per_minute_u(y, v.astype(float)) > 0) * 100) for k, v in rd.items()},
                       same_pods_hybrid_pers=float(100 * np.mean(rd["prophet_lstm"] == rd["persistence"])),
                       same_pods_hpa_pers=float(100 * np.mean(rd["hpa"] == rd["persistence"])),
                       hybrid_vs_hpa=boot(u["prophet_lstm"] - u["hpa"], 30),
                       hybrid_vs_persistence=boot(u["prophet_lstm"] - u["persistence"], 30),
                       persistence_vs_hpa=boot(u["persistence"] - u["hpa"], 30))
    return out


# ------------------------------------------------------------------ (f) live paired intervals
def live_paired():
    """Paired (same load-generator seed) differences of the live runs with a t-based 95 % CI (n = 3 seeds)."""
    live = {r["run"]: r for r in json.load(open(f"{RES}/e4_live.json"))}
    cfgs = ["bursty-hpa", "bursty-persistence-100m", "bursty-prophet_lstm-100m", "bursty-prophet_lstm-500m",
            "bursty-prophet-500m"]
    get = lambda c, s: live.get(c if s == 1 else f"{c}-s{s}")  # noqa: E731
    out = {}
    for a, b in [("bursty-persistence-100m", "bursty-hpa"), ("bursty-prophet_lstm-100m", "bursty-hpa"),
                 ("bursty-prophet_lstm-100m", "bursty-persistence-100m"),
                 ("bursty-prophet_lstm-500m", "bursty-persistence-100m"), ("bursty-prophet-500m", "bursty-hpa")]:
        for m in ("Theta_U", "slo_violation_pct", "pod_minutes"):
            d = np.array([get(a, s)["metrics"][m] - get(b, s)["metrics"][m] for s in (1, 2, 3)
                          if get(a, s) and get(b, s)])
            if len(d) < 2:
                continue
            h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            out[f"{a}|{b}|{m}"] = dict(n=len(d), diffs=d.tolist(), mean=float(d.mean()), lo=float(d.mean() - h),
                                       hi=float(d.mean() + h))
    out["_configs"] = {c: sorted(s for s in (1, 2, 3) if get(c, s)) for c in cfgs}
    return out


# ------------------------------------------------------------------ tables
def ci(b, nd=2):
    return f"{b['diff']:+.{nd}f} [{b['lo']:+.{nd}f}, {b['hi']:+.{nd}f}]"


def tables(st):
    os.makedirs(TAB, exist_ok=True)
    # DM table: key pairs
    pairs = [("ar10", "persistence"), ("prophet_lstm", "persistence"), ("prophet_lstm", "ar10"),
             ("moving_avg5", "persistence"), ("prophet", "persistence")]
    L = [r"\begin{tabular}{@{}llrrrr@{}}\toprule",
         r"Trace & Pair (A vs.\ B) & DM (SE) & $p$ & DM (AE) & $p$ \\ \midrule"]
    for tr in ("nasa", "fifa"):
        first = True
        for a, b in pairs:
            key = f"{a}|{b}" if f"{a}|{b}" in st["dm"][tr]["pairs"] else f"{b}|{a}"
            r = st["dm"][tr]["pairs"][key]
            sgn = 1 if key == f"{a}|{b}" else -1
            fp = lambda p: "$<$0.001" if p < 1e-3 else f"{p:.3f}"  # noqa: E731
            L.append(f"{'NASA' if tr == 'nasa' and first else ('FIFA' if first else '')} & {LAB[a]} vs.\\ {LAB[b]} & "
                     f"{sgn * r['se']['dm']:+.2f} & {fp(r['se']['p'])} & {sgn * r['ae']['dm']:+.2f} & {fp(r['ae']['p'])} \\\\")
            first = False
        if tr == "nasa":
            L.append(r"\midrule")
    L.append(r"\bottomrule\end{tabular}")
    open(f"{TAB}/e6_dm.tex", "w").write("\n".join(L) + "\n")
    # bootstrap robustness: hybrid & ar10 rows
    L = [r"\begin{tabular}{@{}lllllll@{}}\toprule",
         r"Scenario & Comparison & $\ell_{PW}$ & $\ell{=}15$ & $\ell{=}30$ & $\ell{=}60$ & $p_{\text{Holm}}$ ($\ell{=}30$) \\ \midrule"]
    for r in st["boot"]:
        if r["scaler"] not in ("prophet_lstm", "ar10") or r["ref"] != "persistence":  # HPA == persistence
            continue
        fp = lambda p: "$<$0.001" if p < 1e-3 else f"{p:.3f}"  # noqa: E731
        L.append(f"{r['scenario']} & {LAB[r['scaler']]} vs.\\ {LAB[r['ref']]} & {r['b_pw']} & "
                 f"{ci(r['B15'])} & {ci(r['B30'])} & {ci(r['B60'])} & {fp(r['B30']['p_holm'])} \\\\")
    L.append(r"\bottomrule\end{tabular}")
    open(f"{TAB}/e6_boot_robust.tex", "w").write("\n".join(L) + "\n")
    # fidelity
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
         r"Scaler & live $\Theta_U$ & sim $\Theta_U$ (nom.) & sim $\Theta_U$ (cal.) & RMSE$_{pods}$ (nom.) & RMSE$_{pods}$ (cal.) & RMSE$_{pods}$ seed-to-seed \\ \midrule"]
    for k, r in st["fidelity"]["per_scaler"].items():
        L.append(f"{LAB[k]} & {r['live_ThU_mean']:.2f} $\\pm$ {r['live_ThU_sd']:.2f} & {r['sim_E3_ThU']:.2f} & "
                 f"{r['sim_calibrated_ThU']:.2f} & {r['rmse_pods_E3']:.2f} & {r['rmse_pods_calibrated']:.2f} & "
                 f"{r['rmse_pods_between_live_seeds']:.2f} \\\\")
    L.append(r"\bottomrule\end{tabular}")
    open(f"{TAB}/e6_fidelity.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    st = dict(dm=diebold_mariano(), staleness=staleness(), boot=bootstrap_robustness(), fidelity=fidelity())
    # E3 robustness: one step of metric lag for the HPA, one step of pod start-up for every scaler, and the
    # HPA tolerance applied to the forecast metric as KEDA does live
    st["e3_symmetric"] = e3_calibrated(0, 0)          # same tolerance for every scaler, otherwise as E3
    st["e3_calibrated"] = e3_calibrated(1, 1)
    st["live_paired"] = live_paired()
    json.dump(st, open(f"{RES}/e6_revision.json", "w"), indent=1)
    tables(st)
    for tr, d in st["dm"].items():
        print(tr, "NW lag", d["nw_lag"], "MAE", {k: round(v, 2) for k, v in d["mae"].items()},
              "medAE", {k: round(v, 2) for k, v in d["median_ae"].items()})
        for p, r in d["pairs"].items():
            print(f"  {p:28s} SE dm={r['se']['dm']:+7.2f} p={r['se']['p']:.4f} (L60 p={r['se']['p_L60']:.4f})  "
                  f"AE dm={r['ae']['dm']:+7.2f} p={r['ae']['p']:.4f}")
    for tr, d in st["staleness"].items():
        print(tr, d["days"], "days", json.dumps(d["per_model"]))
    for r in st["boot"]:
        print(f"{r['scenario']:8s} {r['scaler']:13s} vs {r['ref']:12s} bPW={r['b_pw']:4d} "
              + " ".join(f"{k}:{ci(r[k])} pH={r[k]['p_holm']:.4f}" for k in ("B15", "B30", "B60", "Bpw")))
    print(json.dumps(st["fidelity"]["calibrated"]), json.dumps(st["fidelity"]["per_scaler"], indent=1))
    for k, v in st["live_paired"].items():
        print("LIVE", k, v if k.startswith("_") else f"{v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] n={v['n']}")
    for sc, r in st["e3_symmetric"].items():
        print("SYM", sc, {k: round(v, 2) for k, v in r["ThU"].items()}, r["pods"], "same hyb/pers", round(r["same_pods_hybrid_pers"], 1),
              "same hpa/pers", round(r["same_pods_hpa_pers"], 1), "hyb-hpa", ci(r["hybrid_vs_hpa"]),
              "hyb-pers", ci(r["hybrid_vs_persistence"]), "pers-hpa", ci(r["persistence_vs_hpa"]))
    for sc, r in st["e3_calibrated"].items():
        print(sc, {k: round(v, 2) for k, v in r["ThU"].items()}, "hyb-hpa", ci(r["hybrid_vs_hpa"]),
              "hyb-pers", ci(r["hybrid_vs_persistence"]), "pers-hpa", ci(r["persistence_vs_hpa"]))
