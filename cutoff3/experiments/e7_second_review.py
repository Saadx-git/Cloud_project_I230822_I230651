"""E7 - Analyses added for the second review (Reviews/R1.pdf): T2, T5, T7 and S2.

  horizon : the E6 horizon/start-up comparison with every E1 baseline plus two new forecasters, and with all
            provisioning metrics and bootstrap intervals for every forecaster (T5, S2)
              ets   damped-trend exponential smoothing, ETS(A,Ad,N), parameters fitted on the training split
              gbt   compact learned model: gradient-boosted trees (scikit-learn HistGradientBoosting) on the last
                    10 minutes, one model per horizon.  Inputs and target are divided by the mean of those 10
                    minutes, because trees cannot extrapolate to the test split's larger request rates.
            Design and hyper-parameters were fixed before the test split was scored.
  refit   : WorldCup98, whole test split (26 days): hybrid never re-fitted vs re-fitted every 7 days / every day,
            on the last 7 days or on all history (T7).  A re-fit = new Prophet + one warm-started LSTM epoch.
  live    : pod start-up time in all live runs (T3), and the capacity that each logged run really had, with its
            provisioning metrics rescored against that capacity (T1); simulator vs. these runs, nothing fitted (T8)
  calibrated : the runs with a fixed clock and a capacity measured before each run; paired differences (T1) and the
            end-to-end simulator check on WorldCup98 and NASA (T8)
  tost    : two one-sided equivalence tests for the live (E4) and simulated (E3) comparisons (T2)
  delay   : round-2 review C3: replays the forecasts published in the fixed-clock 4x runs with a one-sync actuation delay
  tables  : also writes the compact E3 and horizon tables (report/tables/e7_sim_compact.tex, e7_horizon_compact.tex)

Usage: python experiments/e7_second_review.py [horizon] [refit] [live] [calibrated] [realtime] [misspolicy] [tost] [delay] | tables   -> results/e7_<part>.json
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402
from scipy import stats  # noqa: E402

from pbscale import data, forecasters as F  # noqa: E402
from pbscale.simulate import Policy, simulate  # noqa: E402
from e6_horizon import H, SEED, Trace  # noqa: E402
from e6_revision_stats import boot, dm_test, holm, per_minute_u  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{ROOT}/results"
P = 10  # lags of the AR and GBT models


# ------------------------------------------------------------------ new forecasters
class ETS:
    """Damped-trend exponential smoothing; only the five parameters are learned (training split)."""

    def fit(self, y):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        r = ETSModel(y, error="add", trend="add", damped_trend=True).fit(disp=False, maxiter=200)
        self.par = dict(zip(r.model.param_names, map(float, r.params)))
        return self

    def all_h(self, y):
        """out[h][i]: forecast of y[i+h] from y[0..i]."""
        a, b, phi = (self.par[k] for k in ("smoothing_level", "smoothing_trend", "damping_trend"))
        lev, tr = np.empty(len(y)), np.empty(len(y))
        l, t = y[0], 0.0
        for i, v in enumerate(y):  # statsmodels' error-correction form: smoothing_trend is beta = alpha * beta*
            e = v - (l + phi * t)
            l, t = l + phi * t + a * e, phi * t + b * e
            lev[i], tr[i] = l, t
        return {h: lev + tr * sum(phi ** k for k in range(1, h + 1)) for h in range(1, H + 1)}


class GBT:
    def _x(self, y):
        W = sliding_window_view(y, P)                     # row j: y[j..j+P-1], origin j+P-1
        m = W.mean(axis=1) + 1.0
        return W / m[:, None], m

    def fit(self, y):
        from sklearn.ensemble import HistGradientBoostingRegressor
        X, m = self._x(y)
        self.m = {}
        for h in range(1, H + 1):
            self.m[h] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, early_stopping=True,
                                                      random_state=SEED)
            # weight m^2: squared error in requests/min, the loss of every other model here
            self.m[h].fit(X[:-h], y[P - 1 + h:] / m[:-h], sample_weight=(m[:-h] / m.mean()) ** 2)
        return self

    def all_h(self, y):
        X, m = self._x(y)
        out = {}
        for h in range(1, H + 1):
            out[h] = np.full(len(y), np.nan)
            out[h][P - 1:] = self.m[h].predict(X) * m
        return out


class Forecasts:
    """All forecasters of one trace; get(df)[name][h][i] = forecast of y[i+h] made at row i."""

    def __init__(self, tr):
        train, _ = data.split(data.load_trace(tr))
        y = train.y.to_numpy(float)
        self.T = Trace(tr)
        self.T.fit(train)
        t0 = time.time()
        self.ets = ETS().fit(y)
        t1 = time.time()
        self.gbt = GBT().fit(y)
        self.fit_s = dict(ets=t1 - t0, gbt=time.time() - t1)
        pickle.dump(self.gbt.m[1], open(f"{ROOT}/models/{tr}-gbt_h1.pkl", "wb"))
        print(tr, "ets", self.ets.par, "fit_s", self.fit_s, flush=True)

    def get(self, df, lookup):
        y = df.y.to_numpy(float)
        o = self.T.forecasts(df)
        o = {k: v for k, v in o.items() if not k.startswith("hybrid_tuned") or k == f"hybrid_tuned_L{self.T.best_L}"}
        o["hybrid_tuned"] = o.pop(f"hybrid_tuned_L{self.T.best_L}")
        ma = pd.Series(y).rolling(5).mean().to_numpy()
        o["moving_avg5"] = {h: ma for h in range(1, H + 1)}
        # seasonal naive looks the value up by timestamp (the traces have gaps)
        o["seasonal_naive"] = {h: lookup.reindex(df.ds + pd.Timedelta(minutes=h - 1440)).to_numpy() for h in range(1, H + 1)}
        yh = self.T.prophet._yhat(df.ds)
        o["prophet"] = {h: np.r_[yh[h:], [np.nan] * h] for h in range(1, H + 1)}
        o["ets"], o["gbt"] = self.ets.all_h(y), self.gbt.all_h(y)
        return o


ORDER = ["persistence", "moving_avg5", "seasonal_naive", "ets", "ar10_direct", "gbt", "prophet", "hybrid_released",
         "hybrid_tuned"]


def horizon():
    st = dict(accuracy={}, scaling={}, ets={}, fit_s={})
    Fs = {}
    for tr in ("nasa", "fifa"):
        Fs[tr] = f = Forecasts(tr)
        st["ets"][tr], st["fit_s"][tr] = f.ets.par, f.fit_s
        df = data.load_trace(tr)
        n_tr = len(data.split(df)[0])
        Fc, y = f.get(df, df.set_index("ds").y), df.y.to_numpy(float)
        st["accuracy"][tr] = {}
        for h in range(1, H + 1):
            tgt = np.r_[y[h:], [np.nan] * h]
            ok = (np.arange(len(y)) >= n_tr) & np.isfinite(tgt)
            for k in ORDER:
                ok &= np.isfinite(Fc[k][h])
            e = {k: tgt[ok] - Fc[k][h][ok] for k in ORDER}
            lag = max(int(np.floor(4 * (ok.sum() / 100) ** (2 / 9))), h - 1)
            rp = np.sqrt(np.mean(e["persistence"] ** 2))
            st["accuracy"][tr][h] = dict(n=int(ok.sum()), **{k: dict(
                RMSE=float(np.sqrt(np.mean(v ** 2))), MAE=float(np.mean(np.abs(v))),
                rel=float(np.sqrt(np.mean(v ** 2)) / rp),
                dm_vs_persistence=None if k == "persistence" else dm_test(v, e["persistence"], 2, lag),
                dm_vs_hybrid=None if k == "hybrid_released" else dm_test(v, e["hybrid_released"], 2, lag),
            ) for k, v in e.items()})
            print(tr, "h", h, {k: round(st["accuracy"][tr][h][k]["rel"], 3) for k in ORDER}, flush=True)
    for key, sc in data.SCENARIOS.items():
        scf = data.scenario_frame(key)
        full = pd.concat([data.history_before(key, 1500), scf], ignore_index=True)
        k0 = len(full) - len(scf)
        raw = data.load_trace(sc.trace).set_index("ds").y
        Fc, y = Fs[sc.trace].get(full, raw), full.y.to_numpy(float)[k0:]
        st["scaling"][key] = {}
        for h in (1, 3, 5):
            pol = Policy(capacity=y.max() / (10 * 0.7), startup_steps=h - 1)
            sims = {"hpa": simulate(y, pol, "hpa")}
            sims["oracle"] = simulate(y, pol, "predictive", forecast=np.r_[np.nan, np.r_[y[h:], [np.nan] * h][:-1]])
            for k in ORDER:
                sims[k] = simulate(y, pol, "predictive", forecast=np.r_[np.nan, Fc[k][h][k0:][:-1]])
            cap = pol.capacity * 0.7
            over = {k: 100 * np.maximum(s["ready"] * cap - y, 0) / np.maximum(y, 1) for k, s in sims.items()}
            und = {k: per_minute_u(y, s["ready"].astype(float)) for k, s in sims.items()}
            st["scaling"][key][h] = {k: dict(
                **{m: s["metrics"][m] for m in ("Theta_U", "Theta_O", "T_U", "T_O", "mean_pods", "pod_steps")},
                dU=boot(und[k] - und["persistence"], 30),
                dT=boot(100.0 * ((und[k] > 0).astype(float) - (und["persistence"] > 0)), 30), dO=boot(over[k] - over["persistence"], 30),
                dpods=boot((s["ready"] - sims["persistence"]["ready"]).astype(float), 30)) for k, s in sims.items()}
            r = st["scaling"][key][h]
            print(key, h, {k: (round(v["Theta_U"], 2), round(v["mean_pods"], 2)) for k, v in r.items()}, flush=True)
    return st


# ------------------------------------------------------------------ periodic re-fitting (T7)
def refit():
    import tensorflow as tf
    df = data.load_trace("fifa")
    train, test = data.split(df)
    n_tr, y = len(train), df.y.to_numpy(float)
    t0, t_end = test.ds.iloc[0], test.ds.iloc[-1]
    hs = (1, 5)

    def forecasts(model, i0, i1):
        """h-step forecasts made at origins i0..i1-1 with one fitted model (LSTM applied recursively)."""
        ds = df.ds.iloc[i0:i1]
        rec = model._s(y[i0:i1] - model._yhat(ds))
        out = {}
        for h in range(1, max(hs) + 1):
            rec = model.lstm.predict(rec.reshape(-1, 1, 1), verbose=0, batch_size=8192)[:, 0]
            if h in hs:
                out[h] = model._yhat(ds + pd.Timedelta(minutes=h)) + model._inv(rec)
        return out

    def run(every, window):
        tf.keras.utils.set_random_seed(SEED)
        m = F.build("prophet_lstm", "fifa", fast=True)
        fc = {h: np.full(len(df), np.nan) for h in hs}
        cost, t = [], t0
        while t <= t_end:
            if every and t > t0:
                c0, w0 = time.process_time(), time.time()
                win = df[(df.ds < t) & (df.ds >= (t - pd.Timedelta(days=window) if window else df.ds.iloc[0]))]
                p = F.ProphetOnly("fifa", fast=True).fit(win)
                m.m = p.m
                s = m._s(win.y.to_numpy(float) - m._yhat(win.ds))  # scaler limits stay those of the trained LSTM
                m.lstm.fit(s[:-1].reshape(-1, 1, 1), s[1:], epochs=1, batch_size=16, verbose=0)
                cost.append(dict(cpu_s=time.process_time() - c0, wall_s=time.time() - w0, rows=len(win)))
            t_next = t + pd.Timedelta(days=every) if every else t_end + pd.Timedelta(minutes=1)
            i0, i1 = np.searchsorted(df.ds, t), np.searchsorted(df.ds, min(t_next, t_end + pd.Timedelta(minutes=1)))
            if i1 > i0:
                for h, v in forecasts(m, i0, i1).items():
                    fc[h][i0:i1] = v
            t = t_next
        return fc, cost

    runs = {"never": (0, 0), "7d, last 7 days": (7, 7), "1d, last 7 days": (1, 7),
            "7d, all history": (7, 0), "1d, all history": (1, 0)}
    ar = F.build("ar10", "fifa")
    Y, day = y[n_tr:], ((test.ds - t0) // pd.Timedelta(days=1)).to_numpy()
    days = [d for d in np.unique(day) if (day == d).sum() >= 720]  # partial days are skipped, as in E6
    st = dict(n=len(Y), days=len(days), runs={})
    ThU, errs = {}, {}

    def ci(d):  # days are resampled
        m = np.random.default_rng(0).choice(d, (10000, len(d))).mean(axis=1)
        return dict(diff=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)))

    def score(name, fc, cost=()):
        r = dict(refits=len(cost), cpu_s_per_refit=float(np.mean([c["cpu_s"] for c in cost])) if cost else 0.0,
                 rows_per_refit=float(np.mean([c["rows"] for c in cost])) if cost else 0.0)
        for h, v in fc.items():
            f = v[n_tr:]
            errs[name, h] = e = np.r_[Y[h:], [np.nan] * h] - f
            ep = errs["persistence", h]
            rmse = lambda x, g: np.sqrt(np.nanmean(x[np.isin(day, g)] ** 2))  # noqa: E731
            rel = lambda g: float(rmse(e, g) / rmse(ep, g))  # noqa: E731
            mets = []
            for d in days:  # every day is one scenario under the E3 rule: its own peak needs 10 pods
                i = day == d
                pol = Policy(capacity=Y[i].max() / (10 * 0.7), startup_steps=h - 1)
                mets.append(simulate(Y[i], pol, "predictive", forecast=np.r_[np.nan, f[i][:-1]])["metrics"])
            M = pd.DataFrame(mets)
            ThU[name, h] = M.Theta_U.to_numpy()
            half = len(days) // 2
            r[f"h{h}"] = dict(rel_rmse=rel(days), rel_first_half=rel(days[:half]), rel_second_half=rel(days[half:]),
                              median_daily_rel=float(np.median([rel([d]) for d in days])),
                              **{m: float(M[m].mean()) for m in ("Theta_U", "Theta_O", "T_U", "mean_pods")},
                              dU_vs_persistence=ci(ThU[name, h] - ThU["persistence", h]),
                              dU_vs_persistence_second_half=ci((ThU[name, h] - ThU["persistence", h])[half:]))
            if ("never", h) in ThU:
                r[f"h{h}"]["dU_vs_never"] = ci(ThU[name, h] - ThU["never", h])
        st["runs"][name] = r
        print(name, json.dumps(r), flush=True)
        json.dump(st, open(f"{RES}/e7_refit.json", "w"), indent=1, default=str)

    score("persistence", {h: y.copy() for h in hs})
    a = np.full(len(y), np.nan)
    a[:-1] = ar.offline_series(df)[1:]
    score("ar10", {1: a})
    for name, (every, window) in runs.items():
        score(name, *run(every, window))
    return st


# ------------------------------------------------------------------ equivalence tests (T2)
def tost():
    """Paired TOST: the smallest margin (pp) at which equivalence holds at the 5 % level is max|90 % CI|."""
    runs = pd.DataFrame(json.load(open(f"{RES}/e5_statistics.json"))["e4"]["runs"])
    out = dict(live={}, sim={})
    for a, b in (("bursty-prophet_lstm-100m", "bursty-persistence-100m"),
                 ("bursty-prophet_lstm-500m", "bursty-persistence-100m")):
        for m in ("Theta_U", "slo", "pod_minutes"):
            A, B = (runs[runs.config == c].set_index("seed")[m] for c in (a, b))
            d = (A - B).dropna().to_numpy(float)
            if m == "pod_minutes":
                d = 100 * d / B.mean()  # per cent of the persistence scaler's pod-minutes
            n, se = len(d), d.std(ddof=1) / np.sqrt(len(d))
            q = stats.t.ppf(0.95, n - 1) * se
            p = {str(M): float(max(stats.t.sf((d.mean() + M) / se, n - 1), stats.t.sf((M - d.mean()) / se, n - 1)))
                 for M in (0.5, 1.0, 2.0)}
            need = next((k for k in range(2, 200) if stats.t.ppf(0.95, k - 1) * d.std(ddof=1) / np.sqrt(k)
                         + abs(d.mean()) < 0.5), None)
            out["live"][f"{a} - {b} | {m}"] = dict(n=n, diff=float(d.mean()), ci90=[float(d.mean() - q), float(d.mean() + q)],
                                                   smallest_margin=float(abs(d.mean()) + q), p_tost=p,
                                                   n_for_margin_0_5=need)
    for key in data.SCENARIOS:
        ts = pd.read_csv(f"{RES}/e3_timeseries_{key}.csv.gz")
        u = {k: per_minute_u(ts.y.to_numpy(float), ts[k].to_numpy(float)) for k in ("prophet_lstm", "ar10", "persistence")}
        for k in ("prophet_lstm", "ar10"):
            d = u[k] - u["persistence"]
            rng = np.random.default_rng(0)
            n, B = len(d), 30
            idx = (rng.integers(0, n - B + 1, (10000, int(np.ceil(n / B))))[:, :, None] + np.arange(B)).reshape(10000, -1)[:, :n]
            lo, hi = np.percentile(d[idx].mean(axis=1), [5, 95])
            out["sim"][f"{key} | {k} - persistence"] = dict(diff=float(d.mean()), ci90=[float(lo), float(hi)],
                                                            smallest_margin=float(max(abs(lo), abs(hi))))
    # E1, FIFA: mean absolute error of AR(10) vs persistence, as a percentage of persistence's MAE
    e1 = pd.read_csv(f"{RES}/e1_forecasts_fifa.csv.gz")
    d = ((e1.y - e1.ar10).abs() - (e1.y - e1.persistence).abs()).dropna().to_numpy()
    dm, _ = dm_test((e1.y - e1.ar10).to_numpy(), (e1.y - e1.persistence).to_numpy(), 1, 14)
    mae, se = float((e1.y - e1.persistence).abs().mean()), float(d.mean() / dm)
    lo, hi = (100 * (d.mean() + q * stats.norm.ppf(0.95) * se) / mae for q in (-1, 1))
    out["accuracy"] = {"fifa | ar10 - persistence | MAE, per cent of persistence": dict(
        diff=100 * float(d.mean()) / mae, ci90=[lo, hi], smallest_margin=max(abs(lo), abs(hi)))}
    for k in ("live", "sim", "accuracy"):
        for c, v in out[k].items():
            print(c, json.dumps(v))
    return out


# ------------------------------------------------------------------ live logs (T1, T3)
def live():
    from pbscale.metrics import provisioning
    runs = {r["run"]: r for r in json.load(open(f"{RES}/e4_live.json"))}
    lags, cap = [], {}
    for name, r in runs.items():
        d = f"{RES}/e4/{name}"
        cfg = json.load(open(f"{d}/config.json"))
        rep = pd.read_csv(f"{d}/replicas.csv").fillna(0)
        w, spec, ready = rep.wall.to_numpy(), rep.spec.to_numpy(float), rep.ready.to_numpy(float)
        for i in np.flatnonzero(np.diff(spec) > 0) + 1:  # each scale-up: until all requested pods are ready
            j = i
            while j < len(w) and spec[j] >= spec[i] and ready[j] < spec[i]:
                j += 1
            if j < len(w) and ready[j] >= spec[i]:
                lags.append(w[j] - w[i])
        if "control_plane" not in r:  # pod CPU was logged from the revision runs on
            continue
        y, pods = np.array(r["series"]["demand_rps"]), np.array(r["series"]["ready"])
        load = pd.read_csv(f"{d}/load.csv")
        served = load.ok.sum() / (len(y) * cfg["step"])
        c = 0.1 * served / (r["control_plane"]["work"]["cpu_m_mean"] / 1000)  # CPU request 100m / CPU per request
        cap[name] = dict(capacity=c, ratio=c / cfg["capacity"], mhz=r["host"]["mhz_mean"], slo=r["metrics"]["slo_violation_pct"],
                         calibrated={m: r["metrics"][m] for m in ("Theta_U", "Theta_O", "pod_minutes")},
                         rescored={m: v for m, v in provisioning(y, pods * 0.7 * c).items() if m in ("Theta_U", "Theta_O")})
        # out-of-sample simulator check (T8): nothing is fitted to these runs.  HPA: measured capacity;
        # request-rate scalers: forecasts computed offline from the trace, not those published live
        kind = cfg["policy"].get("model", "hpa")
        if cfg["minutes"] == 30:
            sl = pd.read_csv(f"{RES}/e4/{cfg['slice']}", parse_dates=["ds"])
            ts = pd.read_csv(f"{RES}/e3_timeseries_bursty.csv.gz", parse_dates=["ds"]).set_index("ds").loc[sl.ds]
            for tag, k in (("nominal", 1.0), ("measured", c / cfg["capacity"])):
                pol = Policy(capacity=cfg["capacity"] * (k if kind == "hpa" else 1.0), max_pods=20)
                f = None if kind == "hpa" else ts[f"fc_{kind}"].to_numpy(float) * cfg["scale"]
                sim = simulate(y, pol, "hpa" if kind == "hpa" else "predictive", forecast=f, init_pods=cfg["n0"])
                rd = sim["ready"].astype(float)
                m = provisioning(y, rd * cfg["target_per_pod"])
                cap[name][f"sim_{tag}"] = dict(Theta_U=m["Theta_U"], Theta_O=m["Theta_O"], pod_minutes=float(rd.sum()),
                                               rmse_pods=float(np.sqrt(np.mean((rd - pods) ** 2))))
            if kind == "hpa":  # the replica rule applied to the pods' measured CPU: is the rule or the signal off?
                top = pd.read_csv(f"{d}/top.csv")
                top = top[top.pod.str.startswith("work-")].groupby("wall").cpu_m.sum()
                minute = np.floor((top.index.to_numpy() - cfg["t0"]) / cfg["step"])
                top, minute = top[(minute >= 0) & (minute < 30)], minute[(minute >= 0) & (minute < 30)].astype(int)
                N, rec, win = cfg["n0"], [], int(round(5 * cfg["step"] / 15))
                for i, u in enumerate(top):
                    rho = u / (70 * N)
                    rec.append(N if abs(rho - 1) <= 0.1 else min(20, max(1, int(np.ceil(N * rho - 1e-9)))))
                    N = rec[-1] if rec[-1] >= N else max(rec[-win:])
                    top.iloc[i] = N
                rd = top.groupby(minute).mean().reindex(range(30)).ffill().bfill().to_numpy(float)
                cap[name]["rule_on_measured_cpu"] = dict(pod_minutes=float(rd.sum()), live_pod_minutes=float(pods.sum()),
                                                         rmse_pods=float(np.sqrt(np.mean((rd - pods) ** 2))))
                host = pd.read_csv(f"{d}/host.csv")
                m_ = np.floor((host.wall - cfg["t0"]) / cfg["step"])
                mhz = host.mhz_mean.groupby(m_).mean()
                raw = pd.read_csv(f"{d}/top.csv")
                raw = raw[raw.pod.str.startswith("work-")].groupby("wall").cpu_m.sum()
                cpu = raw.groupby(np.floor((raw.index - cfg["t0"]) / cfg["step"])).mean()
                c_t = 100 * load.groupby("trace_min").ok.sum() / cfg["step"] / cpu  # capacity per trace minute
                cap[name]["first20_vs_last6"] = dict(capacity=[float(c_t.loc[1:19].median()), float(c_t.loc[24:29].median())],
                                                     mhz=[float(mhz.loc[1:19].mean()), float(mhz.loc[24:29].mean())])
        print(name, json.dumps(cap[name]))
    # request-rate persistence with the counting noise of the live rate signal: Poisson arrivals over one period
    noise = {}
    for name in ("bursty-persistence-100m", "bursty-persistence-100m-w30-p15", "bursty-persistence-100m-w30-p60"):
        cfg = json.load(open(f"{RES}/e4/{name}/config.json"))
        group = [r for k, r in runs.items() if k == name or (k[:-1] == name + "-s")]
        y = np.array(group[0]["series"]["demand_rps"])
        pol, rng = Policy(capacity=cfg["capacity"], max_pods=20), np.random.default_rng(0)
        res = []
        for _ in range(500):
            f = np.r_[y[0], rng.poisson(y[:-1] * cfg["step"]) / cfg["step"]]
            rd = simulate(y, pol, "predictive", forecast=f, init_pods=cfg["n0"])["ready"].astype(float)
            res.append((provisioning(y, rd * cfg["target_per_pod"])["Theta_U"],
                        np.mean([np.sqrt(np.mean((rd - np.array(r["series"]["ready"])) ** 2)) for r in group])))
        noise[name] = dict(live_Theta_U=float(np.mean([r["metrics"]["Theta_U"] for r in group])),
                           sim_Theta_U=float(np.mean([r[0] for r in res])),
                           sim_Theta_U_p5_p95=[float(np.percentile([r[0] for r in res], q)) for q in (5, 95)],
                           rmse_pods=float(np.mean([r[1] for r in res])))
        print(name, json.dumps(noise[name]))
    st = dict(counting_noise=noise, startup_s=dict(n=len(lags), median=float(np.median(lags)), p95=float(np.percentile(lags, 95)),
                             max=float(max(lags)), sampling_s=2.0), capacity=cap)
    print(st["startup_s"])
    return st


# ------------------------------------------------------------------ live runs with a fixed clock (T1, T8)
def calibrated(tag="p15-s*", paired=True):
    """Runs of scripts/run_e4_review2.sh: clock locked, capacity measured on one pod before every run.  The simulator
    gets that capacity and forecasts computed offline from the trace: nothing is fitted to, or taken from, the run.
    tag: p15-s* (4x replay, T1/T8), p60-s* (real time, T3), p15-abandon / p15-kill (miss policies, T4; paired=False)"""
    import glob
    from e4_analyze import analyze
    from pbscale.metrics import provisioning
    out = dict(runs={}, paired={})
    for d in sorted(glob.glob(f"{RES}/e4/*-cal-w30-{tag}/")):
        r, cfg = analyze(d), json.load(open(f"{d}/config.json"))
        host = pd.read_csv(f"{d}/host.csv")
        host = host[(host.wall >= cfg["t0"]) & (host.wall < cfg["t0"] + 30 * cfg["step"])]
        assert cfg["clock_locked"] and host.mhz_mean.max() < 1050, d
        y, pods = np.array(r["series"]["demand_rps"]), np.array(r["series"]["ready"])
        load = pd.read_csv(f"{d}/load.csv")
        c = 0.1 * load.ok.sum() / (len(y) * cfg["step"]) / (r["control_plane"]["work"]["cpu_m_mean"] / 1000)
        kind = cfg["policy"].get("model", "hpa")
        sl = pd.read_csv(f"{RES}/e4/{cfg['slice']}", parse_dates=["ds"])
        ts = pd.read_csv(f"{RES}/e3_timeseries_{cfg['scenario']}.csv.gz", parse_dates=["ds"]).set_index("ds").loc[sl.ds]
        f = None if kind == "hpa" else ts[f"fc_{kind}"].to_numpy(float) * cfg["scale"]
        sim = simulate(y, Policy(capacity=cfg["capacity"], max_pods=20), "hpa" if kind == "hpa" else "predictive",
                       forecast=f, init_pods=cfg["n0"])["ready"].astype(float)
        ms, m, s = provisioning(y, sim * cfg["target_per_pod"]), r["metrics"], r.get("scaler", {})
        # when inside a control period does the replica count rise?  HPA syncs every 15 s; a slow forecast misses one
        rep = pd.read_csv(f"{d}/replicas.csv").fillna(0)
        w, spec = rep.wall.to_numpy() - cfg["t0"], rep.spec.to_numpy(float)
        replay = None
        if kind != "hpa":  # the forecasts that were published live, acted on at once
            p = np.array(r["series"]["forecast_rps"], float)
            rd = simulate(y, Policy(capacity=cfg["capacity"], max_pods=20), "predictive", forecast=p,
                          init_pods=cfg["n0"])["ready"].astype(float)
            delay = [float(w[(w >= i * cfg["step"] - 1) & (spec >= rd[i])][0] - i * cfg["step"])
                     for i in np.flatnonzero(np.diff(rd) > 0) + 1 if ((w >= i * cfg["step"] - 1) & (spec >= rd[i])).any()
                     and not (spec[w < i * cfg["step"] - 1][-1] >= rd[i])]  # already there: nothing to wait for
            replay = dict(Theta_U=provisioning(y, rd * cfg["target_per_pod"])["Theta_U"], scale_up_after_s=delay)
        out["runs"][r["run"]] = dict(
            scenario=cfg["scenario"], kind=kind, seed=cfg["seed"], capacity_before=cfg["capacity"], capacity_in_run=float(c),
            **{k: m[k] for k in ("Theta_U", "Theta_O", "T_U", "pod_minutes", "requests", "slo_violation_pct", "errors_pct",
                                 "lat_p95_ms_median_over_s")},
            rescored={k: v for k, v in provisioning(y, pods * 0.7 * c).items() if k in ("Theta_U", "Theta_O")},
            replay_published=replay,
            mhz_mean=float(host.mhz_mean.mean()), mhz_max=float(host.mhz_mean.max()),
            below_900_pct=float(100 * (host.mhz_mean < 900).mean()), host_cpu=r["host"]["cpu_pct_mean"],
            late_pct=s.get("late_pct"), fallback_pct=s.get("fallback_pct"), decisions=s.get("decisions"), reasons=s.get("reasons"),
            on_miss=cfg.get("on_miss"), deadline_s=cfg.get("deadline"), worker_cold_starts=cfg.get("scaler_worker_cold_starts"),
            throttled_ms=s.get("container_throttled_ms_per_period_mean"),
            forecast_cpu_ms=s.get("forecast_cpu_ms_mean"), wall_p50=s.get("forecast_wall_ms_p50"),
            wall_p95=s.get("forecast_wall_ms_p95"), wall_max=s.get("forecast_wall_ms_max"), ready_after_s=r["scaler_ready_after_s"],
            sim=dict(Theta_U=ms["Theta_U"], Theta_O=ms["Theta_O"], T_U=ms["T_U"], pod_minutes=float(sim.sum()),
                     rmse_pods=float(np.sqrt(np.mean((sim - pods) ** 2))),
                     within_one_pod_pct=float(100 * np.mean(np.abs(sim - pods) <= 1))))
    if not paired:
        return out
    # WorldCup98, persistence: counting noise of the live rate signal, as in live()
    g = [v for v in out["runs"].values() if v["scenario"] == "bursty" and v["kind"] == "persistence"]
    cfg = json.load(open(f"{RES}/e4/bursty-persistence-100m-cal-w30-{tag[:-1]}1/config.json"))
    y = pd.read_csv(f"{RES}/e4/{cfg['slice']}").y.to_numpy(float) * cfg["scale"]
    pol, rng = Policy(capacity=cfg["capacity"], max_pods=20), np.random.default_rng(0)
    u = [provisioning(y, simulate(y, pol, "predictive", forecast=np.r_[y[0], rng.poisson(y[:-1] * cfg["step"]) / cfg["step"]],
                                  init_pods=cfg["n0"])["ready"] * cfg["target_per_pod"])["Theta_U"] for _ in range(500)]
    out["counting_noise"] = dict(live_Theta_U=[v["Theta_U"] for v in g], sim_Theta_U=float(np.mean(u)),
                                 sim_Theta_U_p5_p95=[float(np.percentile(u, q)) for q in (5, 95)])
    print(out["counting_noise"])
    R = pd.DataFrame(out["runs"].values())
    R["Theta_U_in_run_capacity"] = [v["Theta_U"] for v in R.rescored]
    B = R[R.scenario == "bursty"]
    for a, b in (("persistence", "hpa"), ("prophet_lstm", "hpa"), ("prophet_lstm", "persistence")):
        for m in ("Theta_U", "Theta_U_in_run_capacity", "Theta_O", "T_U", "pod_minutes", "slo_violation_pct"):
            A, C = (B[B.kind == k].set_index("seed")[m] for k in (a, b))
            d = (A - C).to_numpy(float)
            q = d.std(ddof=1) / np.sqrt(len(d))
            t = stats.t.ppf([0.95, 0.975], len(d) - 1) * q
            out["paired"][f"{a} - {b} | {m}"] = dict(n=len(d), d=d.tolist(), diff=float(d.mean()),
                                                     p=float(2 * stats.t.sf(abs(d.mean()) / q, len(d) - 1)),
                                                     ci95=[float(d.mean() - t[1]), float(d.mean() + t[1])],
                                                     ci90=[float(d.mean() - t[0]), float(d.mean() + t[0])])
    for v, q in zip(out["paired"].values(), holm([v["p"] for v in out["paired"].values()])):
        v["p_holm"] = float(q)
    show = R.drop(columns=["rescored", "sim", "replay_published"]).round(2)
    print(show.T.to_string())
    print(pd.DataFrame([dict(k=k, **v["sim"], resU=v["rescored"]["Theta_U"], resO=v["rescored"]["Theta_O"]) for k, v in out["runs"].items()]).round(2).to_string())
    for k, v in out["paired"].items():
        print(k, np.round(v["d"], 2), round(v["diff"], 2), np.round(v["ci95"], 2), "p", round(v["p"], 4), "Holm", round(v["p_holm"], 3), "ci90", np.round(v["ci90"], 2))
    for k, v in out["runs"].items():
        if v["replay_published"]:
            print(k, round(v["Theta_U"], 2), round(v["replay_published"]["Theta_U"], 2), np.round(v["replay_published"]["scale_up_after_s"], 1))
    return out


# ------------------------------------------------------------------ LaTeX tables
def compact_tables():
    """Two compact tables for the shortened manuscript (supervisor: at most 7-8 tables). Bold: significantly better
    than persistence after Holm correction (the improvements)."""
    tab = f"{ROOT}/report/tables"
    # E3 + bootstrap (10,000 resamples, block 30, Holm over 28 comparisons) in one table
    e3, bt = json.load(open(f"{RES}/e3_scaling.json"))["results"], json.load(open(f"{RES}/e6_revision.json"))["boot"]
    b = {(x["scenario"], x["scaler"]): x["B30"] for x in bt if x["ref"] == "persistence"}
    lab = dict(persistence="HPA $\\equiv$ persistence", ar10="AR(10)", prophet="Prophet (B2)", prophet_lstm="Hybrid (causal)",
               prophet_lstm_LEAKY="Hybrid (leaky)", oracle="Oracle")
    L = [r"\begin{tabular}{@{}llrrrrr@{}}\toprule",
         r"Scenario & Scaler & $\Theta_U$ & $\Theta_O$ & Pods & $\Delta\Theta_U$ vs.\ pers.\ [95\,\% CI] & $p_{\text{Holm}}$ \\ \midrule"]
    for i, sc in enumerate(("steady", "diurnal", "ramp", "bursty")):
        runs = e3[sc]["runs"]
        assert runs["hpa|startup=0"]["Theta_U"] == runs["persistence|startup=0"]["Theta_U"], sc  # Proposition 1
        for k in lab:
            m, v = runs[f"{k}|startup=0"], b.get((sc, k))
            good = v is not None and v["diff"] < 0 and v["p_holm"] < 0.05
            bf = (lambda s: r"{\bfseries\boldmath " + s + "}") if good else (lambda s: s)  # noqa: E731
            d = ("---" if v is None else bf(f"${v['diff']:+.2f}$ [${v['lo']:+.2f}$, ${v['hi']:+.2f}$]"))
            L.append(f"{sc if k == 'persistence' else ''} & {lab[k]} & {bf(format(m['Theta_U'], '.2f'))} & {m['Theta_O']:.1f} & "
                     f"{m['mean_pods']:.2f} & {d} & {'---' if v is None else format(v['p_holm'], '.3f')} \\\\")
        L.append(r"\midrule" if i < 3 else r"\bottomrule\end{tabular}")
    open(f"{tab}/e7_sim_compact.tex", "w").write("\n".join(L) + "\n")

    # horizons: Delta Theta_U vs persistence, start-up h-1, Holm over the 96 comparisons of dU (as e7_horizon_scaling)
    sc = json.load(open(f"{RES}/e7_horizon.json"))["scaling"]
    ks = [k for k in ORDER if k != "persistence"]
    cells = [(s, h, k) for s in sc for h in "135" for k in ks]
    star = dict(zip(cells, holm([sc[s][h][k]["dU"]["p"] for s, h, k in cells]) < 0.05))
    S = ("steady", "diurnal", "ramp", "bursty")
    L = [r"\begin{tabular}{@{}l*{4}{rrr}@{}}\toprule",
         "& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{\texttt{{{s}}}}}" for s in S) + r" \\ "
         + "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4)),
         "Forecaster" + " & $h{=}1$ & $h{=}3$ & $h{=}5$" * 4 + r" \\ \midrule",
         r"Persistence ($\Theta_U$, \%)" + "".join(f" & {sc[s][h]['persistence']['Theta_U']:.2f}" for s in S for h in "135")
         + r" \\ \midrule"]
    for k in ("seasonal_naive", "ets", "ar10_direct", "gbt", "hybrid_released", "hybrid_tuned", "oracle"):
        c = []
        for s in S:
            for h in "135":
                v = sc[s][h][k]["dU"]["diff"]
                sig = k != "oracle" and star[(s, h, k)]
                x = f"${v:+.2f}$"
                c.append((r"{\bfseries\boldmath " + x + "}" if v < 0 else x) + "$^{*}$" if sig else x)
        L.append(f"{LAB[k]} & " + " & ".join(c) + r" \\")
    open(f"{tab}/e7_horizon_compact.tex", "w").write("\n".join(L + [r"\bottomrule\end{tabular}"]) + "\n")


LAB = dict(hpa="HPA", oracle="Oracle", persistence="Persistence", moving_avg5="Moving average (5)",
           seasonal_naive="Seasonal naive (1 day)", ets="ETS (damped trend)", ar10_direct="AR(10) direct", gbt="Boosted trees",
           prophet="Prophet", hybrid_released="Hybrid, released", hybrid_tuned="Hybrid, tuned")


def tables():
    tab = f"{ROOT}/report/tables"
    d = json.load(open(f"{RES}/e7_horizon.json"))
    L = [r"\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule",
         r"& \multicolumn{5}{c}{NASA} & \multicolumn{5}{c}{FIFA} \\ \cmidrule(lr){2-6}\cmidrule(l){7-11}",
         "Forecaster & " + " & ".join(f"$h{{=}}{h}$" for h in list(range(1, 6)) * 2) + r" \\ \midrule"]
    for k in ORDER:
        c = []
        for tr in ("nasa", "fifa"):
            for h in "12345":
                a = d["accuracy"][tr][h][k]
                sig = a["dm_vs_persistence"] and a["dm_vs_persistence"][1] < 0.05
                c.append(f"{a['rel']:.3f}" + ("$^{*}$" if sig else ""))
        L.append(f"{LAB[k]} & " + " & ".join(c) + r" \\")
    open(f"{tab}/e7_horizon_acc.tex", "w").write("\n".join(L + [r"\bottomrule\end{tabular}"]) + "\n")

    sc, ks = d["scaling"], [k for k in ORDER if k != "persistence"]
    cells = [(s, h, k) for s in sc for h in "135" for k in ks]
    star = {m: dict(zip(cells, holm([sc[s][h][k][m]["p"] for s, h, k in cells]) < 0.05)) for m in ("dU", "dO", "dT", "dpods")}
    json.dump({m: [list(c) for c in cells if v[c]] for m, v in star.items()}, open(f"{RES}/e7_horizon_holm.json", "w"), indent=0)
    L = [r"\begin{tabular}{@{}l*{3}{rrrrr}@{}}\toprule",
         "& " + " & ".join(rf"\multicolumn{{5}}{{c}}{{$h={h}$ (start-up {h - 1})}}" for h in (1, 3, 5))
         + r" \\ \cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(l){12-16}",
         "Forecaster " + r"& $\Theta_U$ & $\Delta\Theta_U$ [95\,\% CI] & $\Theta_O$ & $T_U$ & pods " * 3 + r"\\"]
    for s in ("steady", "diurnal", "ramp", "bursty"):
        L.append(rf"\midrule \multicolumn{{16}}{{@{{}}l}}{{\texttt{{{s}}} ({'NASA' if s in ('steady', 'diurnal') else 'FIFA'})}} \\")
        for k in ["hpa"] + ORDER + ["oracle"]:
            c = []
            for h in "135":
                v = sc[s][h][k]
                st = lambda m: "$^{*}$" if star[m].get((s, h, k)) else ""  # noqa: E731
                delta = "---" if k == "persistence" else \
                    f"${v['dU']['diff']:+.2f}$ [${v['dU']['lo']:+.2f}$, ${v['dU']['hi']:+.2f}$]{st('dU')}"
                c += [f"{v['Theta_U']:.2f}", delta, f"{v['Theta_O']:.1f}{st('dO')}", f"{v['T_U']:.1f}{st('dT')}",
                      f"{v['mean_pods']:.2f}{st('dpods')}"]
            L.append(f"{LAB[k]} & " + " & ".join(c) + r" \\")
    open(f"{tab}/e7_horizon_scaling.tex", "w").write("\n".join(L + [r"\bottomrule\end{tabular}"]) + "\n")

    d = json.load(open(f"{RES}/e7_live.json"))["capacity"]
    L = [r"\begin{tabular}{@{}llrrrrrrr@{}}\toprule",
         r"& & Clock & Pod cap. & \multicolumn{2}{c}{$\Theta_U$ (\%)} & \multicolumn{2}{c}{$\Theta_O$ (\%)} & SLO \\ "
         r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"Scaler & Replay & (GHz) & (req/s) & nom. & meas. & nom. & meas. & viol. (\%) \\ \midrule"]
    for k, lab in (("hpa", "HPA"), ("persistence-100m", "Persistence"), ("prophet_lstm-100m", "Prophet--LSTM")):
        for step, sp in (("15", r"4$\times$"), ("60", "real time")):
            v = d[f"bursty-{k}-w30-p{step}"]
            L.append(f"{lab if step == '15' else ''} & {sp} & {v['mhz'] / 1000:.2f} & {v['capacity']:.2f} & "
                     + " & ".join(f"{v[w][m]:.1f}" for m in ("Theta_U", "Theta_O") for w in ("calibrated", "rescored"))
                     + f" & {v['slo']:.2f} \\\\")
    open(f"{tab}/e7_capacity.tex", "w").write("\n".join(L + [r"\bottomrule\end{tabular}"]) + "\n")

    R = pd.DataFrame(list(json.load(open(f"{RES}/e7_calibrated.json"))["runs"].values())
                     + [dict(v, scenario="realtime") for v in json.load(open(f"{RES}/e7_realtime.json"))["runs"].values()])
    for a, b in (("rescored", "U"), ("sim", "U"), ("sim", "pods"), ("sim", "rmse")):
        R[f"{a}_{b}"] = [v[dict(U="Theta_U", pods="pod_minutes", rmse="rmse_pods")[b]] for v in R[a]]
    L = [r"\begin{tabular}{@{}llrrrrrrrrrr@{}}\toprule",
         r"& & \multicolumn{2}{c}{Pod capacity (req/s)} & \multicolumn{2}{c}{$\Theta_U$ (\%)} & $\Theta_O$ & Pod- & SLO & "
         r"\multicolumn{3}{c}{Simulator} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){10-12}",
         r"Slice & Scaler & before & in run & before & in run & (\%) & min & viol. (\%) & $\Theta_U$ & pod-min & RMSE \\ \midrule"]
    for sc_, lab_ in (("bursty", r"WorldCup98, 4$\times$ (3 seeds)"), ("realtime", "WorldCup98, real time (5 seeds)"),
                      ("diurnal", r"NASA, 4$\times$ (1 seed)")):
        for i, (k, lab) in enumerate((("hpa", "HPA"), ("persistence", "Persistence@100m"),
                                      ("prophet_lstm", "Hybrid@" + ("500m" if sc_ == "diurnal" else "100m")))):
            g, c = R[(R.scenario == sc_) & (R.kind == k)], []
            for m, p in (("capacity_before", 2), ("capacity_in_run", 2), ("Theta_U", 1), ("rescored_U", 1), ("Theta_O", 1),
                         ("pod_minutes", 0), ("slo_violation_pct", 1), ("sim_U", 1), ("sim_pods", 0), ("sim_rmse", 2)):
                if m == "slo_violation_pct" and g.host_cpu.mean() > 25:  # other programs used the host in these runs
                    c.append(f"({g[m].mean():.{p}f})")
                else:
                    c.append(f"{g[m].mean():.{p}f}" + (f"$\\pm${g[m].std():.{p}f}" if len(g) > 1 and not m.startswith("sim") else ""))
            L.append(f"{lab_ if i == 0 else ''} & {lab} & " + " & ".join(c) + r" \\")
        L += [r"\midrule"] if sc_ != "diurnal" else []
    open(f"{tab}/e7_calibrated.tex", "w").write("\n".join(L + [r"\bottomrule\end{tabular}"]) + "\n")

    d = json.load(open(f"{RES}/e7_refit.json"))["runs"]
    name = {"persistence": "Persistence", "ar10": "AR(10), never re-fitted", "never": "Hybrid, never re-fitted",
            "7d, last 7 days": "Hybrid, weekly on 7 days", "1d, last 7 days": "Hybrid, daily on 7 days",
            "7d, all history": "Hybrid, weekly on all data", "1d, all history": "Hybrid, daily on all data"}
    L = [r"\begin{tabular}{@{}lrrrrrrrrrrrr@{}}\toprule",
         r"& & & \multicolumn{5}{c}{$h=1$ (start-up 0)} & \multicolumn{5}{c}{$h=5$ (start-up 4)} \\ \cmidrule(lr){4-8}\cmidrule(l){9-13}",
         r"Model & re-fits & CPU (s) " + r"& RMSE & $\Theta_U$ & $\Delta\Theta_U$ [95\,\% CI] & $\Theta_O$ & pods " * 2 + r"\\ \midrule"]
    for k, v in d.items():
        c = [str(v["refits"]), f"{v['cpu_s_per_refit']:.1f}" if v["refits"] else "---"]
        for h in ("h1", "h5"):
            if h not in v:
                c += ["---"] * 5
                continue
            q, u = v[h], v[h]["dU_vs_persistence"]
            c += [f"{q['rel_rmse']:.2f}", f"{q['Theta_U']:.2f}", "---" if k == "persistence" else
                  f"${u['diff']:+.2f}$ [${u['lo']:+.2f}$, ${u['hi']:+.2f}$]", f"{q['Theta_O']:.1f}", f"{q['mean_pods']:.2f}"]
        L.append(f"{name[k]} & " + " & ".join(c) + r" \\")
    open(f"{tab}/e7_refit.tex", "w").write("\n".join(L + [r"\bottomrule\end{tabular}"]) + "\n")


def delay(n_mc=1000):
    """Second review C3: does a one-sync actuation delay alone reproduce the hybrid's +1.15 pp at 4x?
    Replays the forecasts that persistence published live (fixed clock, 4x, seeds 1-3) in the simulator and lets a
    share q of the periods act on the previous period's value, which is what KEDA's HPA reads until a slow forecast
    is published.  q = 8/12, the share of the hybrid's scale-ups that came one sync late in these runs."""
    from e4_analyze import analyze
    from pbscale.metrics import provisioning
    out, rng = {}, np.random.default_rng(0)
    for seed in (1, 2, 3):
        row = {}
        for kind in ("persistence-100m", "prophet_lstm-100m"):
            d = f"{RES}/e4/bursty-{kind}-cal-w30-p15-s{seed}/"
            r, cfg = analyze(d), json.load(open(f"{d}/config.json"))
            y, p = np.array(r["series"]["demand_rps"]), np.array(r["series"]["forecast_rps"], float)
            pol = Policy(capacity=cfg["capacity"], max_pods=20)

            def u(mask):  # mask[t]: the decision for period t still uses the value published for t-1
                f = np.where(mask, np.r_[p[:1], p[:-1]], p)
                return provisioning(y, simulate(y, pol, "predictive", forecast=f, init_pods=cfg["n0"])["ready"]
                                    * cfg["target_per_pod"])["Theta_U"]
            row[kind] = dict(live=r["metrics"]["Theta_U"], q0=u(np.zeros(len(p), bool)), q1=u(np.ones(len(p), bool)),
                             q_8_12=float(np.mean([u(rng.random(len(p)) < 8 / 12) for _ in range(n_mc)])))
        out[f"s{seed}"] = row
        print(seed, json.dumps(row))
    k = ("persistence-100m", "prophet_lstm-100m")
    out["mean"] = {f"{a}|{m}": float(np.mean([out[f"s{s}"][a][m] for s in (1, 2, 3)])) for a in k for m in ("live", "q0", "q1", "q_8_12")}
    print(json.dumps(out["mean"], indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["tables"]:
        sys.exit(tables() or compact_tables())
    for part in sys.argv[1:] or ["tost", "live", "calibrated", "horizon", "refit"]:
        r = {"horizon": horizon, "refit": refit, "live": live, "tost": tost, "calibrated": calibrated, "realtime": lambda: calibrated("p60-s*"),
             "misspolicy": lambda: {t: calibrated(f"p15-{t}", False)["runs"] for t in ("abandon", "kill")}, "delay": delay}[part]()
        json.dump(r, open(f"{RES}/e7_{part}.json", "w"), indent=1, default=str)
        print("DONE", part, flush=True)
