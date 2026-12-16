"""E6b - Multi-step horizons, pod start-up delays and a tuned LSTM look-back (R1 T8).

Question: does "persistence is as good as the hybrid" still hold when pods take longer than one control
period to start, so that the scaler must forecast h = startup + 1 steps ahead, and when the hybrid's LSTM is
given a real temporal receptive field instead of the released look-back of 1?

Forecasters of y[t+h] made at t (all causal, all fitted on the 70 % training split only):
  persistence         y[t]
  ar10_direct         least squares y[t+h] ~ 1 + y[t..t-9] (one model per h)
  hybrid_released     Prophet(t+h) + LSTM_released applied recursively h times to the scaled residual
  hybrid_tuned_L      Prophet(t+h) + LSTM(look-back L, 2x50, direct multi-output for h = 1..5),
                      L in {5, 10, 15}; the reported "tuned" model is the L with the lowest validation loss
                      (last 20 % of the training split), so the test split is never used for selection.
Accuracy: test-split RMSE/MAE per h and a Diebold-Mariano test (squared error, Newey-West) against persistence.
Scaling: the E3 simulator with startup_steps = h - 1 for h in {1, 3, 5} on the four scenarios.

Usage: python experiments/e6_horizon.py  -> results/e6_horizon.json, report/tables/e6_horizon*.tex
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pbscale import data, forecasters as F  # noqa: E402
from pbscale.simulate import Policy, simulate  # noqa: E402
from e6_revision_stats import boot, dm_test, per_minute_u  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, LOOKBACKS, SEED = 5, (5, 10, 15), 42


def windows(s, L):
    """X[i] = s[i-L+1..i] for i >= L-1 (row i is the forecast origin)."""
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(s, L)  # shape (n-L+1, L); row j has origin j+L-1


class Trace:
    def __init__(self, trace):
        self.trace = trace
        rel = F.build("prophet_lstm", trace, fast=True)
        self.prophet, self.lstm1, self.lo, self.hi = rel, rel.lstm, rel.lo, rel.hi
        self.ar = {}
        self.tuned, self.val = {}, {}

    def s(self, r):
        return (np.asarray(r, float) - self.lo) / (self.hi - self.lo)

    def inv(self, s):
        return np.asarray(s, float) * (self.hi - self.lo) + self.lo

    def fit(self, train):
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import LSTM, Dense, Input
        from tensorflow.keras.models import Sequential
        y = train.y.to_numpy(float)
        for h in range(1, H + 1):  # AR(10) direct, one model per horizon
            X = np.column_stack([np.ones(len(y) - 9 - h)] + [y[9 - k: len(y) - k - h] for k in range(10)])
            self.ar[h], *_ = np.linalg.lstsq(X, y[9 + h:], rcond=None)
        st = self.s(y - self.prophet._yhat(train.ds))
        for L in LOOKBACKS:
            path = f"{ROOT}/models/{self.trace}-lstm_tuned_L{L}"
            if os.path.exists(path + ".keras"):  # re-runs reuse the trained models (training is seeded anyway)
                import keras
                self.tuned[L] = keras.models.load_model(path + ".keras")
                self.val[L] = json.load(open(path + ".json"))
                continue
            np.random.seed(SEED)
            tf.random.set_seed(SEED)
            W = windows(st, L)[:-H]                     # origins L-1 .. n-1-H
            o = np.arange(L - 1, len(st) - H)
            Y = np.stack([st[o + h] for h in range(1, H + 1)], axis=1)
            m = Sequential([Input((L, 1)), LSTM(50, return_sequences=True), LSTM(50), Dense(H)])
            m.compile(optimizer="adam", loss="mean_squared_error")
            t0 = time.time()
            hist = m.fit(W[..., None], Y, epochs=30, batch_size=256, validation_split=0.2, verbose=2,
                         callbacks=[EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)])
            self.tuned[L] = m
            self.val[L] = dict(val_loss=float(min(hist.history["val_loss"])), epochs=len(hist.history["loss"]),
                               fit_s=time.time() - t0)
            m.save(path + ".keras")
            json.dump(self.val[L], open(path + ".json", "w"))
            print(self.trace, "look-back", L, self.val[L], flush=True)
        self.best_L = min(self.val, key=lambda L: self.val[L]["val_loss"])

    def forecasts(self, df):
        """F[name][h][i] = forecast of y[i+h] made at row i (NaN where undefined)."""
        y = df.y.to_numpy(float)
        n = len(y)
        yh = self.prophet._yhat(df.ds)
        st = self.s(y - yh)
        out = {k: {} for k in ["persistence", "ar10_direct", "hybrid_released"] + [f"hybrid_tuned_L{L}" for L in LOOKBACKS]}
        lag = np.column_stack([np.ones(n - 9)] + [y[9 - k: n - k] for k in range(10)])  # origins 9..n-1
        rec = st.copy()
        tuned = {}
        for L in LOOKBACKS:
            p = np.full((n, H), np.nan)
            p[L - 1:] = self.tuned[L].predict(windows(st, L)[..., None], verbose=0, batch_size=8192)
            tuned[L] = p
        for h in range(1, H + 1):
            yh_target = np.full(n, np.nan)
            yh_target[: n - h] = yh[h:]
            out["persistence"][h] = y.copy()
            a = np.full(n, np.nan)
            a[9:] = lag @ self.ar[h]
            out["ar10_direct"][h] = a
            rec = self.lstm1.predict(rec.reshape(-1, 1, 1), verbose=0, batch_size=8192)[:, 0]  # h-th recursive step
            out["hybrid_released"][h] = yh_target + self.inv(rec)
            for L in LOOKBACKS:
                out[f"hybrid_tuned_L{L}"][h] = yh_target + self.inv(tuned[L][:, h - 1])
        return out


def accuracy_block(tr, T):
    df = data.load_trace(tr)
    train, test = data.split(df)
    n_tr = len(train)
    T.fit(train)
    Fc = T.forecasts(df)
    y = df.y.to_numpy(float)
    res = {}
    for h in range(1, H + 1):
        tgt = np.full(len(y), np.nan)
        tgt[: len(y) - h] = y[h:]
        ok = np.arange(len(y)) >= n_tr
        ok &= np.isfinite(tgt)
        for k in Fc:
            ok &= np.isfinite(Fc[k][h])
        e = {k: tgt[ok] - Fc[k][h][ok] for k in Fc}
        L = int(np.floor(4 * (ok.sum() / 100) ** (2 / 9)))
        res[h] = {k: dict(RMSE=float(np.sqrt(np.mean(v ** 2))), MAE=float(np.mean(np.abs(v))),
                          dm_vs_persistence=None if k == "persistence" else dm_test(v, e["persistence"], 2, max(L, h - 1)))
                  for k, v in e.items()}
    return res


def scaling_block(T_by_trace):
    out = {}
    for key, sc in data.SCENARIOS.items():
        T = T_by_trace[sc.trace]
        full = pd.concat([data.history_before(key, 1500), data.scenario_frame(key)], ignore_index=True)
        k0 = len(full) - len(data.scenario_frame(key))
        Fc = T.forecasts(full)
        y = full.y.to_numpy(float)[k0:]
        C = y.max() / (10 * 0.7)
        res = {}
        for h in (1, 3, 5):
            pol = Policy(capacity=C, startup_steps=h - 1)
            ready = {"hpa": simulate(y, pol, "hpa")["ready"]}
            orc = np.r_[np.nan, np.r_[y[h:], [np.nan] * h][:-1]]  # f_sim[t+1] = y[t+h]
            ready["oracle"] = simulate(y, pol, "predictive", forecast=orc)["ready"]
            names = ["persistence", "ar10_direct", "hybrid_released", f"hybrid_tuned_L{T.best_L}"]
            for k in names:
                f = Fc[k][h][k0:]
                ready[k] = simulate(y, pol, "predictive", forecast=np.r_[np.nan, f[:-1]])["ready"]
            u = {k: per_minute_u(y, v.astype(float)) for k, v in ready.items()}
            res[h] = dict(ThU={k: float(v.mean()) for k, v in u.items()},
                          pods={k: int(v.sum()) for k, v in ready.items()},
                          vs_persistence={k: boot(u[k] - u["persistence"], 30) for k in names[1:] + ["hpa", "oracle"]},
                          same_pods_tuned_vs_pers=float(100 * np.mean(ready[names[-1]] == ready["persistence"])))
        out[key] = res
        print(key, json.dumps({h: {k: round(v, 2) for k, v in r["ThU"].items()} for h, r in res.items()}), flush=True)
    return out


def tables(st):
    lab = {"ar10_direct": "AR(10) direct", "hybrid_released": "Hybrid, released (look-back 1, recursive)",
           "persistence": "Persistence"}
    L = [r"\begin{tabular}{@{}llrrrrr@{}}\toprule",
         r"Trace & Forecaster & $h{=}1$ & $h{=}2$ & $h{=}3$ & $h{=}4$ & $h{=}5$ \\ \midrule"]
    for tr in ("nasa", "fifa"):
        acc = st["accuracy"][tr]
        bl = st["best_lookback"][tr]
        names = ["persistence", "ar10_direct", "hybrid_released"] + [f"hybrid_tuned_L{x}" for x in LOOKBACKS]
        for i, k in enumerate(names):
            nm = lab.get(k, f"Hybrid, tuned (look-back {k.split('L')[-1]}{', selected' if k.endswith(f'L{bl}') else ''})")
            cells = []
            for h in range(1, H + 1):
                a = acc[str(h)] if str(h) in acc else acc[h]
                r = a[k]["RMSE"] / a["persistence"]["RMSE"]
                dm = a[k]["dm_vs_persistence"]
                star = "" if dm is None or dm[1] >= 0.05 else "$^{*}$"
                cells.append(f"{r:.3f}{star}")
            L.append(f"{('NASA' if tr == 'nasa' else 'FIFA') if i == 0 else ''} & {nm} & " + " & ".join(cells) + r" \\")
        if tr == "nasa":
            L.append(r"\midrule")
    L.append(r"\bottomrule\end{tabular}")
    open(f"{ROOT}/report/tables/e6_horizon_acc.tex", "w").write("\n".join(L) + "\n")
    L = [r"\begin{tabular}{@{}llrrrrrr@{}}\toprule",
         r"Scenario & $h$ (start-up) & HPA & Persistence & AR(10) dir. & Hybrid rel. & Hybrid tuned & $\Delta$ tuned$-$pers.\ (pp, 95\,\% CI) \\ \midrule"]
    for sc, res in st["scaling"].items():
        for j, (h, r) in enumerate(res.items()):
            tk = [k for k in r["ThU"] if k.startswith("hybrid_tuned")][0]
            b = r["vs_persistence"][tk]
            L.append(f"{sc if j == 0 else ''} & {h} ({int(h) - 1}) & {r['ThU']['hpa']:.2f} & {r['ThU']['persistence']:.2f} & "
                     f"{r['ThU']['ar10_direct']:.2f} & {r['ThU']['hybrid_released']:.2f} & {r['ThU'][tk]:.2f} & "
                     f"{b['diff']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}] \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule\end{tabular}"
    open(f"{ROOT}/report/tables/e6_horizon_scaling.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    Ts, st = {}, dict(accuracy={}, lookback_validation={}, best_lookback={})
    for tr in ("nasa", "fifa"):
        Ts[tr] = Trace(tr)
        st["accuracy"][tr] = accuracy_block(tr, Ts[tr])
        st["lookback_validation"][tr] = Ts[tr].val
        st["best_lookback"][tr] = Ts[tr].best_L
        for h, a in st["accuracy"][tr].items():
            print(tr, "h", h, {k: round(v["RMSE"] / a["persistence"]["RMSE"], 3) for k, v in a.items()}, flush=True)
    st["scaling"] = scaling_block(Ts)
    json.dump(st, open(f"{ROOT}/results/e6_horizon.json", "w"), indent=1, default=str)
    st = json.load(open(f"{ROOT}/results/e6_horizon.json"))
    tables(st)
    print("DONE")
