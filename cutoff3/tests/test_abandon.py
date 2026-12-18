"""on_miss="abandon": one slow answer must not build up a backlog (dummy model, no TensorFlow needed)."""
import multiprocessing as mp, os, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pbscale.forecasters as F
from scaler.budget import BudgetedForecaster


class Stalls:
    """Answers in 10 ms, except that the calls in `slow` (counted from 1; call 1 is the warm-up) take 1.3 s."""
    n, slow = 0, (3,)

    def predict_next(self, ds, y):
        self.n += 1
        time.sleep(1.3 if self.n in self.slow else 0.01)
        return float(y[-1]) + 1


class ForkForecaster(BudgetedForecaster):  # fork, so that the worker inherits the dummy model
    def _spawn(self):
        self.ctx = mp.get_context("fork")
        super()._spawn()


if __name__ == "__main__":
    F.build = lambda *a, **k: Stalls()
    b = ForkForecaster("dummy", "fifa", on_miss="abandon")
    assert b._poll_ready(10)
    ds, y, P = pd.Series(pd.date_range("1998-07-01", periods=1500, freq="min")), np.ones(1500), 0.5
    got = []
    for _ in range(8):
        t = time.perf_counter()
        r = b.forecast(ds, y, P)
        assert time.perf_counter() - t < P + 0.1, "forecast() blocked past its deadline"
        got.append(r["reason"] or "ok")
        time.sleep(max(0, P - (time.perf_counter() - t)))
    b.kill()
    print(got)
    # call 3 takes 1.3 s = 2.6 periods: one miss, one busy period, then the worker answers again
    assert got == ["ok", "deadline", "busy", "ok", "ok", "ok", "ok", "ok"], got
    assert len(b.cold_starts) == 1
    print("OK")
