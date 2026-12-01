"""Regression check-up: target quartiles and means of old and new training rows, and the round record keeps them."""
import inspect

import numpy as np

from rsi.strategy import Notebook, backend as B
from rsi.strategy.diagnose import diagnose
from strategy_fakes import REG, FakeCore, dataset, state


def test_target_quartiles_and_means_for_old_and_new_rows():
    B.use(core=FakeCore())
    try:
        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, (300, 2))
        y = np.r_[np.linspace(0, 200, 250), np.linspace(100, 400, 50)]
        new = np.r_[np.zeros(250, bool), np.ones(50, bool)]
        tr = dataset(x, y, new=new, group=new.astype(int))
        va = dataset(rng.normal(0, 1, (60, 2)), np.linspace(0, 300, 60), role="validation",
                     new=np.r_[np.zeros(40, bool), np.ones(20, bool)])
        rep = diagnose(state(bias=100.0), tr, va, REG, [], Notebook())
        t = rep["target"]
        assert np.allclose(t["old"], np.percentile(y[:250], [25, 50, 75]), atol=1e-3)
        assert np.allclose(t["new"], np.percentile(y[250:], [25, 50, 75]), atol=1e-3)
        assert abs(t["old_mean"] - y[:250].mean()) < 1e-3 and abs(t["new_mean"] - y[250:].mean()) < 1e-3
        assert t["std"] > 0
    finally:
        B.use(core=None)


def test_round_record_keeps_target_and_new_row_residual():
    from rsi.harness import submission
    source = inspect.getsource(submission)
    line = next(l for l in source.splitlines() if '"report": {k: report.get(k) for k in' in l)
    assert '"target"' in line and '"new_rows"' in line
