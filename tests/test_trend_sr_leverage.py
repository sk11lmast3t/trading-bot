import importlib.util
import os

import numpy as np

from core.trend_sr_prob import Costs, net_return

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "research_trend_sr_leverage.py")
_spec = importlib.util.spec_from_file_location("research_trend_sr_leverage", _PATH)
lev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lev)


def _bars(o, h, l):
    return {"open": np.array(o, float), "high": np.array(h, float),
            "low": np.array(l, float), "close": np.array(o, float)}


def test_stop_before_liquidation_saves_long():
    t = {"side": 1, "e5": 0, "k_fixed": 1, "parts_fixed": [(1.0, 98.97, "STOP")]}
    assert not lev.liquidated(t, 100.0, _bars([100, 99.5], [100.5, 99.6], [99.8, 95]), 30, 0.005)


def test_gap_through_liquidation_long():
    t = {"side": 1, "e5": 0, "k_fixed": 1, "parts_fixed": [(1.0, 96.0, "STOP")]}
    assert lev.liquidated(t, 100.0, _bars([100, 96], [100.5, 96.5], [99.8, 95.5]), 30, 0.005)


def test_stop_wider_than_liquidation_long():
    t = {"side": 1, "e5": 0, "k_fixed": 2, "parts_fixed": [(1.0, 95.0, "STOP")]}
    assert lev.liquidated(t, 100.0, _bars([100, 99, 96], [100.5, 99.5, 96.5], [99, 97, 94.9]), 30, 0.005)


def test_short_mirror():
    t = {"side": -1, "e5": 0, "k_fixed": 1, "parts_fixed": [(1.0, 101.03, "STOP")]}
    assert not lev.liquidated(t, 100.0, _bars([100, 100.5], [100.2, 103.5], [99.5, 100.4]), 30, 0.005)
    t2 = {"side": -1, "e5": 0, "k_fixed": 1, "parts_fixed": [(1.0, 101.0, "STOP")]}
    assert lev.liquidated(t2, 100.0, _bars([100, 100.5], [103.0, 101.0], [99.5, 100.4]), 30, 0.005)


def test_no_liquidation_at_1x():
    t = {"side": 1, "e5": 0, "k_fixed": 1, "parts_fixed": [(1.0, 99.0, "STOP")]}
    assert not lev.liquidated(t, 100.0, _bars([100, 99], [100.5, 99.2], [99.0, 90.0]), 1, 0.005)


def test_trade_detail_gross_minus_fees_equals_net_return():
    costs = Costs()
    for side, parts in ((-1, [(1.0, 98.0, "TP")]), (1, [(0.5, 101.0, "TP"), (0.5, 100.4, "TIME")])):
        t = {"side": side, "e5": 0, "k_fixed": 1, "entry_open": 100.0, "stop_frac": 0.01,
             "parts_fixed": parts}
        d = lev.trade_detail(t, "fixed", _bars([100, 99], [100.2, 101.5], [99.5, 97.9]), costs)
        assert abs((d["move"] - 2 * costs.fee) - net_return(side, 100.0, parts, costs)) < 1e-12
