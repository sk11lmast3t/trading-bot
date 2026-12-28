"""Offline replay of trend_sr_prob with the paper engine's exit logic. Research only.

Subcommands
  train   fit a SEPARATE model copy on a pre-registered window of isolated 5m history
  replay  walk historical 5m bars, take model (or random) entries, and manage every trade
          with the REAL UnifiedCryptoBot.check_exits (stop / target / 1R early exit /
          stagnation exit / hold cap), one closed bar at a time. Writes only to --out.

Nothing here touches the live bot, ~/trading-bot state, decisions.csv, data_kucoin or the
shipped model file. It never reads a key. History comes from scripts/fetch_trend_sr_history.py.

What it is NOT: a promise of profit. A replay of past bars with a model fitted on earlier
bars says how the rules would have behaved on that history, nothing more.

Known differences from the live paper engine (all stated, none hidden)
  * Bars are CLOSED bars only. Live polling can see a still-forming bar (partial high/low).
  * By default, equity used for sizing is realised balance (no unrealised PnL on
    open trades). Pass --unrealized-equity to mark open positions to the last
    completed 5m bar, accrue funding, deduct open entry costs and use marked
    equity/margin/gross exposure for sizing and caps.
  * By default, paper liquidation is not simulated. Pass --simulate-liquidation
    (or --realistic-accounting) to model isolated-margin liquidation on closed
    bars: a gap through the liquidation level fills at the bar open, an
    intrabar breach fills at the liquidation level, and loss is capped at the
    posted margin.
  * By default, funding is 0 (same as the live paper config, funding_rate=0).
    Pass --funding-rate to apply signed proportional funding over hold time
    (--funding-mode cost matches the paper engine's conservative abs charge).
  * Entries fill at the 1h-close reference price, exactly like the paper engine, with the
    entry slippage booked as an explicit cost.
  * Run C draws entries only from bars where the zone logic produced a valid setup: it tests
    the model's p-filter, not the zone logic itself.
  * Summary drawdown and the drawdown halt stay on a closed-trade basis even
    when unrealised equity is enabled for position sizing.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import re
import sys
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from config.settings import BotConfig  # noqa: E402
from core.fills import exit_fee_rate  # noqa: E402
from core.risk_manager import RiskManager  # noqa: E402
from core.strategies import Signal, TradeSetup  # noqa: E402
from core.replay_accounting import (
    OpenPosition, ReplayAccountingConfig, account_snapshot, funding_cost, liquidation_breach,
    liquidation_price, mark_price_at, constrain_liquidation_plan,
)
from core.trend_sr_live import DEFAULT_MODEL_PATH, decide_from_sample, load_model, save_model  # noqa: E402
from core.trend_sr_prob import (STRATEGY_FEATURE_VERSION, Costs, LogisticModel, Params,
                                generate_samples, non_target_expectation)  # noqa: E402
from core.research_data import complete_samples, load_research_window  # noqa: E402
from core.trend_sr_sizing import plan_entry  # noqa: E402
from core.trend_sr_whale_proxy import VolumeShockWhaleFlow  # noqa: E402
from scripts.fetch_trend_sr_history import ensure_isolated  # noqa: E402

BAR = pd.Timedelta("5min")
EMBARGO = pd.Timedelta(hours=120)   # labels look up to 72h (fixed) / 120h (runner) ahead


# --------------------------------------------------------------------------- data / guards
def validate_label(label: str) -> None:
    if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", label):
        raise ValueError("output label must contain only letters, digits, underscores or hyphens")


def output_path(out_dir: str, label: str, suffix: str) -> str:
    """Resolve a safe, new output filename within an external directory."""
    validate_label(label)
    root = ensure_isolated(out_dir)
    path = os.path.join(root, label + suffix)
    if os.path.normcase(os.path.dirname(os.path.realpath(path))) != os.path.normcase(root):
        raise SystemExit(f"Refusing output outside selected directory: {path}")
    if os.path.lexists(path):
        raise SystemExit(f"Refusing to overwrite {path}")
    return path


def base_of(symbol: str) -> str:
    return symbol.split("/")[0].split(":")[0].upper()


def load_frames(data_dir: str, symbols, start, end, *, search_only=False) -> dict:
    return load_research_window(ensure_isolated(data_dir), symbols, start, end, search_only=search_only)


def make_whale(kind: str, frames: dict):
    return VolumeShockWhaleFlow(frames) if kind == "volume_shock" else None


# --------------------------------------------------------------------------- config / engine harness
def build_config(args) -> BotConfig:
    cfg = BotConfig()
    cfg.mode = "paper"
    cfg.scalping.timeframe = "5m"
    cfg.scalping.initial_capital = float(args.capital)
    cfg.backtest.maker_fee, cfg.backtest.taker_fee, cfg.backtest.slippage = args.maker, args.taker, args.slippage
    cfg.backtest.funding_rate = 0.0
    cfg.risk.max_hold_time_minutes = float(args.hold_minutes)
    cfg.risk.max_position_size_pct = 0.40
    s = cfg.trend_sr_sizing
    s.enabled, s.early_exit_r = True, float(args.early_exit_r)
    s.stagnation_hours, s.stagnation_band_r = float(args.stagnation_hours), float(args.stagnation_band_r)
    # Keep backtest.funding_rate at 0 so risk sizing uses the paper config's
    # zero-funding cost estimate; the opt-in replay funding is applied to
    # realised trade PnL and unrealised equity via ReplayAccountingConfig.
    cfg.backtest.funding_rate = 0.0
    master = bool(getattr(args, "realistic_accounting", False))
    cfg.replay_accounting = ReplayAccountingConfig(
        use_unrealized_equity=bool(getattr(args, "unrealized_equity", False) or master),
        simulate_liquidation=bool(getattr(args, "simulate_liquidation", False) or master),
        funding_rate=float(getattr(args, "funding_rate", 0.0)),
        funding_mode=str(getattr(args, "funding_mode", "signed")),
        maintenance_rate=float(getattr(args, "maintenance_margin", 0.01)),
        liquidation_fee_rate=float(getattr(args, "liquidation_fee", 0.0)),
        liquidation_buffer=float(getattr(args, "liquidation_buffer", 0.003)),
    )
    cfg.adaptive_leverage.maintenance_margin_rate = cfg.replay_accounting.maintenance_rate
    s.liquidation_buffer = cfg.replay_accounting.liquidation_buffer
    for name in ("maker", "taker", "slippage"):
        value = float(getattr(args, name, getattr(cfg.backtest, name + "_fee", 0.0)))
        if not np.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f"{name} must be finite and in [0, 1)")
    if not np.isfinite(cfg.risk.max_hold_time_minutes) or cfg.risk.max_hold_time_minutes <= 0:
        raise ValueError("hold minutes must be finite and positive")
    return cfg


class _Exchange:
    def __init__(self):
        self.pos = None
        self.frame = None

    def get_position(self, symbol):
        return self.pos

    def fetch_ohlcv(self, symbol, timeframe, limit):
        return self.frame

    def liquidation_price(self, symbol):
        return None

    def update_mark_price(self, symbol, price):
        return None


class ExitReplayer:
    """Drives the real UnifiedCryptoBot.check_exits on closed 5m bars."""

    def __init__(self, cfg: BotConfig):
        from main import UnifiedCryptoBot
        self.cfg = cfg
        self.now = datetime(2026, 1, 1)
        bot = UnifiedCryptoBot.__new__(UnifiedCryptoBot)
        bot.config = cfg
        bot.clock = lambda: self.now
        bot.exchange = _Exchange()
        bot.position_targets, bot.paper_trade_meta = {}, {}
        bot.position_entry_cycle, bot.cycle_count = {}, 1
        bot.risk_manager = MagicMock()
        bot.risk_manager.open_positions = {}
        bot.risk_manager.check_trailing_stop.return_value = (False, "")
        bot.active_decisions = {}
        self.closed = []
        bot._close_position = self._capture
        self.bot = bot

    def _capture(self, symbol, pos, price, reason, reference_price=None, exit_slippage_rate=None):
        self.closed.append({"price": float(price), "reason": reason,
                            "reference": float(price if reference_price is None else reference_price),
                            "slip_rate": exit_slippage_rate})

    def run_unit_trade(self, symbol, df5, side, entry, stop, target, t0, *,
                       leverage=None, maintenance_rate=0.01, funding_rate=0.0,
                       funding_mode="signed", liquidation_fee_rate=0.0):
        """Manage ONE contract opened at ``t0``. All money figures scale linearly with size
        (fees, slippage, planned risk, funding and the isolated-margin cap), so exit time,
        reason and R (for non-liquidation exits) do not depend on sizing.

        Legacy calls omit the keyword-only options: no funding and no liquidation.
        When ``leverage`` is given, isolated liquidation is checked on every completed bar.
        """
        cfg, bot, ex = self.cfg, self.bot, self.bot.exchange
        bt = cfg.backtest
        rm = RiskManager(cfg, clock=lambda: datetime(2026, 1, 1))
        unit_risk = abs(entry - stop) + rm.stop_costs_per_unit(entry, stop)
        entry_fee, entry_slip = entry * bt.taker_fee, entry * bt.slippage
        name = "long" if side == 1 else "short"
        entry_cost_rate = bt.taker_fee + bt.slippage
        exit_cost_rate = bt.taker_fee + bt.slippage
        liq_price = (liquidation_price(entry, side, leverage, maintenance_rate,
                                      entry_cost_rate=entry_cost_rate, exit_cost_rate=exit_cost_rate,
                                      liquidation_fee_rate=liquidation_fee_rate)
                     if leverage is not None else None)
        ex.pos = {"entryPrice": entry, "contracts": 1.0, "side": name}
        bot.position_targets = {symbol: {
            "sl": stop, "tp": target, "strategy": "trend_sr_prob", "timeframe": "5m",
            "signal_bar_open": (t0 - BAR).isoformat(),
            "journal_entry": {"planned_stop_loss_risk": unit_risk}}}
        bot.paper_trade_meta = {symbol: {"entry_fee": entry_fee, "entry_slippage": entry_slip,
                                         "entry_time": t0}}
        bot.risk_manager.open_positions = {symbol: {"entry_time": t0, "entry_price": entry}}
        self.closed.clear()
        i0 = int(df5.index.searchsorted(t0))
        if i0 >= len(df5) or df5.index[i0] != t0:
            return None

        def _finish(exit_price, reference, reason, slip, exit_time, liquidated=False):
            hold_min = (exit_time - t0).total_seconds() / 60.0
            # Match main._close_position: reference-price gross PnL, with
            # entry and exit slippage charged separately exactly once.
            gross = side * (reference - entry)
            exit_fee = reference * exit_fee_rate(bt, reason)
            if liquidated:
                exit_fee += reference * liquidation_fee_rate
            exit_slip = reference * slip
            funding = funding_cost(side, entry, funding_rate, hold_min, mode=funding_mode)
            pnl = gross - entry_fee - entry_slip - exit_fee - exit_slip - funding
            if liquidated and leverage is not None:
                # Isolated margin: losses cannot exceed the posted margin per unit.
                pnl = max(pnl, -entry / float(leverage))
            out = {"status": "closed", "exit_time": pd.Timestamp(exit_time), "reason": reason,
                   "exit_price": float(exit_price), "pnl_unit": pnl, "r": pnl / unit_risk,
                   "fees_unit": entry_fee + exit_fee, "slippage_unit": entry_slip + exit_slip,
                   "hold_min": hold_min}
            if funding_rate != 0.0:
                out["funding_unit"] = funding
            if liq_price is not None:
                out["liquidated"] = bool(liquidated)
                out["liquidation_price"] = liq_price
            return out

        for i in range(i0, len(df5)):
            self.now = (df5.index[i] + BAR).to_pydatetime()
            ex.frame = df5.iloc[max(0, i - 2): i + 1]
            row = df5.iloc[i]
            if liq_price is not None:
                minutes = max(0.0, (pd.Timestamp(self.now) - t0).total_seconds() / 60)
                accrued = funding_cost(side, 1.0, funding_rate, minutes, mode=funding_mode)
                try:
                    liq_price = liquidation_price(
                        entry, side, leverage, maintenance_rate, entry_cost_rate=entry_cost_rate,
                        exit_cost_rate=exit_cost_rate, liquidation_fee_rate=liquidation_fee_rate,
                        funding_cost_rate=accrued)
                except ValueError:
                    return _finish(float(row["open"]), float(row["open"]), "LIQUIDATION",
                                   bt.slippage, pd.Timestamp(self.now), liquidated=True)
                breached, fill, kind = liquidation_breach(
                    float(row["open"]), float(row["high"]), float(row["low"]), side, liq_price)
                # OHLC cannot establish intrabar execution order. If both
                # levels are touched, conservatively record liquidation.
                if breached:
                    return _finish(fill, fill, "LIQUIDATION", bt.slippage, pd.Timestamp(self.now),
                                   liquidated=True)
            bot.check_exits(symbol)
            if self.closed:
                c = self.closed[0]
                slip = bt.slippage if c["slip_rate"] is None else c["slip_rate"]
                return _finish(c["price"], c["reference"], c["reason"], slip,
                               pd.Timestamp(self.now), liquidated=False)
            if liq_price is not None:
                breached, fill, _kind = liquidation_breach(
                    float(row["open"]), float(row["high"]), float(row["low"]), side, liq_price)
                if breached:
                    return _finish(fill, fill, "LIQUIDATION", bt.slippage, pd.Timestamp(self.now),
                                   liquidated=True)
        return {"status": "open_at_end", "exit_time": pd.Timestamp.max, "reason": "OPEN_AT_END",
                "pnl_unit": 0.0, "r": 0.0, "fees_unit": 0.0, "slippage_unit": 0.0, "hold_min": np.nan}


# --------------------------------------------------------------------------- portfolio replay
def collect_samples(frames, whale, params, costs, start, end):
    out = []
    for sym, df in sorted(frames.items()):
        samples, _ = generate_samples(df, sym, params, costs, whale=whale, start=start, end=end)
        out += samples
    out.sort(key=lambda s: (s["decision_time"], s["symbol"]))
    return out


def _halted(trades, capital, halt):
    """True once realised balance fell halt (fraction) below its running peak. Permanent."""
    bal = peak = capital
    for tr in sorted(trades, key=lambda t: t["exit_time"]):
        if tr["status"] != "closed":
            continue
        bal += tr["pnl"]
        peak = max(peak, bal)
        if peak > 0 and (peak - bal) / peak >= halt:
            return True, tr["exit_time"]
    return False, None


def portfolio_replay(samples, accept, p_of, frames, cfg, replayer, cache, capital, params, label,
                     non_target_r=-1.0):
    """accept(sample, index) -> bool; p_of(sample, index) -> probability for sizing."""
    rm = RiskManager(cfg, clock=lambda: datetime(2026, 1, 1))
    taken, skips = [], {}
    sizing = cfg.trend_sr_sizing
    acct = getattr(cfg, "replay_accounting", None) or ReplayAccountingConfig()
    realistic = acct.active
    use_mtm = acct.use_unrealized_equity
    marked_peak = capital
    marked_halted = False
    previous = samples[0]["decision_time"] if len(samples) else None

    def skip(why):
        skips[why] = skips.get(why, 0) + 1

    for idx, s in enumerate(samples):
        t = s["decision_time"]
        from core.replay_accounting import risk_observation_times
        unpriced_path = False
        for at in risk_observation_times(frames,
                [(x["symbol"], x["exit_time"]) for x in taken if x["exit_time"] > previous],
                previous, t):
            open_at = [x for x in taken if x["entry_time"] < at < x["exit_time"]]
            balance_at = capital + sum(x["pnl"] for x in taken if x["exit_time"] <= at)
            marks_at = {x["symbol"]: mark_price_at(frames.get(x["symbol"]), at) for x in open_at}
            positions_at = [
                OpenPosition(symbol=x["symbol"], side=1 if x["side"] == "long" else -1,
                    entry_price=x["entry"], quantity=x["quantity"], leverage=x["leverage"],
                    margin=x["margin"], entry_time=x["entry_time"],
                    entry_fee=x["notional"] * cfg.backtest.taker_fee,
                    entry_slippage=x["notional"] * cfg.backtest.slippage) for x in open_at]
            snap = account_snapshot(balance_at, positions_at, marks_at,
                funding_rate=acct.funding_rate, funding_mode=acct.funding_mode, asof=at)
            if snap.unpriced_symbols:
                unpriced_path = True
                break
            marked_peak = max(marked_peak, snap.equity)
            if marked_peak > 0 and (marked_peak - snap.equity) / marked_peak >= params.drawdown_halt:
                marked_halted = True
        previous = t
        if unpriced_path:
            skip("unpriced_open_position")
            continue
        if not accept(s, idx):
            skip("model_or_random_reject")
            continue
        sym = s["symbol"]
        open_now = [x for x in taken if x["exit_time"] > t]
        closed_now = [x for x in taken if x["exit_time"] <= t]
        halted, when = _halted(closed_now, capital, params.drawdown_halt)
        if halted or marked_halted:
            skip("drawdown_halt")
            continue
        if any(x["symbol"] == sym for x in open_now):
            skip("symbol_already_open")
            continue
        if len(open_now) >= params.max_open:
            skip("max_open")
            continue
        realized_balance = capital + sum(x["pnl"] for x in closed_now)
        if open_now or use_mtm:
            marks = {}
            missing_mark = False
            for x in open_now:
                mark = mark_price_at(frames.get(x["symbol"]), t)
                if mark is None:
                    missing_mark = True
                    break
                marks[x["symbol"]] = mark
            if missing_mark:
                skip("unpriced_open_position")
                continue
            positions = [
                OpenPosition(
                    symbol=x["symbol"], side=1 if x["side"] == "long" else -1,
                    entry_price=float(x["entry"]), quantity=float(x["quantity"]),
                    leverage=float(x["leverage"]), margin=float(x["margin"]),
                    entry_time=pd.Timestamp(x["entry_time"]),
                    entry_fee=float(x["entry"]) * float(x["quantity"]) * cfg.backtest.taker_fee,
                    entry_slippage=float(x["entry"]) * float(x["quantity"]) * cfg.backtest.slippage,
                ) for x in open_now
            ]
            try:
                snapshot = account_snapshot(realized_balance, positions, marks,
                                            funding_rate=acct.funding_rate,
                                            funding_mode=acct.funding_mode, asof=t)
            except (TypeError, ValueError):
                skip("invalid_account_snapshot")
                continue
            if snapshot.unpriced_symbols:
                skip("unpriced_open_position")
                continue
            marked_peak = max(marked_peak, snapshot.equity)
            if marked_peak > 0 and (marked_peak - snapshot.equity) / marked_peak >= params.drawdown_halt:
                marked_halted = True
                skip("drawdown_halt")
                continue
            # Even legacy sizing must account for open losses in risk decisions.
            equity = snapshot.equity if use_mtm else min(realized_balance, snapshot.equity)
            used_margin = snapshot.used_margin
            used_notional = snapshot.gross_exposure
        else:
            equity = realized_balance
            marked_peak = max(marked_peak, equity)
            used_margin = sum(x["margin"] for x in open_now)
            used_notional = sum(x["notional"] for x in open_now)
        if not np.isfinite(equity) or equity <= 0:
            skip("no_equity")
            continue
        rm.current_balance = equity
        side_sig = Signal.LONG if s["side"] == 1 else Signal.SHORT
        p = float(p_of(s, idx))
        # The next 5m open is the execution reference. The signal close may
        # differ materially after a gap; use one reference throughout replay.
        entry = float(s["entry_open"])
        setup = TradeSetup(side_sig, entry, s["stop"], s["target"], p, "trend_sr_prob")
        setup.non_target_r = non_target_r
        plan = plan_entry(cfg, rm, setup)
        if not plan["allowed"]:
            reason = str(plan.get("reason"))
            if acct.simulate_liquidation and "liquidation" in reason:
                skip("liquidation_distance")
            else:
                skip("sizing_" + reason)
            continue
        if acct.simulate_liquidation:
            rate = acct.funding_rate if acct.funding_mode != "none" else 0.0
            side = s["side"]
            payable = abs(rate) if acct.funding_mode == "cost" else max(0.0, side * rate)
            reserve = payable * (cfg.risk.max_hold_time_minutes + 5.0) / 480.0
            plan = constrain_liquidation_plan(
                plan, entry=entry, stop=s["stop"], side=side,
                maintenance_rate=acct.maintenance_rate,
                entry_cost_rate=cfg.backtest.taker_fee + cfg.backtest.slippage,
                exit_cost_rate=cfg.backtest.taker_fee + cfg.backtest.slippage,
                liquidation_fee_rate=acct.liquidation_fee_rate,
                funding_reserve_rate=reserve, buffer=acct.liquidation_buffer)
            if not plan["allowed"]:
                skip("liquidation_distance")
                continue
        if used_margin + plan["margin"] > sizing.max_margin_allocation_pct * equity + 1e-9:
            skip("margin_allocation_cap")
            continue
        if use_mtm and plan["margin"] > equity - used_margin + 1e-9:
            skip("available_margin")
            continue
        if used_notional + plan["notional"] > sizing.max_gross_exposure_pct * equity + 1e-9:
            skip("gross_exposure_cap")
            continue
        call_kwargs = {}
        if acct.funding_rate != 0.0:
            call_kwargs["funding_rate"] = acct.funding_rate
            call_kwargs["funding_mode"] = acct.funding_mode
        if acct.simulate_liquidation:
            call_kwargs["leverage"] = plan["leverage"]
            call_kwargs["maintenance_rate"] = acct.maintenance_rate
            call_kwargs["liquidation_fee_rate"] = acct.liquidation_fee_rate
        key = ((sym, t, round(float(plan["leverage"]), 8))
               if acct.simulate_liquidation else (sym, t))
        if key not in cache:
            cache[key] = replayer.run_unit_trade(
                sym, frames[sym], s["side"], entry, s["stop"], s["target"], t,
                **call_kwargs)
        u = cache[key]
        if u is None:
            skip("no_entry_bar")
            continue
        q = plan["quantity"]
        trade = {
            "run": label, "symbol": sym, "side": "long" if s["side"] == 1 else "short",
            "entry_time": t, "exit_time": u["exit_time"], "status": u["status"],
            "exit_reason": u["reason"], "p": round(p, 4), "entry": entry,
            "stop": s["stop"], "target": s["target"], "exit_price": u.get("exit_price", np.nan),
            "quantity": q, "notional": plan["notional"], "margin": plan["margin"],
            "leverage": plan["leverage"], "risk_frac": plan["risk_frac"],
            "planned_risk": plan["planned_stop_risk"], "equity_at_entry": equity,
            "pnl": u["pnl_unit"] * q, "r": u["r"], "fees": u["fees_unit"] * q,
            "slippage": u["slippage_unit"] * q, "hold_min": u["hold_min"],
        }
        if realistic:
            trade["funding"] = float(u.get("funding_unit", 0.0)) * q
            trade["liquidated"] = bool(u.get("liquidated", False))
            trade["liquidation_price"] = u.get("liquidation_price", np.nan)
        taken.append(trade)
    return taken, skips


def summarize(trades, capital, skips, n_candidates, label):
    closed = [t for t in trades if t["status"] == "closed"]
    open_end = len(trades) - len(closed)
    out = {"run": label, "candidates": n_candidates, "entered": len(trades), "closed": len(closed),
           "open_at_end": open_end, "skips": dict(sorted(skips.items()))}
    if not closed:
        out.update(net_pnl=0.0, final_balance=capital)
        return out
    df = pd.DataFrame(closed).sort_values("exit_time")
    bal = capital + df["pnl"].cumsum()
    peak = np.maximum.accumulate(np.r_[capital, bal.to_numpy()])[1:]
    dd_abs = (peak - bal).max()
    dd_pct = ((peak - bal) / peak).max()
    by_sym = df.groupby("symbol")["pnl"].sum().sort_values(ascending=False)
    top2 = df["pnl"].nlargest(2).sum()
    out.update(
        win_rate=float((df["pnl"] > 0).mean()), avg_r=float(df["r"].mean()),
        net_pnl=float(df["pnl"].sum()), final_balance=float(capital + df["pnl"].sum()),
        max_drawdown_usd=float(dd_abs), max_drawdown_pct=float(dd_pct * 100),
        fees_paid=float(df["fees"].sum()), slippage_paid=float(df["slippage"].sum()),
        by_exit_reason={k: {"n": int(len(g)), "pnl": float(g["pnl"].sum()), "avg_r": float(g["r"].mean())}
                        for k, g in df.groupby("exit_reason")},
        by_symbol={k: float(v) for k, v in by_sym.items()},
        pnl_without_best_symbol=float(df["pnl"].sum() - by_sym.iloc[0]),
        pnl_without_top2_trades=float(df["pnl"].sum() - top2),
        median_hold_min=float(df["hold_min"].median()))
    if "funding" in df.columns:
        out["funding_net"] = float(df["funding"].sum())
    if "liquidated" in df.columns:
        out["liquidated_count"] = int(df["liquidated"].fillna(False).astype(bool).sum())
    return out


def write_outputs(out_dir, label, trades, summary):
    tpath = output_path(out_dir, label, "_trades.csv")
    spath = output_path(out_dir, label, "_summary.json")
    os.makedirs(os.path.dirname(tpath), exist_ok=True)
    with open(tpath, "x", encoding="utf-8", newline="") as fh:
        pd.DataFrame(trades).to_csv(fh, index=False)
    with open(spath, "x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return tpath, spath


def print_summary(s):
    print(f"\n== {s['run']} ==")
    print(f"setups {s['candidates']} | entered {s['entered']} | closed {s['closed']} | open at end {s['open_at_end']}")
    if not s["closed"]:
        print("no closed trades")
    else:
        print(f"net PnL {s['net_pnl']:.4f} | final {s['final_balance']:.4f} | win rate {s['win_rate']:.1%} | "
              f"avg R {s['avg_r']:.3f}")
        print(f"max drawdown {s['max_drawdown_usd']:.4f} ({s['max_drawdown_pct']:.2f}%) | fees {s['fees_paid']:.4f} | "
              f"slippage {s['slippage_paid']:.4f} | median hold {s['median_hold_min']:.0f} min")
        if "funding_net" in s:
            print(f"funding net (positive paid) {s['funding_net']:.4f} | liquidations {s.get('liquidated_count', 0)}")
        print(f"PnL without best symbol {s['pnl_without_best_symbol']:.4f} | without top-2 trades "
              f"{s['pnl_without_top2_trades']:.4f}")
        print("by exit reason:", {k: (v['n'], round(v['pnl'], 4)) for k, v in s["by_exit_reason"].items()})
        print("by symbol:", {k: round(v, 4) for k, v in s["by_symbol"].items()})
    print("skipped:", s["skips"])


# --------------------------------------------------------------------------- commands
def cmd_train(args):
    out = os.path.realpath(os.path.expanduser(args.out))
    if out == os.path.realpath(DEFAULT_MODEL_PATH) or os.path.exists(out):
        raise SystemExit(f"Refusing to write {args.out}: it is the live model path or already exists.")
    ensure_isolated(os.path.dirname(out) or ".")
    start, end = pd.Timestamp(args.train_start), pd.Timestamp(args.train_end)
    if start >= end:
        raise SystemExit("--train-start must be before --train-end")
    frames = load_research_window(ensure_isolated(args.data), args.symbols, start, end, search_only=True)
    whale = make_whale(args.whale, frames)
    params, costs = Params(), Costs()
    pool = complete_samples(collect_samples(frames, whale, params, costs, start, end), end, params)
    if not pool:
        raise SystemExit("no setups in the training window")
    X = np.array([s["features"] for s in pool], float)
    y = np.array([s["label"] for s in pool], float)
    model = LogisticModel().fit(X, y, min_samples=params.min_train_samples)
    non_target_r = non_target_expectation(pool)
    if not model.fitted or non_target_r is None:
        raise ValueError("Insufficient training outcomes for a fitted model")
    meta = {"kind": "replay_research", "whale": args.whale, "train_start": str(start), "train_end": str(end),
            "symbols": sorted(frames), "n_samples": int(len(y)), "hit_rate": float(y.mean()),
            "non_target_r": non_target_r, "feature_version": STRATEGY_FEATURE_VERSION}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    save_model(model, out, meta)
    print(f"setups={len(y)} hit rate={y.mean():.3f} fitted={model.fitted} whale={args.whale}")
    print(f"saved {out} (window {start} -> {end}). The live model file was not touched.")


def check_model_window(meta, args, start):
    if meta.get("train_end") is None:
        if not args.allow_unknown_window:
            raise SystemExit("model has no recorded training window; refuse to replay. Retrain with the "
                             "'train' subcommand, or pass --allow-unknown-window (results may be in-sample).")
        print("WARNING: unknown training window; results may be in-sample.", file=sys.stderr)
        return
    if pd.Timestamp(meta["train_end"]) + EMBARGO > start:
        raise SystemExit(f"replay start {start} is inside the training window + 120h embargo "
                         f"(train_end {meta['train_end']}). Pick a later --start.")
    if meta.get("whale") != args.whale:
        raise SystemExit(f"model was trained with whale={meta.get('whale')} but --whale {args.whale}")


@contextlib.contextmanager
def quiet_logging():
    """The engine logs every stale/skip warning; silence it for the run, then restore."""
    names = [""] + list(logging.root.manager.loggerDict)
    saved = {n: logging.getLogger(n).level for n in names}
    for n in names:
        logging.getLogger(n).setLevel(logging.ERROR)
    try:
        yield
    finally:
        for n, lvl in saved.items():
            logging.getLogger(n).setLevel(lvl)


def cmd_replay(args):
    import main  # noqa: F401  (create the engine's loggers first so quiet_logging covers them)
    with quiet_logging():
        _replay(args)


def _replay(args):
    out_dir = ensure_isolated(args.out)
    validate_label(args.label)
    # Check every requested output before loading a model or generating results.
    labels = []
    if args.mode in ("model", "all"):
        labels.append(f"{args.label}_model")
    if args.mode in ("random", "all"):
        labels.append(f"{args.label}_random0")
        output_path(out_dir, args.label, "_random_runs.csv")
    for label in labels:
        output_path(out_dir, label, "_trades.csv")
        output_path(out_dir, label, "_summary.json")
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    frames = load_research_window(ensure_isolated(args.data), args.symbols, start, end)
    model_path = os.path.expanduser(args.model)
    model = load_model(model_path)
    with open(model_path, encoding="utf-8") as fh:
        meta = json.load(fh).get("meta", {})
    check_model_window(meta, args, start)
    if meta.get("feature_version") != STRATEGY_FEATURE_VERSION or not np.isfinite(meta.get("non_target_r", np.nan)):
        raise ValueError("Model lacks compatible outcome metadata")
    whale = make_whale(args.whale, frames)
    params, costs = Params(), Costs()
    cfg = build_config(args)
    replayer = ExitReplayer(cfg)
    samples = complete_samples(collect_samples(frames, whale, params, costs, start, end), end, params)
    if not samples:
        raise SystemExit("no setups in the replay window (check data coverage and dates)")
    X = np.array([s["features"] for s in samples], float)
    probs = model.predict(X)
    take = np.array([decide_from_sample(s, float(p), params, meta["non_target_r"])[0]
                     for s, p in zip(samples, probs)])
    print(f"setups in window: {len(samples)} | model would take: {int(take.sum())}")
    cache, results = {}, []
    label = args.label

    if args.mode in ("model", "all"):
        trades, skips = portfolio_replay(samples, lambda s, i: take[i], lambda s, i: probs[i],
                                         frames, cfg, replayer, cache, args.capital, params, f"{label}_model",
                                         non_target_r=meta["non_target_r"])
        summ = summarize(trades, args.capital, skips, len(samples), f"{label}_model")
        print_summary(summ)
        print("files:", *write_outputs(out_dir, f"{label}_model", trades, summ))
        results.append(summ)

    if args.mode in ("random", "all"):
        pool = probs[take]
        if len(pool) == 0:
            raise SystemExit("model took no setups, so Run C has no p values to draw from")
        rate = float(take.mean())
        rows = []
        for k in range(args.random_runs):
            rng = np.random.default_rng(args.seed + k)
            pick = rng.random(len(samples)) < rate
            draw = rng.choice(pool, size=len(samples))
            trades, skips = portfolio_replay(samples, lambda s, i: pick[i], lambda s, i: draw[i],
                                             frames, cfg, replayer, cache, args.capital, params,
                                             f"{label}_random{k}", non_target_r=meta["non_target_r"])
            summ = summarize(trades, args.capital, skips, len(samples), f"{label}_random{k}")
            rows.append({"seed": args.seed + k, "entered": summ["entered"], "closed": summ["closed"],
                         "net_pnl": summ["net_pnl"], "avg_r": summ.get("avg_r", 0.0),
                         "win_rate": summ.get("win_rate", 0.0)})
            if k == 0:
                print_summary(summ)
                print("files:", *write_outputs(out_dir, f"{label}_random0", trades, summ))
        df = pd.DataFrame(rows)
        rpath = output_path(out_dir, label, "_random_runs.csv")
        with open(rpath, "x", encoding="utf-8", newline="") as fh:
            df.to_csv(fh, index=False)
        print(f"\nRun C over {len(df)} seeds (acceptance rate {rate:.1%}): net PnL mean {df.net_pnl.mean():.4f}, "
              f"min {df.net_pnl.min():.4f}, max {df.net_pnl.max():.4f}; avg R mean {df.avg_r.mean():.3f}")
        if results:
            m = results[0]["net_pnl"]
            print(f"model run net PnL {m:.4f} beats {(df.net_pnl < m).mean():.0%} of random seeds "
                  f"(a descriptive count, not a significance test)")
        print("files:", rpath)


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="fit a separate model copy on a fixed window")
    t.add_argument("--data", required=True)
    t.add_argument("--symbols", nargs="+", required=True)
    t.add_argument("--train-start", required=True)
    t.add_argument("--train-end", required=True)
    t.add_argument("--whale", choices=["none", "volume_shock"], default="none")
    t.add_argument("--out", required=True)
    r = sub.add_parser("replay", help="bar-by-bar replay with the paper engine's exits")
    r.add_argument("--data", required=True)
    r.add_argument("--symbols", nargs="+", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--start", required=True)
    r.add_argument("--end", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--label", default="run")
    r.add_argument("--mode", choices=["model", "random", "all"], default="all")
    r.add_argument("--whale", choices=["none", "volume_shock"], default="none")
    r.add_argument("--capital", type=float, default=50.0)
    r.add_argument("--early-exit-r", type=float, default=1.0)
    r.add_argument("--stagnation-hours", type=float, default=6.0)
    r.add_argument("--stagnation-band-r", type=float, default=0.25)
    r.add_argument("--hold-minutes", type=float, default=525600.0)
    r.add_argument("--maker", type=float, default=0.0002)
    r.add_argument("--taker", type=float, default=0.0005)
    r.add_argument("--slippage", type=float, default=0.0003)
    r.add_argument("--random-runs", type=int, default=20)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--realistic-accounting", action="store_true",
                   help="Enable unrealized-equity sizing and isolated liquidation simulation")
    r.add_argument("--unrealized-equity", action="store_true",
                   help="Mark open positions to the last completed 5m bar for equity/margin/exposure")
    r.add_argument("--simulate-liquidation", action="store_true",
                   help="Simulate isolated-margin liquidation on completed bars")
    r.add_argument("--funding-rate", type=float, default=0.0,
                   help="Signed funding rate per 8h, prorated over hold time (default 0)")
    r.add_argument("--funding-mode", choices=["signed", "cost", "none"], default="signed",
                   help="signed = longs pay positive rates; cost = always charge abs(rate)")
    r.add_argument("--maintenance-margin", type=float, default=0.01,
                   help="Maintenance margin rate used for liquidation distance (default 0.01)")
    r.add_argument("--liquidation-fee", type=float, default=0.0,
                   help="Liquidation fee fraction of mark notional (default 0)")
    r.add_argument("--liquidation-buffer", type=float, default=0.003,
                   help="Minimum adverse price distance between stop and liquidation (default 0.003)")
    r.add_argument("--allow-unknown-window", action="store_true")
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        {"train": cmd_train, "replay": cmd_replay}[args.cmd](args)
    except ValueError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
