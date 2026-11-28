#!/usr/bin/env python3
"""Side-by-side VRP Bull Put Spread backtest: ``vrp_walkforward.py`` vs. NautilusTrader v2.

Converts a canonical daily OPRA Parquet chain (e.g. ``data/backtest/IWM_opra_daily.parquet``)
into NautilusTrader ``Equity`` / ``OptionContract`` instruments and chronological ``QuoteTick``
streams, executes an event-driven ``Strategy`` mirroring ``vrp_walkforward.py`` (including
entry-only spread-hygiene filters, tiered index vs. mid-cap strike widths, strict vertical
no-arbitrage bounds on both entry credits and exit debits, Top-of-Book liquidity caps,
ScenarioPricer EV/ES_99 sizing, and ES_99 / credit stop-losses), and compares results.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime
import inspect
from pathlib import Path
import sys
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# Ensure project root is importable when invoked as `python scripts/run_nautilus_iwm_vrp.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# NautilusTrader v2 imports
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.execution import DefaultFillModel, PerContractFeeModel

from nautilus_trader.model import (
    AccountType,
    AssetClass,
    Currency,
    Equity,
    InstrumentId,
    Money,
    OmsType,
    OptionContract,
    OptionKind,
    OrderSide,
    Price,
    Quantity,
    QuoteTick,
    Symbol,
    TimeInForce,
    TraderId,
    Venue,
)

try:
    from nautilus_trader.trading import Strategy, StrategyConfig
except ImportError:
    from nautilus_trader.trading.strategy import Strategy, StrategyConfig

from src.backtest import vrp_walkforward as vwf
from src.common.constants import DEFAULT_RISK_FREE_RATE, NY_TZ_NAME
from src.quant.black_scholes import bsm_prices
from src.risk.calendar import default_event_calendar
from src.risk.scenario_pricer import ScenarioPricer
from src.scanner.combos import CandidateCombo, make_candidate_leg
from src.scanner.verticals import delta_targeted_verticals

NY_TZ = ZoneInfo(NY_TZ_NAME)
VENUE_STR = "OPRA"
USD = Currency.from_str("USD")


# ==============================================================================
# TIME & SYMBOL HELPERS
# ==============================================================================


def date_to_et_ns(date_str: str, hour: int = 15, minute: int = 45, second: int = 0) -> int:
    """Convert YYYY-MM-DD + US/Eastern clock time to UTC epoch nanoseconds."""
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(
        hour=hour,
        minute=minute,
        second=second,
        tzinfo=NY_TZ,
    )
    return int(dt.timestamp() * 1_000_000_000)


def make_option_symbol(underlying: str, expiry: str, right: str, strike: float) -> str:
    """Build a deterministic OCC-like option symbol string."""
    exp_compact = expiry.replace("-", "")[2:]  # YYMMDD
    strike_int = int(round(float(strike) * 1000))
    return f"{underlying.upper()}{exp_compact}{right.upper()[0]}{strike_int:08d}"


def _default_max_tob_from_vwf() -> float:
    """Read ``max_tob_participation`` default directly from ``vrp_walkforward.py``."""
    try:
        sig = inspect.signature(vwf.run_midcap_vrp_backtest)
        param = sig.parameters.get("max_tob_participation")
        if param is not None and param.default is not inspect.Parameter.empty:
            return float(param.default)
    except Exception:
        pass
    return 0.25


# ==============================================================================
# DATA -> NAUTILUS INSTRUMENTS & QUOTETICKS
# ==============================================================================


def build_instruments_and_ticks(
    df: pd.DataFrame,
    underlying: str,
    *,
    bsm_fallback_quotes: bool = False,
) -> tuple[
    Equity,
    list[OptionContract],
    list[QuoteTick],
    dict[str, pd.DataFrame],
    set[tuple[str, InstrumentId]],
]:
    """Convert a canonical daily OPRA DataFrame into Nautilus instruments and QuoteTicks."""
    venue = Venue(VENUE_STR)
    eq_sym = Symbol(underlying.upper())
    eq_id = InstrumentId(eq_sym, venue)
    equity = Equity(
        instrument_id=eq_id,
        raw_symbol=eq_sym,
        currency=USD,
        price_precision=2,
        price_increment=Price.from_str("0.01"),
        lot_size=Quantity.from_int(1),
        ts_event=0,
        ts_init=0,
    )

    # Filter to puts for Bull Put Spread comparison (keeps contract registration fast)
    puts_df = df[df["right"].astype(str).str.upper().str.startswith("P")].copy()
    puts_df["right_code"] = puts_df["right"].astype(str).str.upper().str[0]

    # Register unique put OptionContracts
    contracts: list[OptionContract] = []
    contract_ids: dict[tuple[str, str, float], InstrumentId] = {}
    first_date_str = str(puts_df["date"].min())
    activation_ns = date_to_et_ns(first_date_str, 9, 30, 0)

    unique_specs = (
        puts_df[["expiry", "right_code", "strike"]]
        .drop_duplicates()
        .sort_values(["expiry", "strike"])
    )
    for row in unique_specs.itertuples(index=False):
        exp_str = str(row.expiry)
        right_c = str(row.right_code)
        strike_val = float(row.strike)
        key = (exp_str, right_c, strike_val)

        opt_sym_str = make_option_symbol(underlying, exp_str, right_c, strike_val)
        opt_sym = Symbol(opt_sym_str)
        iid = InstrumentId(opt_sym, venue)
        contract_ids[key] = iid

        contracts.append(
            OptionContract(
                instrument_id=iid,
                raw_symbol=opt_sym,
                asset_class=AssetClass.EQUITY,
                exchange=VENUE_STR,
                underlying=underlying.upper(),
                option_kind=OptionKind.PUT if right_c == "P" else OptionKind.CALL,
                strike_price=Price.from_str(f"{strike_val:.2f}"),
                currency=USD,
                activation_ns=activation_ns,
                expiration_ns=date_to_et_ns(exp_str, 16, 0, 0),
                price_precision=2,
                price_increment=Price.from_str("0.01"),
                multiplier=Quantity.from_int(100),
                lot_size=Quantity.from_int(1),
                ts_event=0,
                ts_init=0,
            )
        )

    # Build chronological QuoteTicks: option quotes at 15:45:00 ET, underlying trigger at 15:45:01 ET
    ticks: list[QuoteTick] = []
    daily_frames: dict[str, pd.DataFrame] = {
        str(d): g.reset_index(drop=True) for d, g in df.groupby("date", sort=True)
    }
    real_quote_keys: set[tuple[str, InstrumentId]] = set()
    seen_contracts: dict[tuple[str, str, float], date] = {}

    for date_str, day_df in puts_df.groupby("date", sort=True):
        d_str = str(date_str)
        cur_dt = datetime.strptime(d_str, "%Y-%m-%d").date()
        opt_ts = date_to_et_ns(d_str, 15, 45, 0)
        trig_ts = date_to_et_ns(d_str, 15, 45, 1)
        today_keys: set[tuple[str, str, float]] = set()

        for row in day_df.itertuples(index=False):
            key = (str(row.expiry), str(row.right).upper()[0], float(row.strike))
            today_keys.add(key)
            if key not in seen_contracts:
                seen_contracts[key] = datetime.strptime(key[0], "%Y-%m-%d").date()
            iid = contract_ids[key]
            real_quote_keys.add((d_str, iid))
            bid = max(float(row.bid), 0.01)
            ask = max(float(row.ask), bid)
            bsz = max(int(row.bid_size), 1)
            asz = max(int(row.ask_size), 1)
            ticks.append(
                QuoteTick(
                    instrument_id=iid,
                    bid_price=Price.from_str(f"{bid:.2f}"),
                    ask_price=Price.from_str(f"{ask:.2f}"),
                    bid_size=Quantity.from_int(bsz),
                    ask_size=Quantity.from_int(asz),
                    ts_event=opt_ts,
                    ts_init=opt_ts,
                )
            )

        spot = float(day_df["spot"].iloc[0])
        atm_iv = float(day_df["atm_iv"].iloc[0])

        if bsm_fallback_quotes:
            missing_items: list[tuple[InstrumentId, float, int]] = []
            for key, exp_dt in seen_contracts.items():
                if key in today_keys:
                    continue
                dte = (exp_dt - cur_dt).days
                if 1 <= dte <= 45:
                    missing_items.append((contract_ids[key], key[2], dte))

            if missing_items:
                n_miss = len(missing_items)
                strikes_arr = np.array([m[1] for m in missing_items], dtype=np.float64)
                t_arr = np.array([m[2] / 365.25 for m in missing_items], dtype=np.float64)
                theos = bsm_prices(
                    np.full(n_miss, spot, dtype=np.float64),
                    strikes_arr,
                    t_arr,
                    np.full(n_miss, DEFAULT_RISK_FREE_RATE, dtype=np.float64),
                    np.full(n_miss, max(atm_iv, 0.05), dtype=np.float64),
                    np.full(n_miss, "p"),
                    q=0.0,
                )
                for (iid, _, _), theo_val in zip(missing_items, theos):
                    theo = float(theo_val) if np.isfinite(theo_val) else 0.01
                    half_sp = max(0.01, 0.02 * theo)
                    bid = max(round(theo - half_sp, 2), 0.01)
                    ask = max(round(theo + half_sp, 2), bid)
                    ticks.append(
                        QuoteTick(
                            instrument_id=iid,
                            bid_price=Price.from_str(f"{bid:.2f}"),
                            ask_price=Price.from_str(f"{ask:.2f}"),
                            bid_size=Quantity.from_int(10),
                            ask_size=Quantity.from_int(10),
                            ts_event=opt_ts,
                            ts_init=opt_ts,
                        )
                    )

        ticks.append(
            QuoteTick(
                instrument_id=eq_id,
                bid_price=Price.from_str(f"{max(spot - 0.01, 0.01):.2f}"),
                ask_price=Price.from_str(f"{spot + 0.01:.2f}"),
                bid_size=Quantity.from_int(100),
                ask_size=Quantity.from_int(100),
                ts_event=trig_ts,
                ts_init=trig_ts,
            )
        )

    return equity, contracts, ticks, daily_frames, real_quote_keys


# ==============================================================================
# OPEN SPREAD TRACKER & STRATEGY CONFIG
# ==============================================================================


@dataclass
class OpenSpreadPosition:
    entry_date: str
    expiry: str
    short_strike: float
    wing_strike: float
    short_id: InstrumentId
    wing_id: InstrumentId
    lots: int
    entry_credit_mid: float
    entry_credit_mkt: float
    es_99_per_lot_usd: float = 0.0


class NautilusIwmVrpConfig(StrategyConfig):
    """Configuration for ``NautilusIwmVrpStrategy``."""

    def __init__(
        self,
        underlying: str = "IWM",
        mode: str = "delta_targeted",
        initial_equity: float = 100_000.0,
        max_es_risk_pct: float = 0.01,
        commission_per_leg: float = 0.65,
        slippage_fraction: float = 0.20,
        exit_slippage_fraction: float = 0.20,
        profit_target_pct: float = 0.50,
        max_hold_days: int = 14,
        min_dte_exit: int = 7,
        min_vrp_spread: float = 0.02,
        min_mid_credit: float = 0.25,
        max_leg_spread_pct: float = 0.25,
        max_tob_participation: float = 0.25,
        stop_loss_es_mult: float = 1.0,
        stop_loss_credit_mult: float = 0.0,
        fill_style: str = "mid_limit",
        daily_frames: dict[str, pd.DataFrame] | None = None,
        option_ids: list[InstrumentId] | None = None,
        real_quote_keys: set[tuple[str, InstrumentId]] | None = None,
    ) -> None:
        super().__init__()
        self.underlying = underlying.upper()
        self.mode = mode
        self.initial_equity = float(initial_equity)
        self.max_es_risk_pct = float(max_es_risk_pct)
        self.commission_per_leg = float(commission_per_leg)
        self.slippage_fraction = float(slippage_fraction)
        self.exit_slippage_fraction = float(exit_slippage_fraction)
        self.profit_target_pct = float(profit_target_pct)
        self.max_hold_days = int(max_hold_days)
        self.min_dte_exit = int(min_dte_exit)
        self.min_vrp_spread = float(min_vrp_spread)
        self.min_mid_credit = float(min_mid_credit)
        self.max_leg_spread_pct = float(max_leg_spread_pct)
        self.max_tob_participation = float(max_tob_participation)
        self.stop_loss_es_mult = float(stop_loss_es_mult)
        self.stop_loss_credit_mult = float(stop_loss_credit_mult)
        self.fill_style = fill_style
        self.daily_frames = daily_frames or {}
        self.option_ids = option_ids or []
        self.real_quote_keys = real_quote_keys or set()


# ==============================================================================
# NAUTILUS EVENT-DRIVEN STRATEGY
# ==============================================================================


class NautilusIwmVrpStrategy(Strategy):
    """Event-driven NautilusTrader Strategy mirroring ``vrp_walkforward.py``."""

    def __init__(self, config: NautilusIwmVrpConfig) -> None:
        super().__init__(config=config)
        self._cfg = config
        self.daily_frames = config.daily_frames
        self.option_ids = config.option_ids
        self.real_quote_keys = config.real_quote_keys
        self.underlying_id = InstrumentId(Symbol(config.underlying), Venue(VENUE_STR))

        self.calendar = default_event_calendar()
        self.pricer = ScenarioPricer(
            n_scenarios=10_000,
            commission_per_leg=config.commission_per_leg,
            slippage_fraction=config.slippage_fraction,
            exit_slippage_fraction=None,
            seed=42,
        )

        self.open_spread: OpenSpreadPosition | None = None
        self.completed_trades: list[dict[str, Any]] = []
        self.sample_rejects: list[str] = []
        self.stats: dict[str, int] = {
            "quotes_seen": 0,
            "triggers": 0,
            "vrp_ok": 0,
            "pair_ok": 0,
            "gate_ok": 0,
            "pricer_ok": 0,
            "tob_blocked": 0,
            "tob_capped": 0,
            "quotes_missing": 0,
            "exit_quotes_stale": 0,
            "fallback_exit_marks": 0,
            "orders_submitted": 0,
            "orders_filled": 0,
            "orders_rejected": 0,
            "orders_denied": 0,
        }

    # ------------------------------------------------------------------
    # Lifecycle & Event Callbacks
    # ------------------------------------------------------------------

    def on_start(self) -> None:
        self.subscribe_quotes(self.underlying_id)
        for oid in self.option_ids:
            self.subscribe_quotes(oid)

    def on_quote(self, quote: QuoteTick) -> None:
        self.stats["quotes_seen"] += 1
        if quote.instrument_id != self.underlying_id:
            return

        self.stats["triggers"] += 1
        d_str = datetime.fromtimestamp(quote.ts_event / 1e9, tz=NY_TZ).strftime("%Y-%m-%d")
        day_df = self.daily_frames.get(d_str)
        if day_df is None or day_df.empty:
            return

        if self.open_spread is not None:
            self._manage_open_spread(d_str)
            return

        self._try_entry(d_str, day_df)

    on_quote_tick = on_quote

    def on_order_filled(self, event: Any) -> None:
        self.stats["orders_filled"] += 1

    def on_order_rejected(self, event: Any) -> None:
        self.stats["orders_rejected"] += 1

    def on_order_denied(self, event: Any) -> None:
        self.stats["orders_denied"] += 1

    # ------------------------------------------------------------------
    # Entry & Exit Logic
    # ------------------------------------------------------------------

    def _record_reject(self, msg: str) -> None:
        if len(self.sample_rejects) < 10:
            self.sample_rejects.append(msg)

    def _submit_leg(self, iid: InstrumentId, side: OrderSide, qty: int, limit_px: float | None = None) -> None:
        qty_obj = Quantity.from_int(int(qty))
        if self._cfg.fill_style == "mid_limit" and limit_px is not None:
            order = self.order_factory.limit(
                instrument_id=iid,
                order_side=side,
                quantity=qty_obj,
                price=Price.from_str(f"{max(limit_px, 0.01):.2f}"),
                time_in_force=TimeInForce.DAY,
            )
        else:
            order = self.order_factory.market(
                instrument_id=iid,
                order_side=side,
                quantity=qty_obj,
                time_in_force=TimeInForce.DAY,
            )
        self.stats["orders_submitted"] += 1
        self.submit_order(order)

    def _apply_tob_cap(self, requested_lots: int, short_row: pd.Series, wing_row: pd.Series) -> int:
        """Cap contract size to ``max_tob_participation`` of the thinner leg's Top-of-Book size."""
        cap_frac = self._cfg.max_tob_participation
        if cap_frac is None or cap_frac <= 0.0:
            return requested_lots

        short_tob = max(int(short_row.get("bid_size", 0)), 0)
        wing_tob = max(int(wing_row.get("ask_size", 0)), 0)
        min_tob = min(short_tob, wing_tob)
        max_lots = int(min_tob * cap_frac)

        if max_lots < 1:
            self.stats["tob_blocked"] += 1
            return 0
        if requested_lots > max_lots:
            self.stats["tob_capped"] += 1
            return max_lots
        return requested_lots

    def _select_entry_candidates(
        self,
        d_str: str,
        day_df: pd.DataFrame,
    ) -> tuple[str | None, int, list[tuple[pd.Series, pd.Series]]]:
        """Select target expiry slice and candidate (short_put, wing_put) pairs."""
        slice_df: pd.DataFrame | None = None
        if hasattr(vwf, "select_entry_slice"):
            try:
                slice_df = vwf.select_entry_slice(day_df)
            except TypeError:
                slice_df = None

        if slice_df is None:
            in_band = day_df[(day_df["dte"] >= 21) & (day_df["dte"] <= 45)]
            if in_band.empty:
                return None, 0, []
            exp_dtes = in_band.groupby("expiry")["dte"].first()
            best_exp = (exp_dtes - 30).abs().idxmin()
            slice_df = in_band[in_band["expiry"] == best_exp].copy()

        if slice_df.empty:
            return None, 0, []

        expiry = str(slice_df["expiry"].iloc[0])
        dte = int(slice_df["dte"].iloc[0])
        spot = float(slice_df["spot"].iloc[0])

        puts = slice_df[slice_df["right"].astype(str).str.upper().str.startswith("P")].copy()
        puts = puts[(puts["bid"] > 0.0) & (puts["ask"] >= puts["bid"])].sort_values("strike").reset_index(drop=True)
        if len(puts) < 2:
            return expiry, dte, []

        # Entry-only quote-hygiene filter: strip wide wing quotes (> max_leg_spread_pct) and extreme IV outliers
        rel_spread = (puts["ask"] - puts["bid"]) / puts["mid"].clip(lower=0.01)
        clean_puts = puts[rel_spread <= self._cfg.max_leg_spread_pct].copy()
        if "iv" in clean_puts.columns:
            clean_puts = clean_puts[(clean_puts["iv"] >= 0.03) & (clean_puts["iv"] <= 1.50)].copy()
        clean_puts = clean_puts.sort_values("strike").reset_index(drop=True)
        if len(clean_puts) < 2:
            return expiry, dte, []

        otm_puts = clean_puts[clean_puts["strike"] < spot].sort_values("strike").reset_index(drop=True)
        if len(otm_puts) < 2:
            return expiry, dte, []

        pairs: list[tuple[pd.Series, pd.Series]] = []
        if self._cfg.mode == "adjacent":
            for idx in range(len(otm_puts) - 1, 0, -1):
                short_candidate = otm_puts.iloc[idx]
                wing_candidate = otm_puts.iloc[idx - 1]
                if float(short_candidate["strike"]) > float(wing_candidate["strike"]):
                    pairs.append((short_candidate, wing_candidate))
        else:
            # Tiered width bounds: high-priced broad index ETFs (spot >= $400) use $5-$25 widths;
            # mid-priced ETFs/stocks scale down smoothly to $0.50-$2.50 min width.
            if spot >= 400.0:
                min_w_usd, min_w_pct, max_w_pct = 5.0, 0.005, 0.05
            else:
                min_w_usd = min(2.50, max(0.50, 0.04 * spot))
                min_w_pct, max_w_pct = 0.04, 0.12

            puts_dicts: list[dict[str, Any]] = []
            for _, row in clean_puts.iterrows():
                d = dict(row)
                iv_val = float(row.get("iv", 0.35))
                d.setdefault("raw_iv", iv_val)
                d.setdefault("svi_iv", iv_val)
                d.setdefault("vega", 0.5)
                d.setdefault("edge_to_half_spread", 0.0)
                d.setdefault("open_interest", 100)
                puts_dicts.append(d)

            dt_pairs = delta_targeted_verticals(
                puts_dicts,
                [],
                spot=spot,
                short_delta_range=(0.15, 0.30),
                min_width_usd=min_w_usd,
                min_width_pct_spot=min_w_pct,
                max_width_pct_spot=max_w_pct,
                min_mid_credit=self._cfg.min_mid_credit,
                ttm_days=float(dte),
            )
            strike_map = {float(r["strike"]): r for _, r in clean_puts.iterrows()}
            for dt_pair in dt_pairs:
                s_row = strike_map.get(float(dt_pair.short["strike"]))
                w_row = strike_map.get(float(dt_pair.long["strike"]))
                if s_row is not None and w_row is not None:
                    pairs.append((s_row, w_row))

        return expiry, dte, pairs

    def _try_entry(self, d_str: str, day_df: pd.DataFrame) -> None:
        spot = float(day_df["spot"].iloc[0])
        rv_20d = float(day_df["rv_20d"].iloc[0])
        atm_iv = float(day_df["atm_iv"].iloc[0])

        cur_dt = datetime.strptime(d_str, "%Y-%m-%d").date()
        if hasattr(self.calendar, "is_blackout"):
            try:
                if self.calendar.is_blackout(cur_dt):
                    return
            except Exception:
                pass

        if not np.isfinite(atm_iv) or not np.isfinite(rv_20d) or (atm_iv - rv_20d) < self._cfg.min_vrp_spread:
            return
        self.stats["vrp_ok"] += 1

        expiry, dte, pairs = self._select_entry_candidates(d_str, day_df)
        if not pairs or expiry is None:
            return
        self.stats["pair_ok"] += 1

        best_choice: tuple[float, pd.Series, pd.Series, int, float] | None = None

        for short_row, wing_row in pairs:
            short_k = float(short_row["strike"])
            wing_k = float(wing_row["strike"])
            width = short_k - wing_k
            short_mid = float(short_row["mid"])
            wing_mid = float(wing_row["mid"])
            mid_credit = short_mid - wing_mid

            # Pre-trade credit, quote, and vertical no-arbitrage gate (credit < 85% of width)
            gate_reasons: list[str] = []
            if mid_credit <= self._cfg.min_mid_credit:
                gate_reasons.append(f"LOW_MID_CREDIT({mid_credit:.2f} <= {self._cfg.min_mid_credit:.2f})")
            if width <= 0.0 or mid_credit > 0.85 * width:
                gate_reasons.append(f"ARB_VIOLATION_CREDIT({mid_credit:.2f} > 0.85*{width:.2f})")
            if float(short_row["bid"]) <= 0.0 or float(wing_row["ask"]) <= 0.0:
                gate_reasons.append("ZERO_QUOTE")
            if gate_reasons:
                self._record_reject(f"{d_str} GATE_REJECT: {gate_reasons}")
                continue
            self.stats["gate_ok"] += 1

            short_iid = InstrumentId(
                Symbol(make_option_symbol(self._cfg.underlying, expiry, "P", short_k)),
                Venue(VENUE_STR),
            )
            wing_iid = InstrumentId(
                Symbol(make_option_symbol(self._cfg.underlying, expiry, "P", wing_k)),
                Venue(VENUE_STR),
            )

            short_leg = make_candidate_leg(
                {
                    "instrument_id": str(short_iid),
                    "strike": short_k,
                    "right": "P",
                    "bid": float(short_row["bid"]),
                    "ask": float(short_row["ask"]),
                    "mid": short_mid,
                    "iv": float(short_row["iv"]),
                    "ttm_days": float(dte),
                },
                side=-1,
                qty=1,
            )
            wing_leg = make_candidate_leg(
                {
                    "instrument_id": str(wing_iid),
                    "strike": wing_k,
                    "right": "P",
                    "bid": float(wing_row["bid"]),
                    "ask": float(wing_row["ask"]),
                    "mid": wing_mid,
                    "iv": float(wing_row["iv"]),
                    "ttm_days": float(dte),
                },
                side=+1,
                qty=1,
            )

            combo = CandidateCombo(
                name=f"{self._cfg.underlying} {short_k:g}/{wing_k:g}P",
                strategy_type="BULL_PUT_SPREAD",
                underlying=self._cfg.underlying,
                spot=spot,
                forward=spot,
                ttm_days=float(dte),
                risk_free_rate=DEFAULT_RISK_FREE_RATE,
                dividend_yield=0.0,
                legs=[short_leg, wing_leg],
                net_credit=round(mid_credit, 4),
                max_width=round(width, 4),
            )

            assessment = self.pricer.evaluate_combo(
                combo,
                realized_vol_p=rv_20d,
                horizon_days=min(float(self._cfg.max_hold_days), float(dte)),
                sleeve_equity_usd=self._cfg.initial_equity,
                max_es_risk_pct=self._cfg.max_es_risk_pct,
            )
            if not assessment.approved:
                self._record_reject(
                    f"{d_str} PRICER_REJECT {short_k:g}/{wing_k:g}P "
                    f"ev={assessment.net_ev_usd:.2f} fric={assessment.friction_cost_usd:.2f} "
                    f"es99={assessment.es_99_usd:.2f}"
                )
                continue

            if best_choice is None or assessment.net_ev_usd > best_choice[0]:
                best_choice = (
                    assessment.net_ev_usd,
                    short_row,
                    wing_row,
                    int(assessment.recommended_contracts),
                    abs(float(assessment.es_99_usd)),
                )

        if best_choice is None:
            return

        _, short_row, wing_row, rec_lots, es_99_abs_lot = best_choice
        self.stats["pricer_ok"] += 1

        lots = self._apply_tob_cap(rec_lots, short_row, wing_row)
        if lots < 1:
            return

        short_k = float(short_row["strike"])
        wing_k = float(wing_row["strike"])
        width = short_k - wing_k
        short_id = InstrumentId(
            Symbol(make_option_symbol(self._cfg.underlying, expiry, "P", short_k)),
            Venue(VENUE_STR),
        )
        wing_id = InstrumentId(
            Symbol(make_option_symbol(self._cfg.underlying, expiry, "P", wing_k)),
            Venue(VENUE_STR),
        )

        short_qt = self.cache.quote(short_id)
        wing_qt = self.cache.quote(wing_id)
        if short_qt is None or wing_qt is None:
            self.stats["quotes_missing"] += 1
            return

        short_mid = 0.5 * (float(short_qt.bid_price) + float(short_qt.ask_price))
        wing_mid = 0.5 * (float(wing_qt.bid_price) + float(wing_qt.ask_price))
        entry_credit_mid = min(max(short_mid - wing_mid, 0.0), width)
        entry_credit_mkt = min(max(float(short_qt.bid_price) - float(wing_qt.ask_price), 0.0), width)

        self._submit_leg(short_id, OrderSide.SELL, lots, limit_px=short_mid)
        self._submit_leg(wing_id, OrderSide.BUY, lots, limit_px=wing_mid)

        self.open_spread = OpenSpreadPosition(
            entry_date=d_str,
            expiry=expiry,
            short_strike=short_k,
            wing_strike=wing_k,
            short_id=short_id,
            wing_id=wing_id,
            lots=lots,
            entry_credit_mid=entry_credit_mid,
            entry_credit_mkt=entry_credit_mkt,
            es_99_per_lot_usd=es_99_abs_lot,
        )

    def _manage_open_spread(self, d_str: str) -> None:
        pos = self.open_spread
        if pos is None:
            return

        short_qt = self.cache.quote(pos.short_id)
        wing_qt = self.cache.quote(pos.wing_id)
        if short_qt is None or wing_qt is None:
            self.stats["quotes_missing"] += 1
            return

        expected_opt_ts = date_to_et_ns(d_str, 15, 45, 0)
        if short_qt.ts_event != expected_opt_ts or wing_qt.ts_event != expected_opt_ts:
            self.stats["exit_quotes_stale"] += 1
            return

        used_fallback = (
            (d_str, pos.short_id) not in self.real_quote_keys
            or (d_str, pos.wing_id) not in self.real_quote_keys
        )
        if used_fallback:
            self.stats["fallback_exit_marks"] += 1

        width = max(pos.short_strike - pos.wing_strike, 0.01)
        short_mid = 0.5 * (float(short_qt.bid_price) + float(short_qt.ask_price))
        wing_mid = 0.5 * (float(wing_qt.bid_price) + float(wing_qt.ask_price))
        # Enforce vertical spread payoff bound: exit debit cannot exceed strike width
        exit_debit_mid = min(max(short_mid - wing_mid, 0.0), width)
        exit_debit_mkt = min(max(float(short_qt.ask_price) - float(wing_qt.bid_price), 0.0), width)

        cur_dt = datetime.strptime(d_str, "%Y-%m-%d").date()
        entry_dt = datetime.strptime(pos.entry_date, "%Y-%m-%d").date()
        exp_dt = datetime.strptime(pos.expiry, "%Y-%m-%d").date()
        hold_days = (cur_dt - entry_dt).days
        rem_dte = (exp_dt - cur_dt).days

        unrealized_loss_usd = max(exit_debit_mid - pos.entry_credit_mid, 0.0) * 100.0 * pos.lots
        es_stop_usd = (
            self._cfg.stop_loss_es_mult * pos.es_99_per_lot_usd * pos.lots
            if self._cfg.stop_loss_es_mult > 0.0 and pos.es_99_per_lot_usd > 0.0
            else 0.0
        )

        reason: str | None = None
        if exit_debit_mid <= pos.entry_credit_mid * (1.0 - self._cfg.profit_target_pct):
            reason = "PROFIT_TARGET"
        elif es_stop_usd > 0.0 and unrealized_loss_usd >= es_stop_usd:
            reason = "STOP_LOSS_ES99"
        elif (
            self._cfg.stop_loss_credit_mult > 0.0
            and exit_debit_mid >= pos.entry_credit_mid * self._cfg.stop_loss_credit_mult
        ):
            reason = "STOP_LOSS_CREDIT"
        elif hold_days >= self._cfg.max_hold_days or rem_dte <= self._cfg.min_dte_exit:
            reason = "TIME_STOP"

        if reason is None:
            return

        self._submit_leg(pos.short_id, OrderSide.BUY, pos.lots, limit_px=short_mid)
        self._submit_leg(pos.wing_id, OrderSide.SELL, pos.lots, limit_px=wing_mid)

        entry_px = pos.entry_credit_mid if self._cfg.fill_style == "mid_limit" else pos.entry_credit_mkt
        exit_px = exit_debit_mid if self._cfg.fill_style == "mid_limit" else exit_debit_mkt
        round_trip_comm = 4.0 * self._cfg.commission_per_leg * pos.lots
        est_pnl = (entry_px - exit_px) * 100.0 * pos.lots - round_trip_comm

        self.completed_trades.append(
            {
                "entry_date": pos.entry_date,
                "exit_date": d_str,
                "expiry": pos.expiry,
                "strikes": f"{pos.short_strike:g}P/{pos.wing_strike:g}P",
                "lots": pos.lots,
                "entry_credit_mkt": round(entry_px, 2),
                "exit_debit_mkt": round(exit_px, 2),
                "hold_days": hold_days,
                "reason": reason,
                "mark_src": "BSM_FALLBACK" if used_fallback else "OPRA",
                "est_net_pnl_usd": round(est_pnl, 2),
            }
        )
        self.open_spread = None


# ==============================================================================
# COMPARISON RUNNER & TEARSHEET WRITER
# ==============================================================================


def _run_vwf_reference(df: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    """Invoke ``vrp_walkforward.run_midcap_vrp_backtest`` with matching CLI parameters."""
    sig = inspect.signature(vwf.run_midcap_vrp_backtest)
    candidate_kwargs: dict[str, Any] = {
        "symbol": args.symbol,
        "use_delta_targeted": args.mode == "delta_targeted",
        "passive_touch_fill_prob": args.fill_prob,
        "exit_slippage_frac": args.exit_slippage,
        "max_tob_participation": args.max_tob_participation,
        "sleeve_equity_usd": args.initial_equity,
        "commission_per_lot": args.commission * 4.0,
    }
    accepted = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    res = vwf.run_midcap_vrp_backtest(df, **accepted)
    if isinstance(res, dict):
        return res
    if hasattr(res, "__dict__"):
        return dict(vars(res))
    return {}


def _write_tearsheet(engine: BacktestEngine, trades_df: pd.DataFrame, out_path: Path) -> None:
    """Export Nautilus HTML tearsheet (falling back to a clean summary HTML report)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from nautilus_trader.analysis.tearsheet import create_tearsheet

        create_tearsheet(engine=engine, output_path=str(out_path))
        return
    except Exception:
        pass

    html_table = trades_df.to_html(index=False) if not trades_df.empty else "<p>No completed spreads.</p>"
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Nautilus IWM VRP Tearsheet</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;background:#0f172a;color:#e2e8f0;}"
        "table{border-collapse:collapse;width:100%;}th,td{border:1px solid #334155;padding:8px;text-align:right;}"
        "th{background:#1e293b;}</style></head><body>"
        f"<h1>NautilusTrader IWM VRP Backtest Tearsheet</h1>{html_table}</body></html>"
    )
    out_path.write_text(html, encoding="utf-8")


def _extract_nautilus_metrics(
    engine: BacktestEngine,
    venue: Venue,
    initial_equity: float,
    strategy: NautilusIwmVrpStrategy,
    trades_df: pd.DataFrame,
) -> tuple[int, int, float]:
    """Extract (leg_fills, leg_positions, ending_equity) across Nautilus v1 and v2 APIs."""
    reporter = getattr(engine, "trader", engine)

    n_fills: int | None = None
    for fn_name in ("generate_order_fills_report", "generate_fills_report"):
        fn = getattr(reporter, fn_name, None)
        if callable(fn):
            try:
                fills_df = fn()
                if fills_df is not None:
                    n_fills = len(fills_df)
                    break
            except Exception:
                pass
    if n_fills is None:
        n_fills = int(strategy.stats.get("orders_filled", 0))

    n_positions: int | None = None
    pos_fn = getattr(reporter, "generate_positions_report", None)
    if callable(pos_fn):
        try:
            positions_df = pos_fn()
            if positions_df is not None:
                n_positions = len(positions_df)
        except Exception:
            pass
    if n_positions is None and hasattr(engine, "cache"):
        try:
            n_positions = len(engine.cache.positions())
        except Exception:
            pass
    if n_positions is None:
        n_positions = len(trades_df) * 2

    end_equity: float | None = None
    acct_fn = getattr(reporter, "generate_account_report", None)
    if callable(acct_fn):
        try:
            account_df = acct_fn(venue)
            if account_df is not None and not account_df.empty and "total" in account_df.columns:
                end_equity = float(account_df["total"].iloc[-1])
        except Exception:
            pass

    if end_equity is None and hasattr(engine, "get_result"):
        try:
            bt_res = engine.get_result()
            stats_pnls = getattr(bt_res, "stats_pnls", None) or {}
            usd_stats = stats_pnls.get("USD", {})
            if "PnL (total)" in usd_stats:
                end_equity = float(initial_equity) + float(usd_stats["PnL (total)"])
        except Exception:
            pass

    if end_equity is None and hasattr(engine, "cache"):
        try:
            acct = engine.cache.account_for_venue(venue)
            if acct is not None:
                bal = acct.balance_total(USD)
                if bal is not None:
                    end_equity = float(bal.as_double())
        except Exception:
            pass

    if end_equity is None:
        est_total = float(trades_df["est_net_pnl_usd"].sum()) if not trades_df.empty else 0.0
        end_equity = float(initial_equity) + est_total

    return n_fills, n_positions, end_equity


def run_comparison(args: argparse.Namespace) -> None:
    parquet_path = Path(args.parquet)
    df = pd.read_parquet(parquet_path)
    n_dates = int(df["date"].nunique())
    print(f"Loaded {parquet_path} ({len(df):,} rows, {n_dates} dates)")

    equity, contracts, ticks, daily_frames, real_quote_keys = build_instruments_and_ticks(
        df, args.symbol, bsm_fallback_quotes=args.bsm_fallback_quotes
    )
    print(f"Registered 1 equity + {len(contracts):,} put contracts | {len(ticks):,} QuoteTicks")

    engine = BacktestEngine(config=BacktestEngineConfig(trader_id=TraderId("VRP-BT-01")))
    engine.add_venue(
        venue=Venue(VENUE_STR),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=USD,
        starting_balances=[Money(args.initial_equity, USD)],
        fee_model=PerContractFeeModel(commission=Money(args.commission, USD)),
        fill_model=DefaultFillModel(prob_fill_on_limit=args.fill_prob, prob_slippage=0.0, random_seed=42),
    )
    engine.add_instrument(equity)
    for contract in contracts:
        engine.add_instrument(contract)
    engine.add_data(ticks)

    strat_cfg = NautilusIwmVrpConfig(
        underlying=args.symbol,
        mode=args.mode,
        initial_equity=args.initial_equity,
        commission_per_leg=args.commission,
        slippage_fraction=args.entry_slippage,
        exit_slippage_fraction=args.exit_slippage,
        max_leg_spread_pct=args.max_leg_spread_pct,
        max_tob_participation=args.max_tob_participation,
        stop_loss_es_mult=args.stop_loss_es_mult,
        stop_loss_credit_mult=args.stop_loss_credit_mult,
        fill_style=args.fill_style,
        daily_frames=daily_frames,
        option_ids=[c.id for c in contracts],
        real_quote_keys=real_quote_keys,
    )
    strategy = NautilusIwmVrpStrategy(config=strat_cfg)
    engine.add_strategy(strategy)
    engine.run()

    trades_df = pd.DataFrame(strategy.completed_trades)
    naut_leg_fills, naut_leg_positions, naut_end_equity = _extract_nautilus_metrics(
        engine=engine,
        venue=Venue(VENUE_STR),
        initial_equity=args.initial_equity,
        strategy=strategy,
        trades_df=trades_df,
    )
    naut_spreads = len(trades_df)
    naut_avg_pnl = (naut_end_equity - args.initial_equity) / naut_spreads if naut_spreads > 0 else 0.0

    vwf_res = _run_vwf_reference(df, args)
    vwf_spreads = int(vwf_res.get("completed_trades", vwf_res.get("n_trades", 0)))
    vwf_end_equity = float(
        vwf_res.get(
            "ending_equity",
            args.initial_equity + float(vwf_res.get("total_net_pnl_usd", 0.0)),
        )
    )
    vwf_avg_pnl = (vwf_end_equity - args.initial_equity) / vwf_spreads if vwf_spreads > 0 else 0.0

    print()
    print("=" * 78)
    print(
        f"  SIDE-BY-SIDE COMPARISON: {args.symbol} "
        f"({args.mode}, fill_prob={args.fill_prob}, entry_slip={args.entry_slippage}, "
        f"max_sprd={args.max_leg_spread_pct}, max_tob={args.max_tob_participation})"
    )
    print("=" * 78)
    print(f"{'Metric':<30} | {'vrp_walkforward.py':>20} | {'Nautilus Engine':>20}")
    print("-" * 78)
    print(f"{'Completed Spreads':<30} | {vwf_spreads:>20d} | {naut_spreads:>20d}")
    print(f"{'Nautilus Leg Fills':<30} | {'n/a':>20} | {naut_leg_fills:>20d}")
    print(f"{'Nautilus Leg Positions':<30} | {'n/a':>20} | {naut_leg_positions:>20d}")
    print(f"{'Avg Net P&L / Spread ($)':<30} | {vwf_avg_pnl:>20.2f} | {naut_avg_pnl:>20.2f}")
    print(f"{'Ending Account Total ($)':<30} | {vwf_end_equity:>20.2f} | {naut_end_equity:>20.2f}")
    print("=" * 78)

    vwf_exits = vwf_res.get("exits_by_reason", {})
    vwf_fb = vwf_res.get("fallback_exit_marks", "n/a")
    vwf_fric = vwf_res.get("total_friction_usd", 0.0)
    print(
        f"vrp_walkforward.py Extras: exits={vwf_exits} | "
        f"fallback_exit_marks={vwf_fb} | total_friction_usd={float(vwf_fric):.2f}"
    )
    print(f"Nautilus Strategy Funnel: {strategy.stats}")

    if strategy.sample_rejects:
        print("Sample Gate/Pricer Rejects:")
        for r in strategy.sample_rejects[:5]:
            print(f"- {r}")

    print("\nNautilus Completed Spread Trades:")
    if not trades_df.empty:
        print(trades_df.to_string(index=False))
    else:
        print("(none)")

    tearsheet_path = Path(args.tearsheet)
    _write_tearsheet(engine, trades_df, tearsheet_path)
    print(f"\nWrote Nautilus HTML tearsheet -> {tearsheet_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Side-by-side IWM VRP backtest comparison: vrp_walkforward.py vs NautilusTrader."
    )
    parser.add_argument("--parquet", default="data/backtest/IWM_opra_daily.parquet")
    parser.add_argument("--symbol", default="IWM")
    parser.add_argument("--mode", choices=["adjacent", "delta_targeted"], default="delta_targeted")
    parser.add_argument("--initial-equity", type=float, default=100_000.0)
    parser.add_argument("--commission", type=float, default=0.65)
    parser.add_argument("--fill-prob", type=float, default=1.0)
    parser.add_argument("--entry-slippage", type=float, default=0.20)
    parser.add_argument("--exit-slippage", type=float, default=0.20)
    parser.add_argument("--max-leg-spread-pct", type=float, default=0.25)
    parser.add_argument(
        "--max-tob-participation",
        type=float,
        default=_default_max_tob_from_vwf(),
        help="Max fraction of thinner leg TOB size to trade (defaults to vrp_walkforward.py default)",
    )
    parser.add_argument(
        "--stop-loss-es-mult",
        type=float,
        default=1.0,
        help="Close spread when unrealized loss >= mult * |ES_99| * lots (0 = disabled)",
    )
    parser.add_argument(
        "--stop-loss-credit-mult",
        type=float,
        default=0.0,
        help="Close spread when exit debit >= mult * entry credit (0 = disabled)",
    )
    parser.add_argument("--fill-style", choices=["market", "mid_limit"], default="mid_limit")
    parser.add_argument(
        "--bsm-fallback-quotes",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Synthesize BSM fallback QuoteTicks for missing exit-day quotes (default: False = pure OPRA)",
    )
    parser.add_argument("--tearsheet", default="logs/nautilus_iwm_vrp_tearsheet.html")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_comparison(args)


if __name__ == "__main__":
    main()