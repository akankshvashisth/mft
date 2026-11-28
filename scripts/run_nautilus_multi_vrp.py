#!/usr/bin/env python3
"""Cross-sectional VRP Bull Put Spread batch runner across multiple OPRA Parquet chains.

Discovers all ``*_opra_daily.parquet`` files in ``--data-dir`` (or an explicit ``--symbols``
list accepting space-separated or comma-separated tickers), runs both ``vrp_walkforward.py``
and the verified NautilusTrader v2 event-driven backtest engine on each symbol, and prints
a consolidated cross-sectional summary table.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.execution import DefaultFillModel, PerContractFeeModel
from nautilus_trader.model import AccountType, Money, OmsType, TraderId, Venue

from scripts.run_nautilus_iwm_vrp import (
    NautilusIwmVrpConfig,
    NautilusIwmVrpStrategy,
    USD,
    VENUE_STR,
    _default_max_tob_from_vwf,
    _extract_nautilus_metrics,
    _run_vwf_reference,
    build_instruments_and_ticks,
)


def normalize_symbols(raw_symbols: list[str] | str | None) -> list[str] | None:
    """Normalize space-separated and/or comma-separated symbol arguments."""
    if not raw_symbols:
        return None
    items = [raw_symbols] if isinstance(raw_symbols, str) else list(raw_symbols)
    cleaned = [tok.strip().upper() for item in items for tok in item.split(",") if tok.strip()]
    return cleaned or None


def discover_parquet_files(data_dir: Path, symbols: list[str] | None) -> list[tuple[str, Path]]:
    """Return sorted ``(SYMBOL, parquet_path)`` pairs from ``data_dir``."""
    found: dict[str, Path] = {}
    for p in sorted(data_dir.glob("*_opra_daily.parquet")):
        sym = p.name.replace("_opra_daily.parquet", "").upper()
        found[sym] = p

    if symbols:
        pairs: list[tuple[str, Path]] = []
        for raw in symbols:
            sym = raw.strip().upper()
            if not sym:
                continue
            path = found.get(sym, data_dir / f"{sym}_opra_daily.parquet")
            if path.exists():
                pairs.append((sym, path))
            else:
                print(f"[WARN] Missing Parquet for {sym}: {path}")
        return pairs

    return sorted(found.items())


def evaluate_symbol(sym: str, parquet_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Run both vrp_walkforward.py and NautilusTrader v2 on one symbol's OPRA Parquet."""
    df = pd.read_parquet(parquet_path)
    n_dates = int(df["date"].nunique())
    avg_spot = float(df["spot"].mean()) if not df.empty else 0.0
    avg_vrp = float((df["atm_iv"] - df["rv_20d"]).mean()) if not df.empty else 0.0

    # Keep all real OPRA quotes in ticks (max_exit_spread_pct filters corrupted prints without starving exits)
    equity, contracts, ticks, daily_frames, real_quote_keys = build_instruments_and_ticks(
        df, sym, bsm_fallback_quotes=args.bsm_fallback_quotes
    )

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId(f"VRP-{sym}"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        )
    )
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
        underlying=sym,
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
    _, _, naut_end_equity = _extract_nautilus_metrics(
        engine=engine,
        venue=Venue(VENUE_STR),
        initial_equity=args.initial_equity,
        strategy=strategy,
        trades_df=trades_df,
    )
    naut_spreads = len(trades_df)
    naut_pnl = naut_end_equity - args.initial_equity
    naut_win_rate = (
        float((trades_df["est_net_pnl_usd"] > 0.0).mean()) * 100.0 if naut_spreads > 0 else 0.0
    )

    sym_args = argparse.Namespace(**{**vars(args), "symbol": sym})
    vwf_res = _run_vwf_reference(df, sym_args)
    vwf_spreads = int(vwf_res.get("completed_trades", vwf_res.get("n_trades", 0)))
    vwf_end_equity = float(
        vwf_res.get("ending_equity", args.initial_equity + float(vwf_res.get("total_net_pnl_usd", 0.0)))
    )
    vwf_pnl = vwf_end_equity - args.initial_equity

    return {
        "symbol": sym,
        "dates": n_dates,
        "avg_spot": round(avg_spot, 2),
        "avg_vrp_pct": round(avg_vrp * 100.0, 2),
        "vwf_trades": vwf_spreads,
        "vwf_net_pnl": round(vwf_pnl, 2),
        "naut_trades": naut_spreads,
        "naut_win_pct": round(naut_win_rate, 1),
        "naut_net_pnl": round(naut_pnl, 2),
        "tob_blocked": int(strategy.stats["tob_blocked"]),
        "tob_capped": int(strategy.stats["tob_capped"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run cross-sectional VRP backtest across all OPRA Parquet files."
    )
    parser.add_argument("--data-dir", default="data/backtest")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Space- or comma-separated symbols (default: all *_opra_daily.parquet in --data-dir)",
    )
    parser.add_argument("--mode", choices=["adjacent", "delta_targeted"], default="delta_targeted")
    parser.add_argument("--initial-equity", type=float, default=100_000.0)
    parser.add_argument("--commission", type=float, default=0.65)
    parser.add_argument("--fill-prob", type=float, default=1.0)
    parser.add_argument("--entry-slippage", type=float, default=0.20)
    parser.add_argument("--exit-slippage", type=float, default=0.20)
    parser.add_argument(
        "--max-leg-spread-pct",
        type=float,
        default=0.25,
        help="Max relative bid-ask spread ((ask-bid)/mid) allowed for new entry legs",
    )
    parser.add_argument("--max-tob-participation", type=float, default=_default_max_tob_from_vwf())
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
    parser.add_argument("--out-csv", default="logs/nautilus_multi_vrp_summary.csv")
    args = parser.parse_args()

    sym_list = normalize_symbols(args.symbols)
    targets = discover_parquet_files(Path(args.data_dir), sym_list)
    if not targets:
        print(f"No *_opra_daily.parquet files found in {args.data_dir}")
        return

    rows: list[dict[str, Any]] = []
    for sym, path in targets:
        print(f"Running {sym} ({path})...")
        rows.append(evaluate_symbol(sym, path, args))

    summary_df = pd.DataFrame(rows)
    print("\n" + "=" * 96)
    print(
        f"  CROSS-SECTIONAL VRP SUMMARY ({args.mode}, fill_style={args.fill_style}, "
        f"max_sprd={args.max_leg_spread_pct:.2f}, max_tob={args.max_tob_participation})"
    )
    print("=" * 96)
    print(summary_df.to_string(index=False))
    print("-" * 96)
    print(
        f"POOLED TOTALS | VWF Trades={summary_df['vwf_trades'].sum()} "
        f"VWF Net P&L=${summary_df['vwf_net_pnl'].sum():.2f} | "
        f"Nautilus Trades={summary_df['naut_trades'].sum()} "
        f"Nautilus Net P&L=${summary_df['naut_net_pnl'].sum():.2f}"
    )

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    print(f"Saved summary CSV -> {out_path}")


if __name__ == "__main__":
    main()