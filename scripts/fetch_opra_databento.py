#!/usr/bin/env python3
"""Cost-safe Databento OPRA.PILLAR + EQUS.MINI downloader and canonical Parquet builder.

Key reliability & cost-saving design:
1. Pulls single-day (24h) OPRA ``definition`` snapshots spaced every ~21 calendar days
   across ``[start, end)`` and drops timestamp columns before passing to
   ``build_opra_backtest_chain()`` so dense index chains (SPY, QQQ, SPX) never trigger
   Databento 504 gateway timeouts and merge cleanly across 100% of trading days.
2. Pulls only the 16-minute ``[15:30, 15:46)`` ET ``cbbo-1m`` snapshot window per trading
   day (resumable per-day ``.dbn.zst`` cache), cutting OPRA spend by ~95% and preventing OOMs.
3. Enforces a free ``metadata.get_cost()`` dry-run check before downloading unless ``--confirm``
   is passed and total estimated spend is within ``--max-cost-usd``.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import databento as db
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.constants import NY_TZ_NAME
from src.data.opra_chain_builder import build_opra_backtest_chain

NY_TZ = ZoneInfo(NY_TZ_NAME)
DEFAULT_RAW_DIR = Path("data/databento/opra")
DEFAULT_OUT_DIR = Path("data/backtest")


def _trading_days(start: str, end: str) -> list[str]:
    """Return weekday ISO dates in [start, end) (used as a fallback when equity bars are not yet cached)."""
    bdays = pd.bdate_range(start=start, end=end, inclusive="left")
    return [d.strftime("%Y-%m-%d") for d in bdays]


def _trading_days_from_bars(bars_df: pd.DataFrame, start: str, end: str) -> list[str]:
    """Extract exact NYSE trading dates in [start, end) from underlying daily bars (skips US holidays)."""
    if bars_df.empty:
        return []
    if "date" in bars_df.columns:
        dts = pd.to_datetime(bars_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    elif isinstance(bars_df.index, pd.DatetimeIndex):
        idx = bars_df.index
        # Daily EQUS.MINI bars are timestamped at midnight UTC; keep UTC calendar date
        dts = idx.strftime("%Y-%m-%d") if idx.tz is None else idx.tz_convert("UTC").strftime("%Y-%m-%d")
    elif "ts_event" in bars_df.columns:
        dts = pd.to_datetime(bars_df["ts_event"].astype("int64"), unit="ns", utc=True).dt.strftime("%Y-%m-%d")
    else:
        return []
    return sorted({str(d) for d in dts.dropna() if start <= str(d) < end})


def _snap_to_weekday(d: date, min_d: date, max_exclusive_d: date) -> date:
    """Shift Saturday/Sunday dates onto a weekday inside [min_d, max_exclusive_d)."""
    if d.weekday() == 5:  # Saturday -> Monday
        shifted = d + timedelta(days=2)
    elif d.weekday() == 6:  # Sunday -> Monday
        shifted = d + timedelta(days=1)
    else:
        shifted = d

    if shifted >= max_exclusive_d:
        # Step back to Friday if shifting forward overshoots end bound
        shifted = d - timedelta(days=1 if d.weekday() == 5 else (2 if d.weekday() == 6 else 0))
    return max(shifted, min_d)


def _definition_snapshot_dates(start: str, end: str, step_days: int = 21) -> list[tuple[str, str]]:
    """Return 1-day weekday (start_d, next_d) windows spaced every ``step_days`` across [start, end)."""
    s_dt = datetime.strptime(start, "%Y-%m-%d").date()
    e_dt = datetime.strptime(end, "%Y-%m-%d").date()
    cur = s_dt
    windows: list[tuple[str, str]] = []
    while cur < e_dt:
        snap_d = _snap_to_weekday(cur, s_dt, e_dt)
        windows.append((snap_d.isoformat(), (snap_d + timedelta(days=1)).isoformat()))
        cur += timedelta(days=step_days)
    # Always include a weekday snapshot near the final week so late-listed weekly expiries are covered
    last_snap = _snap_to_weekday(e_dt - timedelta(days=4), s_dt, e_dt)
    if last_snap > s_dt and all(abs((datetime.strptime(w[0], "%Y-%m-%d").date() - last_snap).days) > 7 for w in windows):
        windows.append((last_snap.isoformat(), (last_snap + timedelta(days=1)).isoformat()))
    return sorted(set(windows))


def _et_window_utc_iso(
    day_iso: str,
    snap_hour_et: int,
    snap_minute_et: int,
    window_minutes: int = 15,
) -> tuple[str, str]:
    """Convert [snap - window_minutes, snap + 1 min) in America/New_York to UTC ISO-8601 strings (DST-safe)."""
    base = datetime.strptime(day_iso, "%Y-%m-%d")
    snap_et = base.replace(hour=snap_hour_et, minute=snap_minute_et, second=0, tzinfo=NY_TZ)
    e_et = snap_et + timedelta(minutes=1)
    s_et = snap_et - timedelta(minutes=window_minutes)
    utc = ZoneInfo("UTC")
    return (
        s_et.astimezone(utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        e_et.astimezone(utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _get_cost_with_retry(client: db.Historical, retries: int = 3, **kwargs) -> float:
    """Query Databento metadata.get_cost() with backoff retries for transient connection drops."""
    for attempt in range(1, retries + 1):
        try:
            return float(client.metadata.get_cost(**kwargs))
        except Exception as exc:
            if attempt >= retries:
                raise
            wait_s = 2 * attempt
            print(f"  [retry {attempt}/{retries}] get_cost failed ({exc}); sleeping {wait_s}s...")
            time.sleep(wait_s)
    return 0.0


def _day_cbbo_path(raw_dir: Path, sym: str, day_iso: str) -> Path:
    d = raw_dir / "daily" / sym.upper()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"OPRA.PILLAR_{sym.upper()}_cbbo-1m_{day_iso}.dbn.zst"


def _download_stream_to_file(
    client: db.Historical,
    dest: Path,
    *,
    dataset: str,
    symbols: list[str],
    schema: str,
    start: str,
    end: str,
    stype_in: str,
    retries: int = 3,
) -> None:
    """Stream Databento range to a temporary .part file with retries and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            if part.exists():
                part.unlink()
            client.timeseries.get_range(
                dataset=dataset,
                symbols=symbols,
                schema=schema,
                start=start,
                end=end,
                stype_in=stype_in,
            ).to_file(str(part))
            part.replace(dest)
            return
        except Exception as exc:
            if part.exists():
                part.unlink()
            if attempt >= retries:
                raise
            wait_s = 3 * attempt
            print(f"  [retry {attempt}/{retries}] stream failed ({exc}); sleeping {wait_s}s...")
            time.sleep(wait_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost-safe Databento OPRA downloader & Parquet builder.")
    parser.add_argument("--symbols", nargs="+", required=True, help="One or more underlying tickers (e.g. SPY QQQ IWM)")
    parser.add_argument("--start", required=True, help="Inclusive start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Exclusive end date YYYY-MM-DD")
    parser.add_argument("--snap-time", default="15:45", help="US/Eastern snapshot time HH:MM (default: 15:45)")
    parser.add_argument("--window-minutes", type=int, default=15, help="Minutes prior to --snap-time to pull (default: 15)")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--max-cost-usd", type=float, default=25.0)
    parser.add_argument("--confirm", action="store_true", help="Execute downloads (without --confirm, runs free dry-run)")
    args = parser.parse_args()

    api_key = os.environ.get("DATABENTO_API_KEY", "")
    if not api_key or "YOUR_DATABENTO" in api_key:
        print("ERROR: DATABENTO_API_KEY is not set in environment.")
        sys.exit(1)

    snap_h, snap_m = (int(x) for x in args.snap_time.split(":"))
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    symbols = [tok.strip().upper() for item in args.symbols for tok in item.split(",") if tok.strip()]
    fallback_tdays = _trading_days(args.start, args.end)
    def_windows = _definition_snapshot_dates(args.start, args.end, step_days=21)
    bar_start = (datetime.strptime(args.start, "%Y-%m-%d").date() - timedelta(days=45)).isoformat()

    client = db.Historical(key=api_key)
    total_est = 0.0
    plan: dict[str, dict] = {}

    print(f"{'Symbol':<8} {'Schema':<30} {'Cached':<12} {'Est. USD':>10}")
    print("-" * 64)

    for sym in symbols:
        psym = f"{sym}.OPT"
        eq_path = raw_dir.parent / "equities" / f"EQUS.MINI_{sym}_ohlcv-1d_{bar_start}_{args.end}.dbn.zst"

        # Use exact NYSE trading days if underlying bars are already cached; else weekday estimate
        if eq_path.exists():
            cached_bars = db.DBNStore.from_file(str(eq_path)).to_df()
            est_tdays = _trading_days_from_bars(cached_bars, args.start, args.end) or fallback_tdays
        else:
            est_tdays = fallback_tdays

        # 1. Definition snapshots (1-day weekday slices every 21d)
        def_cost = 0.0
        def_cached = 0
        for s_d, e_d in def_windows:
            dp = raw_dir / f"OPRA.PILLAR_{sym}_definition_{s_d}_{e_d}.dbn.zst"
            if dp.exists():
                def_cached += 1
            else:
                def_cost += _get_cost_with_retry(
                    client,
                    dataset="OPRA.PILLAR", symbols=[psym], schema="definition",
                    start=s_d, end=e_d, stype_in="parent",
                )
        print(f"{sym:<8} {'definition (1d x' + str(len(def_windows)) + ')':<30} {f'{def_cached}/{len(def_windows)}':<12} {def_cost:10.4f}")

        # 2. Daily CBBO-1m snapshots
        cbbo_cached = sum(1 for d in est_tdays if _day_cbbo_path(raw_dir, sym, d).exists())
        missing_days = [d for d in est_tdays if not _day_cbbo_path(raw_dir, sym, d).exists()]
        cbbo_cost = 0.0
        if missing_days:
            # Sample up to 3 days (middle first) so a single holiday doesn't zero out the dry-run estimate
            sample_indices = sorted({len(missing_days) // 2, 0, len(missing_days) - 1})
            one_day_cost = 0.0
            for idx in sample_indices:
                s_u, e_u = _et_window_utc_iso(missing_days[idx], snap_h, snap_m, args.window_minutes)
                one_day_cost = _get_cost_with_retry(
                    client,
                    dataset="OPRA.PILLAR", symbols=[psym], schema="cbbo-1m",
                    start=s_u, end=e_u, stype_in="parent",
                )
                if one_day_cost > 0.0:
                    break
            cbbo_cost = one_day_cost * len(missing_days)
        print(f"{sym:<8} {f'cbbo-1m ({args.window_minutes}m/d x{len(est_tdays)}d)':<30} {f'{cbbo_cached}/{len(est_tdays)}':<12} {cbbo_cost:10.4f}")

        # 3. Underlying daily OHLCV bars (including 45d lookback for 20D RV)
        eq_cost = 0.0
        if not eq_path.exists():
            eq_cost = _get_cost_with_retry(
                client,
                dataset="EQUS.MINI", symbols=[sym], schema="ohlcv-1d",
                start=bar_start, end=args.end, stype_in="raw_symbol",
            )
        print(f"{sym:<8} {'ohlcv-1d (underlying)':<30} {str(eq_path.exists()):<12} {eq_cost:10.4f}")

        total_est += def_cost + cbbo_cost + eq_cost
        plan[sym] = {"eq_path": eq_path}

    print("-" * 64)
    print(f"{'TOTAL ESTIMATED USD':>52} {total_est:10.4f}")

    if not args.confirm:
        print("\nDry run complete ($0.00 spent). Re-run with --confirm to download and build Parquets.")
        return

    if total_est > args.max_cost_usd:
        print(f"\nABORTED: Estimated cost ${total_est:.2f} exceeds --max-cost-usd ${args.max_cost_usd:.2f}.")
        sys.exit(1)

    for sym in symbols:
        print(f"\n--- {sym} ---")
        psym = f"{sym}.OPT"

        # 1. Download underlying bars first -> gives exact NYSE trading days (automatically skips holidays)
        eq_path = plan[sym]["eq_path"]
        if not eq_path.exists():
            print(f"  Downloading underlying ohlcv-1d ({bar_start}..{args.end})...")
            _download_stream_to_file(
                client, eq_path, dataset="EQUS.MINI", symbols=[sym], schema="ohlcv-1d",
                start=bar_start, end=args.end, stype_in="raw_symbol",
            )
        bars_df = db.DBNStore.from_file(str(eq_path)).to_df()
        tdays = _trading_days_from_bars(bars_df, args.start, args.end) or fallback_tdays
        print(f"  Exact trading days in [{args.start}, {args.end}): {len(tdays)}")

        # 2. Download & merge 1-day definition snapshots (stripping timestamps so instrument_id maps across all dates)
        def_parts: list[pd.DataFrame] = []
        for s_d, e_d in def_windows:
            dp = raw_dir / f"OPRA.PILLAR_{sym}_definition_{s_d}_{e_d}.dbn.zst"
            if not dp.exists():
                print(f"  Downloading definition {s_d}...")
                try:
                    _download_stream_to_file(
                        client, dp, dataset="OPRA.PILLAR", symbols=[psym], schema="definition",
                        start=s_d, end=e_d, stype_in="parent",
                    )
                except Exception as exc:
                    print(f"  [skip definition {s_d}] {exc}")
                    continue
            part_df = db.DBNStore.from_file(str(dp)).to_df().reset_index(drop=True)
            if not part_df.empty:
                def_parts.append(part_df)

        if not def_parts:
            print(f"  WARNING: no definition rows loaded for {sym}; skipping.")
            continue

        def_df = pd.concat(def_parts, ignore_index=True)
        def_df = def_df.drop(columns=[c for c in ("ts_recv", "ts_event") if c in def_df.columns])
        def_df = def_df.drop_duplicates(subset=["instrument_id"], keep="last")

        # 3. Download & snap daily CBBO windows one trading day at a time (low memory, resumable)
        day_chains: list[pd.DataFrame] = []
        newly_dl = 0
        for day_iso in tdays:
            cp = _day_cbbo_path(raw_dir, sym, day_iso)
            if not cp.exists():
                s_u, e_u = _et_window_utc_iso(day_iso, snap_h, snap_m, args.window_minutes)
                try:
                    _download_stream_to_file(
                        client, cp, dataset="OPRA.PILLAR", symbols=[psym], schema="cbbo-1m",
                        start=s_u, end=e_u, stype_in="parent",
                    )
                    newly_dl += 1
                except Exception as exc:
                    print(f"  [skip {day_iso}] {exc}")
                    continue

            cdf = db.DBNStore.from_file(str(cp)).to_df()
            if cdf.empty:
                continue
            sub = build_opra_backtest_chain(
                def_df, cdf, bars_df, snap_hour_et=snap_h, snap_minute_et=snap_m
            )
            if not sub.empty:
                day_chains.append(sub)

        print(f"  Processed {len(tdays)} trading days ({newly_dl} newly downloaded)")
        if not day_chains:
            print(f"  WARNING: empty chain for {sym}")
            continue

        chain = (
            pd.concat(day_chains, ignore_index=True)
            .sort_values(["date", "expiry", "right", "strike"])
            .reset_index(drop=True)
        )
        out_path = out_dir / f"{sym}_opra_daily.parquet"
        chain.to_parquet(out_path, index=False)
        print(f"  Wrote {out_path} ({len(chain):,} rows, {chain['date'].nunique()} dates)")


if __name__ == "__main__":
    main()