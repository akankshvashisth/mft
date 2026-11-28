#!/usr/bin/env python3
"""Interactive 2D Options Chain & Volatility Anomaly Explorer for canonical OPRA Parquets.

Run with:
    streamlit run ui/chain_visualizer.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="OPRA 2D Chain & Anomaly Explorer", layout="wide")


@st.cache_data
def load_parquet(path_str: str) -> pd.DataFrame:
    """Load canonical OPRA Parquet and precompute normalized moneyness, spread, and VRP columns."""
    df = pd.read_parquet(path_str)
    df["spread"] = df["ask"] - df["bid"]
    df["spread_pct"] = (df["spread"] / df["mid"].clip(lower=0.01)) * 100.0
    df["vrp_pct"] = (df["atm_iv"] - df["rv_20d"]) * 100.0
    df["log_moneyness"] = np.log(df["strike"] / df["spot"].clip(lower=1e-6))
    df["moneyness_pct"] = ((df["strike"] / df["spot"].clip(lower=1e-6)) - 1.0) * 100.0
    return df


def _build_parity_table(slice_df: pd.DataFrame, spot: float, r: float = 0.045) -> pd.DataFrame:
    """Join Calls and Puts on strike to detect Put-Call Parity discrepancies and Call-vs-Put IV gaps."""
    calls = slice_df[slice_df["right"] == "C"][
        ["strike", "dte", "bid", "ask", "mid", "iv", "spread_pct", "bid_size", "ask_size"]
    ].rename(
        columns={
            "bid": "c_bid",
            "ask": "c_ask",
            "mid": "c_mid",
            "iv": "c_iv",
            "spread_pct": "c_sprd_pct",
            "bid_size": "c_bid_sz",
            "ask_size": "c_ask_sz",
        }
    )
    puts = slice_df[slice_df["right"] == "P"][
        ["strike", "bid", "ask", "mid", "iv", "spread_pct", "bid_size", "ask_size"]
    ].rename(
        columns={
            "bid": "p_bid",
            "ask": "p_ask",
            "mid": "p_mid",
            "iv": "p_iv",
            "spread_pct": "p_sprd_pct",
            "bid_size": "p_bid_sz",
            "ask_size": "p_ask_sz",
        }
    )
    paired = pd.merge(calls, puts, on="strike", how="inner").sort_values("strike").reset_index(drop=True)
    if paired.empty:
        return paired

    t_yr = (paired["dte"].clip(lower=1) / 365.25)
    disc_k = paired["strike"] * np.exp(-r * t_yr)
    # Synthetic forward implied from mid prices: F_syn = K + exp(rT) * (C_mid - P_mid)
    paired["syn_forward"] = paired["strike"] + np.exp(r * t_yr) * (paired["c_mid"] - paired["p_mid"])
    # Implied carry / dividend basis vs spot ($/share)
    paired["parity_residual"] = (paired["c_mid"] - paired["p_mid"]) - (spot - disc_k)
    # Call IV minus Put IV at identical strike (non-zero indicates dividend/borrow skew or stale quote)
    paired["iv_basis_pts"] = (paired["c_iv"] - paired["p_iv"]) * 100.0
    # Executable conversion/reversal edge net of bid-ask crossing ($/share)
    paired["conv_edge"] = (paired["c_bid"] - paired["p_ask"]) - (spot - disc_k)
    paired["rev_edge"] = (spot - disc_k) - (paired["c_ask"] - paired["p_bid"])
    return paired


def main() -> None:
    st.title("OPRA 2D Options Chain & Volatility Anomaly Explorer")
    st.caption(
        "Diagnostic 2D workbench for inspecting volatility smiles, term-structure kinks, "
        "put-call parity discrepancies, bid-ask friction cliffs, and VRP regimes across daily OPRA Parquets."
    )

    # 1. File selector & Sidebar Controls
    backtest_dir = Path("data/backtest")
    files = sorted(backtest_dir.glob("*_opra_daily.parquet"))
    if not files:
        st.error("No *_opra_daily.parquet files found in data/backtest/.")
        return

    with st.sidebar:
        st.header("Dataset & Slice Controls")
        selected_file = st.selectbox(
            "Parquet File",
            files,
            format_func=lambda p: p.name,
            help="Select a canonical daily OPRA chain file (*_opra_daily.parquet) built at 15:45 ET.",
        )
        df = load_parquet(str(selected_file))

        dates = sorted(df["date"].unique())
        sel_date = st.select_slider(
            "Trading Date (15:45 ET)",
            options=dates,
            value=dates[-1],
            help="Scrub through historical 15:45 ET market snapshots to inspect smile shifts and VRP spikes.",
        )
        day_df = df[df["date"] == sel_date].copy()

        exp_table = day_df[["expiry", "dte"]].drop_duplicates().sort_values("dte")
        expiries = exp_table.apply(lambda r: f"{r['expiry']} ({int(r['dte'])} DTE)", axis=1).tolist()
        exp_map = dict(zip(expiries, exp_table["expiry"].tolist()))
        sel_exp_label = st.selectbox(
            "Primary Expiry Slice",
            expiries,
            help="Target expiration slice for single-expiry smile, parity, and liquidity diagnostics.",
        )
        sel_exp = exp_map[sel_exp_label]

        st.divider()
        st.subheader("Hygiene & Moneyness Filters")
        max_spread_pct = st.slider(
            "Max Bid-Ask Spread (% of Mid)",
            min_value=5.0,
            max_value=200.0,
            value=50.0,
            step=5.0,
            help="Filters out wide, noisy tail quotes where (Ask - Bid) / Mid exceeds this threshold. Strategy gate uses 18%–25%.",
        )
        strike_band_pct = st.slider(
            "Strike Moneyness Band (+/- % Spot)",
            min_value=5,
            max_value=60,
            value=25,
            step=5,
            help="Restricts strike-axis plots to strikes within +/- X% of underlying 15:45 ET spot price.",
        )
        r_rate = st.number_input(
            "Risk-Free Rate (r)",
            min_value=0.0,
            max_value=0.15,
            value=0.045,
            step=0.005,
            format="%.3f",
            help="Annualized continuously compounded risk-free rate used in Put-Call Parity forward checks.",
        )

    spot = float(day_df["spot"].iloc[0])
    atm_iv = float(day_df["atm_iv"].iloc[0]) * 100.0
    rv_20d = float(day_df["rv_20d"].iloc[0]) * 100.0
    vrp = atm_iv - rv_20d

    # 2. Top KPI Metrics with Detailed Tooltips
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Spot (15:45 ET)",
        f"${spot:,.2f}",
        help="Underlying equity/ETF closing price on the selected date from EQUS.MINI.",
    )
    c2.metric(
        "30D ATM IV",
        f"{atm_iv:.2f}%",
        help="Benchmark 30-DTE At-The-Money Implied Volatility (median IV of the 4 strikes closest to spot in the ~30 DTE slice).",
    )
    c3.metric(
        "20D Yang-Zhang RV",
        f"{rv_20d:.2f}%",
        help="Trailing 20-day Yang-Zhang Realized Volatility (captures overnight gaps + intraday high-low range with zero lookahead).",
    )
    c4.metric(
        "VRP Spread (IV - RV)",
        f"{vrp:+.2f}%",
        delta=f"{vrp:+.2f}%",
        help="Volatility Risk Premium spread (30D ATM IV minus 20D RV). Strategy entry gate requires >= +2.0% to +2.5%.",
    )
    c5.metric(
        "Contracts on Date",
        f"{len(day_df):,}",
        help="Total two-sided option quotes (Calls + Puts across all 1–90 DTE expiries) captured at 15:45 ET.",
    )

    # Filter primary slice
    slice_df = day_df[
        (day_df["expiry"] == sel_exp)
        & (day_df["spread_pct"] <= max_spread_pct)
        & (day_df["strike"].between(spot * (1 - strike_band_pct / 100.0), spot * (1 + strike_band_pct / 100.0)))
    ].copy()

    # 3. Four Focused 2D Diagnostic Tabs
    tab_smile, tab_term, tab_parity, tab_chain = st.tabs(
        [
            "1. Smile, Skew & Liquidity Cliffs",
            "2. Multi-Expiry Term Structure",
            "3. Put-Call Parity & Quote Anomalies",
            "4. Chain T-View & VRP History",
        ]
    )

    # ==========================================================================
    # TAB 1: SMILE, SKEW SLOPE & BID-ASK / TOB LIQUIDITY CLIFFS
    # ==========================================================================
    with tab_smile:
        with st.expander("How to read Smile, Skew & Liquidity Cliffs", expanded=False):
            st.markdown(
                "- **Left Chart (IV Smile & Call-Put IV Basis):** Look for smooth downward-sloping skew from OTM puts to OTM calls. "
                "Sharp **kinks or sawtooth jumps** on individual strikes indicate stale quotes or pinned orders; **divergence between Put IV and Call IV** at the same strike flags dividend/borrow effects or mispriced midpoints.\n"
                "- **Right Chart (Bid-Ask Spread % & Top-of-Book Size):** Identifies the **liquidity cliff** where relative spread crosses the **25% hygiene cap** (yellow dashed line) or where displayed `bid_size`/`ask_size` drops below 4 contracts (triggering the 25% TOB cap)."
            )

        col_left, col_right = st.columns(2)
        with col_left:
            fig_smile = go.Figure()
            for right, color, name in [("P", "#ef4444", "Puts IV (%)"), ("C", "#3b82f6", "Calls IV (%)")]:
                sub = slice_df[slice_df["right"] == right].sort_values("strike")
                fig_smile.add_trace(
                    go.Scatter(
                        x=sub["strike"],
                        y=sub["iv"] * 100.0,
                        mode="lines+markers",
                        name=name,
                        line=dict(color=color, width=2.5),
                        marker=dict(size=7),
                        customdata=np.stack(
                            [sub["moneyness_pct"], sub["bid"], sub["ask"], sub["spread_pct"], sub["bid_size"], sub["ask_size"]],
                            axis=-1,
                        )
                        if not sub.empty
                        else None,
                        hovertemplate=(
                            "<b>%{fullData.name}</b><br>"
                            "Strike: $%{x:.2f} (%{customdata[0]:+.1f}% OTM/ITM)<br>"
                            "Implied Vol: <b>%{y:.2f}%</b><br>"
                            "NBBO: $%{customdata[1]:.2f} x $%{customdata[2]:.2f} (Spread: %{customdata[3]:.1f}%)<br>"
                            "TOB Size: %{customdata[4]} x %{customdata[5]} lots"
                            "<extra></extra>"
                        ),
                    )
                )
            fig_smile.add_vline(
                x=spot,
                line_dash="dash",
                line_color="#94a3b8",
                annotation_text=f"Spot ${spot:.2f}",
                annotation_position="top",
            )
            fig_smile.add_hline(
                y=rv_20d,
                line_dash="dot",
                line_color="#10b981",
                annotation_text=f"20D RV {rv_20d:.1f}%",
                annotation_position="bottom right",
            )
            fig_smile.update_layout(
                title=f"Implied Volatility Smile & Skew — {sel_exp_label}",
                xaxis_title="Strike Price ($)",
                yaxis_title="Implied Volatility (%)",
                hovermode="x unified",
                height=450,
                template="plotly_dark",
            )
            st.plotly_chart(fig_smile, use_container_width=True)

        with col_right:
            fig_liq = make_subplots(specs=[[{"secondary_y": True}]])
            for right, color, name in [("P", "#f97316", "Put Spread %"), ("C", "#06b6d4", "Call Spread %")]:
                sub = slice_df[slice_df["right"] == right].sort_values("strike")
                fig_liq.add_trace(
                    go.Bar(
                        x=sub["strike"],
                        y=sub["spread_pct"],
                        name=name,
                        marker_color=color,
                        opacity=0.78,
                        customdata=np.stack([sub["bid"], sub["ask"], sub["bid_size"], sub["ask_size"]], axis=-1)
                        if not sub.empty
                        else None,
                        hovertemplate=(
                            "<b>%{fullData.name}</b><br>"
                            "Strike: $%{x:.2f}<br>"
                            "Relative Spread: <b>%{y:.1f}%</b><br>"
                            "Quote: $%{customdata[0]:.2f} x $%{customdata[1]:.2f}<br>"
                            "Displayed TOB: %{customdata[2]} x %{customdata[3]} contracts"
                            "<extra></extra>"
                        ),
                    ),
                    secondary_y=False,
                )

            puts_sub = slice_df[slice_df["right"] == "P"].sort_values("strike")
            if not puts_sub.empty:
                min_tob = np.minimum(puts_sub["bid_size"], puts_sub["ask_size"])
                fig_liq.add_trace(
                    go.Scatter(
                        x=puts_sub["strike"],
                        y=min_tob,
                        mode="lines+markers",
                        name="Put Min TOB Size (lots)",
                        line=dict(color="#a855f7", width=2, dash="dot"),
                        hovertemplate="Strike $%{x:.2f} | Min Put TOB: <b>%{y} lots</b> (25% cap = %{customdata} lots)<extra></extra>",
                        customdata=np.floor(min_tob * 0.25).astype(int),
                    ),
                    secondary_y=True,
                )

            fig_liq.add_hline(
                y=25.0,
                line_dash="dash",
                line_color="#eab308",
                annotation_text="25% Spread Cap",
                secondary_y=False,
            )
            fig_liq.update_layout(
                title="Execution Friction: Relative Bid-Ask Spread (%) & Put TOB Depth",
                xaxis_title="Strike Price ($)",
                barmode="group",
                hovermode="x unified",
                height=450,
                template="plotly_dark",
            )
            fig_liq.update_yaxes(title_text="Bid-Ask Spread (% of Mid)", secondary_y=False)
            fig_liq.update_yaxes(title_text="Min Top-of-Book Size (Contracts)", secondary_y=True)
            st.plotly_chart(fig_liq, use_container_width=True)

    # ==========================================================================
    # TAB 2: MULTI-EXPIRY TERM STRUCTURE & NORMALIZED MONEYNESS OVERLAY
    # ==========================================================================
    with tab_term:
        with st.expander("How to read Multi-Expiry Term Structure & Normalized Skew", expanded=False):
            st.markdown(
                "- **Left Chart (ATM IV Term Structure across DTE):** Shows whether volatility is in **Contango** (upward sloping—normal calm regime favorable for VRP selling) or **Backwardation** (front-month IV spiked above back-month IV due to earnings/macro stress—favorable for calendar spreads or defensive stand-down).\n"
                "- **Right Chart (Normalized Log-Moneyness Smiles across Expiries):** Overlays up to 5 expiries on a unified $x = \\ln(K/S_0)$ axis so you can spot **calendar-spread anomalies** (where a near-dated slice has higher IV at the exact same moneyness than a longer-dated slice)."
            )

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            # Compute ATM IV & 25-delta-proxy (-7% OTM) Put IV per expiry
            term_rows = []
            for (exp_s, dte_v), grp in day_df[day_df["spread_pct"] <= max_spread_pct].groupby(["expiry", "dte"]):
                grp_c = grp.copy()
                grp_c["abs_m"] = grp_c["moneyness_pct"].abs()
                atm_med = float(grp_c.nsmallest(4, "abs_m")["iv"].median()) * 100.0
                otm_puts = grp_c[(grp_c["right"] == "P") & (grp_c["moneyness_pct"].between(-10.0, -3.0))]
                otm_put_iv = float(otm_puts["iv"].median()) * 100.0 if not otm_puts.empty else np.nan
                term_rows.append(
                    {"expiry": exp_s, "dte": int(dte_v), "atm_iv": atm_med, "otm_put_iv": otm_put_iv, "n_quotes": len(grp)}
                )
            term_df = pd.DataFrame(term_rows).sort_values("dte")

            fig_term = go.Figure()
            if not term_df.empty:
                fig_term.add_trace(
                    go.Scatter(
                        x=term_df["dte"],
                        y=term_df["atm_iv"],
                        mode="lines+markers",
                        name="ATM IV Term Curve (%)",
                        line=dict(color="#38bdf8", width=3),
                        marker=dict(size=9),
                        customdata=np.stack([term_df["expiry"], term_df["n_quotes"]], axis=-1),
                        hovertemplate=(
                            "<b>Expiry %{customdata[0]} (%{x} DTE)</b><br>"
                            "ATM IV: <b>%{y:.2f}%</b><br>"
                            "Valid Quotes: %{customdata[1]}"
                            "<extra></extra>"
                        ),
                    )
                )
                fig_term.add_trace(
                    go.Scatter(
                        x=term_df["dte"],
                        y=term_df["otm_put_iv"],
                        mode="lines+markers",
                        name="OTM Put (-3% to -10%) IV (%)",
                        line=dict(color="#f43f5e", width=2, dash="dash"),
                        marker=dict(size=7),
                        customdata=term_df["expiry"],
                        hovertemplate="<b>Expiry %{customdata} (%{x} DTE)</b><br>OTM Put IV: <b>%{y:.2f}%</b><extra></extra>",
                    )
                )
            fig_term.add_hline(y=rv_20d, line_dash="dot", line_color="#10b981", annotation_text=f"20D RV ({rv_20d:.1f}%)")
            fig_term.add_vrect(x0=21, x1=45, fillcolor="rgba(59,130,246,0.10)", line_width=0, annotation_text="Target 21–45 DTE Band")
            fig_term.update_layout(
                title="Implied Volatility Term Structure (Contango vs. Backwardation)",
                xaxis_title="Days to Expiration (DTE)",
                yaxis_title="Implied Volatility (%)",
                hovermode="x unified",
                height=450,
                template="plotly_dark",
            )
            st.plotly_chart(fig_term, use_container_width=True)

        with col_t2:
            fig_norm = go.Figure()
            # Pick up to 5 representative expiries spanning the chain
            all_exps = day_df[["expiry", "dte"]].drop_duplicates().sort_values("dte")
            sample_exps = all_exps.iloc[np.linspace(0, len(all_exps) - 1, min(5, len(all_exps)), dtype=int)]
            palette = ["#ef4444", "#f59e0b", "#10b981", "#3b82f6", "#a855f7"]
            for idx, r_exp in enumerate(sample_exps.itertuples(index=False)):
                sub = day_df[
                    (day_df["expiry"] == r_exp.expiry)
                    & (day_df["right"] == "P")
                    & (day_df["spread_pct"] <= max_spread_pct)
                    & (day_df["moneyness_pct"].between(-strike_band_pct, strike_band_pct))
                ].sort_values("moneyness_pct")
                if sub.empty:
                    continue
                fig_norm.add_trace(
                    go.Scatter(
                        x=sub["moneyness_pct"],
                        y=sub["iv"] * 100.0,
                        mode="lines+markers",
                        name=f"{r_exp.expiry} ({int(r_exp.dte)}d)",
                        line=dict(color=palette[idx % len(palette)], width=2),
                        customdata=np.stack([sub["strike"], sub["mid"], sub["spread_pct"]], axis=-1),
                        hovertemplate=(
                            f"<b>{r_exp.expiry} ({int(r_exp.dte)} DTE)</b><br>"
                            "Moneyness: %{x:+.1f}% (Strike $%{customdata[0]:.2f})<br>"
                            "Put IV: <b>%{y:.2f}%</b> | Mid: $%{customdata[1]:.2f} (Sprd %{customdata[2]:.1f}%)"
                            "<extra></extra>"
                        ),
                    )
                )
            fig_norm.add_vline(x=0.0, line_dash="dash", line_color="#94a3b8", annotation_text="ATM (0%)")
            fig_norm.update_layout(
                title="Normalized Put Skew Across Expiries (% Moneyness)",
                xaxis_title="Moneyness ((Strike / Spot - 1) %)",
                yaxis_title="Put Implied Volatility (%)",
                hovermode="closest",
                height=450,
                template="plotly_dark",
            )
            st.plotly_chart(fig_norm, use_container_width=True)

    # ==========================================================================
    # TAB 3: PUT-CALL PARITY & SAME-STRIKE QUOTE ANOMALIES
    # ==========================================================================
    with tab_parity:
        with st.expander("How to read Put-Call Parity & Same-Strike IV Basis Anomalies", expanded=False):
            st.markdown(
                "In an arbitrage-free European option chain, same-strike Calls and Puts obey $C - P = S_0 - K e^{-rT}$ (up to present value of dividends) and share the same Black-Scholes IV:\n"
                "- **Left Chart (Call IV minus Put IV Basis in Vol Points):** Spikes away from the smooth median line expose **stale/crossed quotes** on one side of the book or hard-to-borrow / ex-dividend jumps.\n"
                "- **Right Chart (Synthetic Forward vs. Spot):** Plots the option-implied forward $F_{\\text{syn}} = K + e^{rT}(C_{\\text{mid}} - P_{\\text{mid}})$ across strikes. A flat horizontal line confirms clean quotes; jagged outliers flag specific strikes where either the Call or Put midpoint is distorted."
            )

        paired_df = _build_parity_table(slice_df, spot=spot, r=float(r_rate))
        if paired_df.empty:
            st.info("No overlapping Call & Put strikes in this filtered slice to compute Put-Call Parity.")
        else:
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                fig_basis = go.Figure()
                fig_basis.add_trace(
                    go.Bar(
                        x=paired_df["strike"],
                        y=paired_df["iv_basis_pts"],
                        name="Call IV - Put IV (vol pts)",
                        marker_color=np.where(paired_df["iv_basis_pts"] >= 0, "#3b82f6", "#ef4444"),
                        customdata=np.stack(
                            [paired_df["c_iv"] * 100, paired_df["p_iv"] * 100, paired_df["c_sprd_pct"], paired_df["p_sprd_pct"]],
                            axis=-1,
                        ),
                        hovertemplate=(
                            "<b>Strike $%{x:.2f}</b><br>"
                            "IV Basis (Call - Put): <b>%{y:+.2f} vol pts</b><br>"
                            "Call IV: %{customdata[0]:.2f}% (Sprd %{customdata[2]:.1f}%)<br>"
                            "Put IV: %{customdata[1]:.2f}% (Sprd %{customdata[3]:.1f}%)"
                            "<extra></extra>"
                        ),
                    )
                )
                fig_basis.add_hline(y=0.0, line_color="#94a3b8", line_dash="dash")
                fig_basis.update_layout(
                    title=f"Same-Strike Call vs. Put IV Discrepancy — {sel_exp_label}",
                    xaxis_title="Strike Price ($)",
                    yaxis_title="Call IV minus Put IV (Vol Points)",
                    height=430,
                    template="plotly_dark",
                )
                st.plotly_chart(fig_basis, use_container_width=True)

            with col_p2:
                fig_fwd = go.Figure()
                fig_fwd.add_trace(
                    go.Scatter(
                        x=paired_df["strike"],
                        y=paired_df["syn_forward"],
                        mode="lines+markers",
                        name="Synthetic Forward ($)",
                        line=dict(color="#10b981", width=2.5),
                        marker=dict(size=7),
                        customdata=np.stack(
                            [paired_df["c_mid"], paired_df["p_mid"], paired_df["parity_residual"]],
                            axis=-1,
                        ),
                        hovertemplate=(
                            "<b>Strike $%{x:.2f}</b><br>"
                            "Synthetic Forward: <b>$%{y:.2f}</b><br>"
                            "Call Mid: $%{customdata[0]:.2f} | Put Mid: $%{customdata[1]:.2f}<br>"
                            "Parity Residual: %{customdata[2]:+.3f} $/sh"
                            "<extra></extra>"
                        ),
                    )
                )
                fig_fwd.add_hline(
                    y=spot,
                    line_dash="dash",
                    line_color="#eab308",
                    annotation_text=f"Cash Spot ${spot:.2f}",
                )
                fig_fwd.update_layout(
                    title="Put-Call Parity Synthetic Forward Consistency Across Strikes",
                    xaxis_title="Strike Price ($)",
                    yaxis_title="Implied Synthetic Forward ($)",
                    height=430,
                    template="plotly_dark",
                )
                st.plotly_chart(fig_fwd, use_container_width=True)

    # ==========================================================================
    # TAB 4: CLASSIC OPTION CHAIN T-VIEW & HISTORICAL VRP REGIME
    # ==========================================================================
    with tab_chain:
        st.subheader(f"Side-by-Side Option Chain T-View — {sel_exp_label}")
        calls_t = slice_df[slice_df["right"] == "C"][
            ["strike", "bid_size", "bid", "ask", "mid", "spread_pct", "iv"]
        ].copy()
        puts_t = slice_df[slice_df["right"] == "P"][
            ["strike", "bid_size", "bid", "ask", "mid", "spread_pct", "iv"]
        ].copy()
        calls_t["iv"] = (calls_t["iv"] * 100.0).round(2)
        puts_t["iv"] = (puts_t["iv"] * 100.0).round(2)
        calls_t["spread_pct"] = calls_t["spread_pct"].round(1)
        puts_t["spread_pct"] = puts_t["spread_pct"].round(1)

        calls_t = calls_t.rename(
            columns={
                "bid_size": "C_BidSz",
                "bid": "C_Bid",
                "ask": "C_Ask",
                "mid": "C_Mid",
                "spread_pct": "C_Sprd%",
                "iv": "C_IV%",
            }
        )
        puts_t = puts_t.rename(
            columns={
                "bid_size": "P_BidSz",
                "bid": "P_Bid",
                "ask": "P_Ask",
                "mid": "P_Mid",
                "spread_pct": "P_Sprd%",
                "iv": "P_IV%",
            }
        )
        chain_t = pd.merge(calls_t, puts_t, on="strike", how="outer").sort_values("strike").reset_index(drop=True)
        st.dataframe(
            chain_t,
            use_container_width=True,
            height=380,
            column_config={
                "strike": st.column_config.NumberColumn("Strike ($)", format="$%.2f", help="Contract strike price."),
                "C_BidSz": st.column_config.NumberColumn("C BidSz", help="Call displayed top-of-book bid size (lots)."),
                "C_Bid": st.column_config.NumberColumn("C Bid", format="$%.2f", help="Call 15:45 ET NBBO bid."),
                "C_Ask": st.column_config.NumberColumn("C Ask", format="$%.2f", help="Call 15:45 ET NBBO ask."),
                "C_Mid": st.column_config.NumberColumn("C Mid", format="$%.2f", help="Call midpoint price."),
                "C_Sprd%": st.column_config.NumberColumn("C Sprd%", format="%.1f%%", help="Call relative spread (Ask-Bid)/Mid."),
                "C_IV%": st.column_config.NumberColumn("C IV%", format="%.2f%%", help="Call Black-Scholes Implied Volatility."),
                "P_BidSz": st.column_config.NumberColumn("P BidSz", help="Put displayed top-of-book bid size (lots)."),
                "P_Bid": st.column_config.NumberColumn("P Bid", format="$%.2f", help="Put 15:45 ET NBBO bid."),
                "P_Ask": st.column_config.NumberColumn("P Ask", format="$%.2f", help="Put 15:45 ET NBBO ask."),
                "P_Mid": st.column_config.NumberColumn("P Mid", format="$%.2f", help="Put midpoint price."),
                "P_Sprd%": st.column_config.NumberColumn("P Sprd%", format="%.1f%%", help="Put relative spread (Ask-Bid)/Mid."),
                "P_IV%": st.column_config.NumberColumn("P IV%", format="%.2f%%", help="Put Black-Scholes Implied Volatility."),
            },
        )

        st.subheader(f"Historical VRP Regime & Realized Volatility — {selected_file.name}")
        daily_ts = (
            df.groupby("date", as_index=False)
            .agg(
                spot=("spot", "first"),
                atm_iv=("atm_iv", "first"),
                rv_20d=("rv_20d", "first"),
                vrp_pct=("vrp_pct", "first"),
            )
            .sort_values("date")
        )
        fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
        fig_ts.add_trace(
            go.Scatter(
                x=daily_ts["date"],
                y=daily_ts["atm_iv"] * 100.0,
                name="30D ATM IV (%)",
                line=dict(color="#60a5fa", width=2),
                hovertemplate="Date: %{x}<br>30D ATM IV: <b>%{y:.2f}%</b><extra></extra>",
            ),
            secondary_y=False,
        )
        fig_ts.add_trace(
            go.Scatter(
                x=daily_ts["date"],
                y=daily_ts["rv_20d"] * 100.0,
                name="20D Yang-Zhang RV (%)",
                line=dict(color="#34d399", width=2),
                hovertemplate="Date: %{x}<br>20D YZ RV: <b>%{y:.2f}%</b><extra></extra>",
            ),
            secondary_y=False,
        )
        fig_ts.add_trace(
            go.Bar(
                x=daily_ts["date"],
                y=daily_ts["vrp_pct"],
                name="VRP Spread (IV - RV %)",
                marker_color=np.where(daily_ts["vrp_pct"] >= 2.5, "rgba(250,204,21,0.45)", "rgba(148,163,184,0.20)"),
                hovertemplate="Date: %{x}<br>VRP Spread: <b>%{y:+.2f}%</b><extra></extra>",
            ),
            secondary_y=False,
        )
        fig_ts.add_trace(
            go.Scatter(
                x=daily_ts["date"],
                y=daily_ts["spot"],
                name="Underlying Spot ($)",
                line=dict(color="#e2e8f0", width=1.2, dash="dot"),
                hovertemplate="Date: %{x}<br>Spot: <b>$%{y:.2f}</b><extra></extra>",
            ),
            secondary_y=True,
        )
        fig_ts.add_hline(
            y=2.5,
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text="2.5% VRP Entry Gate",
            secondary_y=False,
        )
        fig_ts.update_layout(
            xaxis_title="Trading Date",
            hovermode="x unified",
            height=420,
            template="plotly_dark",
        )
        fig_ts.update_yaxes(title_text="Volatility / VRP Spread (%)", secondary_y=False)
        fig_ts.update_yaxes(title_text="Underlying Spot ($)", secondary_y=True)
        st.plotly_chart(fig_ts, use_container_width=True)


if __name__ == "__main__":
    main()