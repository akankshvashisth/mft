"""Candidate option combos shared by the scanner, the pricer, the strategy and the backtest."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class CandidateLeg:
    instrument_id: str
    strike: float
    right: str          # "C" or "P"
    side: int           # +1 = BUY, -1 = SELL
    qty: int            # Contract multiplier per combo unit (usually 1)
    bid: float
    ask: float
    mid: float
    raw_iv: float
    svi_iv: float
    residual_pts: float
    edge_to_half_spread: float
    ttm_days: float | None = None  # Optional per-leg DTE for multi-expiry combos (e.g., calendars)


@dataclass
class CandidateCombo:
    name: str
    strategy_type: str  # "BULL_PUT_SPREAD", "BEAR_CALL_SPREAD", "IRON_CONDOR", "CALENDAR_SPREAD", "RISK_REVERSAL", "SVI_BUTTERFLY"
    underlying: str
    spot: float
    forward: float
    ttm_days: float
    risk_free_rate: float
    dividend_yield: float
    legs: list[CandidateLeg] = field(default_factory=list)
    net_credit: float = 0.0         # Positive = credit received ($/share), Negative = debit paid
    max_width: float = 0.0          # Strike width ($/share) or max debit paid for defined-risk structures
    theo_edge_per_share: float = 0.0
    avg_edge_to_half_spread: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def make_candidate_leg(raw: dict, side: int, qty: int = 1) -> CandidateLeg:
    """Convert a chain/surface leg dictionary into a typed CandidateLeg."""
    bid = float(raw["bid"])
    ask = float(raw["ask"])
    mid = float(raw.get("mid", 0.5 * (bid + ask)))
    raw_iv = float(raw.get("raw_iv", raw.get("iv", 0.25)))
    svi_iv = float(raw.get("svi_iv", raw_iv))
    leg_ttm = float(raw["ttm_days"]) if raw.get("ttm_days") is not None else (
        float(raw["dte"]) if raw.get("dte") is not None else None
    )
    return CandidateLeg(
        instrument_id=str(raw["instrument_id"]),
        strike=float(raw["strike"]),
        right=str(raw["right"]).upper()[0],
        side=int(side),
        qty=int(qty),
        bid=bid,
        ask=ask,
        mid=mid,
        raw_iv=raw_iv,
        svi_iv=svi_iv,
        residual_pts=float(raw.get("residual_pts", (raw_iv - svi_iv) * 100.0)),
        edge_to_half_spread=float(raw.get("edge_to_half_spread", 0.0)),
        ttm_days=leg_ttm,
    )


def build_calendar_spread(
    underlying: str,
    spot: float,
    front_leg: dict,
    back_leg: dict,
    *,
    front_ttm_days: float,
    back_ttm_days: float | None = None,
    risk_free_rate: float = 0.0425,
    dividend_yield: float = 0.0125,
) -> CandidateCombo:
    """Construct a long calendar spread (SELL near-dated front leg, BUY longer-dated back leg)."""
    front_in = {**front_leg, "ttm_days": front_ttm_days}
    back_in = {**back_leg}
    if back_ttm_days is not None:
        back_in["ttm_days"] = back_ttm_days
    short_front = make_candidate_leg(front_in, side=-1, qty=1)
    long_back = make_candidate_leg(back_in, side=+1, qty=1)
    # Net debit paid is negative net_credit; max loss on a same-strike calendar is the debit paid
    net_credit = short_front.mid - long_back.mid
    max_debit = max(-net_credit, 0.01)
    avg_ehs = 0.5 * (short_front.edge_to_half_spread + long_back.edge_to_half_spread)
    return CandidateCombo(
        name=f"{underlying} {short_front.strike:g}{short_front.right} Calendar",
        strategy_type="CALENDAR_SPREAD",
        underlying=underlying,
        spot=float(spot),
        forward=float(spot),
        ttm_days=float(front_ttm_days),
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        legs=[short_front, long_back],
        net_credit=round(net_credit, 4),
        max_width=round(max_debit, 4),
        avg_edge_to_half_spread=round(avg_ehs, 3),
    )


def build_risk_reversal(
    underlying: str,
    spot: float,
    short_put: dict,
    long_call: dict,
    *,
    ttm_days: float,
    risk_free_rate: float = 0.0425,
    dividend_yield: float = 0.0125,
) -> CandidateCombo:
    """Construct a bullish skew risk reversal (SELL rich OTM put, BUY cheap OTM call)."""
    sp = make_candidate_leg(short_put, side=-1, qty=1)
    lc = make_candidate_leg(long_call, side=+1, qty=1)
    net_credit = sp.mid - lc.mid
    avg_ehs = 0.5 * (sp.edge_to_half_spread + lc.edge_to_half_spread)
    return CandidateCombo(
        name=f"{underlying} {sp.strike:g}P/{lc.strike:g}C RiskRev",
        strategy_type="RISK_REVERSAL",
        underlying=underlying,
        spot=float(spot),
        forward=float(spot),
        ttm_days=float(ttm_days),
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        legs=[sp, lc],
        net_credit=round(net_credit, 4),
        max_width=0.0,  # Uncapped downside; ScenarioPricer sizes via 2D stress grid & ES_99
        avg_edge_to_half_spread=round(avg_ehs, 3),
    )


def build_svi_butterfly(
    underlying: str,
    spot: float,
    lower_wing: dict,
    body_leg: dict,
    upper_wing: dict,
    *,
    ttm_days: float,
    risk_free_rate: float = 0.0425,
    dividend_yield: float = 0.0125,
) -> CandidateCombo:
    """Construct a symmetric 1x-2x1 butterfly (BUY wings, SELL 2x rich body strike)."""
    lw = make_candidate_leg(lower_wing, side=+1, qty=1)
    body = make_candidate_leg(body_leg, side=-1, qty=2)
    uw = make_candidate_leg(upper_wing, side=+1, qty=1)
    net_credit = 2.0 * body.mid - lw.mid - uw.mid
    wing_width = max(body.strike - lw.strike, uw.strike - body.strike)
    avg_ehs = (lw.edge_to_half_spread + 2.0 * body.edge_to_half_spread + uw.edge_to_half_spread) / 4.0
    return CandidateCombo(
        name=f"{underlying} {lw.strike:g}/{body.strike:g}/{uw.strike:g}{body.right} Fly",
        strategy_type="SVI_BUTTERFLY",
        underlying=underlying,
        spot=float(spot),
        forward=float(spot),
        ttm_days=float(ttm_days),
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        legs=[lw, body, uw],
        net_credit=round(net_credit, 4),
        max_width=round(wing_width, 4),
        avg_edge_to_half_spread=round(avg_ehs, 3),
    )