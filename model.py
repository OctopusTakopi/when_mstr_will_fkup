"""Pure quantitative valuation, capital-stack solvency, and cash-runway engine for Strategy Inc (MSTR).

All functions here are deterministic, UI-independent, and unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data import (
    BTC_AVG_COST_PER_COIN,
    CURRENT_DEBT_TRANCHES,
    CURRENT_PREFERRED_STACK,
    DEFAULT_SOFR_FLOOR,
    ITM_EQUITY_AWARD_SHARES,
    DebtTranche,
    EraProfile,
    PreferredSeries,
)


# ---------------------------------------------------------------------------
# 1. Valuation Models (Model 1, Discount-Aware Model 2, PV Carry Model 3)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ValuationCalibration:
    """Calibrated parameters for Models 1, 2, and 3 on an active balance-sheet profile."""

    anchor_btc: float
    anchor_mstr: float
    alpha: float
    floor_btc: float
    floor_multiple: float
    anchor_nav_per_share: float
    observed_mnav: float
    ev_mnav: float
    m2_calibratable: bool
    m2_slope: float
    m2_denominator: float | None
    active_m2_denominator: float
    carry_horizon_years: float
    carry_discount_rate: float
    carry_pv_factor: float
    carry_drag_usd: float
    m3_anchor_nav_per_share: float
    m3_anchor_premium: float
    m3_two_anchor: bool
    m3_upper_btc: float | None
    m3_upper_mstr: float | None
    m3_upper_nav_per_share: float | None
    m3_upper_premium: float | None
    m3_a: float
    m3_b: float
    m3_mode: str
    conversion_aware: bool
    include_itm_awards: bool


@dataclass(frozen=True)
class ModelPoint:
    """Evaluated per-share outputs at a target BTC spot price."""

    btc_price: float
    m1_price: float
    nav_per_share: float
    effective_shares: float
    converted_debt_usd: float
    m2_multiple: float
    m2_price: float
    m3_nav_per_share: float
    m3_multiple: float
    m3_price: float


def pv_annuity_factor(horizon_years: float, discount_rate: float) -> float:
    """Present-value factor for an annual carry stream over ``horizon_years``.

    Collapses smoothly to ``horizon_years`` when ``discount_rate == 0``.
    """
    if horizon_years <= 0.0:
        return 0.0
    if abs(discount_rate) < 1e-9:
        return float(horizon_years)
    return (1.0 - (1.0 + discount_rate) ** (-horizon_years)) / discount_rate


def compute_nav_details(
    btc_price: float,
    profile: EraProfile,
    carry_drag_usd: float = 0.0,
    conversion_aware: bool = False,
    include_itm_awards: bool = False,
    debt_tranches: tuple[DebtTranche, ...] = CURRENT_DEBT_TRANCHES,
    price_multiplier_for_conversion: float = 1.0,
    known_share_price: float | None = None,
) -> tuple[float, float, float]:
    """Compute (nav_per_share, effective_shares, converted_debt_usd).

    When ``conversion_aware`` is True, checks which convertible tranches convert
    from debt into Class A common shares. If ``known_share_price`` is supplied
    (at an observed calibration anchor), conversion eligibility is evaluated at
    that exact market price; otherwise runs monotone fixed-point iteration using
    ``implied_price = nav_per_share * price_multiplier_for_conversion``.
    """
    base_shares = profile.shares_millions * 1_000_000.0
    if include_itm_awards:
        base_shares += ITM_EQUITY_AWARD_SHARES

    gross_assets = (
        btc_price * profile.btc_holdings
        + profile.total_usd_assets_billions * 1_000_000_000.0
    )
    total_claims = profile.senior_claims_billions * 1_000_000_000.0

    if not conversion_aware or profile.debt_principal_billions <= 0.0:
        net_equity = max(0.0, gross_assets - total_claims - carry_drag_usd)
        return net_equity / base_shares, base_shares, 0.0

    if known_share_price is not None:
        converted_debt = sum(
            tr.principal_usd
            for tr in debt_tranches
            if tr.conversion_price is not None
            and known_share_price >= tr.conversion_price
        )
        added_shares = sum(
            tr.conversion_shares
            for tr in debt_tranches
            if tr.conversion_price is not None
            and known_share_price >= tr.conversion_price
        )
        converted_debt = min(
            converted_debt, profile.debt_principal_billions * 1_000_000_000.0
        )
        eff_shares = base_shares + added_shares
        net_equity = max(
            0.0, gross_assets - (total_claims - converted_debt) - carry_drag_usd
        )
        return net_equity / eff_shares, eff_shares, converted_debt

    # Fixed-point conversion: start with 0 converted tranches and promote any
    # tranche whose conversion price <= implied share price.
    converted_debt = 0.0
    added_shares = 0.0
    for _ in range(5):
        net_equity = max(
            0.0, gross_assets - (total_claims - converted_debt) - carry_drag_usd
        )
        eff_shares = base_shares + added_shares
        implied_px = (net_equity / eff_shares) * max(
            price_multiplier_for_conversion, 0.01
        )

        new_debt = 0.0
        new_shares = 0.0
        for tr in debt_tranches:
            if tr.conversion_price is not None and implied_px >= tr.conversion_price:
                new_debt += tr.principal_usd
                new_shares += tr.conversion_shares
        new_debt = min(new_debt, profile.debt_principal_billions * 1_000_000_000.0)
        if new_debt == converted_debt and new_shares == added_shares:
            break
        converted_debt = new_debt
        added_shares = new_shares

    eff_shares = base_shares + added_shares
    net_equity = max(
        0.0, gross_assets - (total_claims - converted_debt) - carry_drag_usd
    )
    return net_equity / eff_shares, eff_shares, converted_debt


def calibrate_models(
    profile: EraProfile,
    anchor_btc: float,
    anchor_mstr: float,
    floor_btc: float,
    floor_multiple: float = 0.75,
    auto_calibrate: bool = True,
    manual_denominator: float = 120_600.0,
    carry_horizon_years: float = 5.0,
    carry_discount_rate: float = 0.0,
    conversion_aware: bool = False,
    include_itm_awards: bool = False,
) -> ValuationCalibration:
    """Calibrate Models 1, 2, and 3 to the active profile and price anchor."""
    alpha = anchor_mstr / anchor_btc if anchor_btc > 0 else 0.0

    # Anchor NAV (evaluate conversion eligibility at observed anchor_mstr)
    raw_nav, eff_shares, _ = compute_nav_details(
        anchor_btc,
        profile,
        carry_drag_usd=0.0,
        conversion_aware=conversion_aware,
        include_itm_awards=include_itm_awards,
        known_share_price=anchor_mstr,
    )
    anchor_nav_safe = max(0.01, raw_nav)
    observed_mnav = anchor_mstr / anchor_nav_safe

    # Strategy-style enterprise mNAV: (Market Cap + Senior Claims - USD Assets) / BTC Value
    mcap = eff_shares * anchor_mstr
    btc_val = max(1.0, anchor_btc * profile.btc_holdings)
    ev = (
        mcap
        + profile.senior_claims_billions * 1_000_000_000.0
        - profile.total_usd_assets_billions * 1_000_000_000.0
    )
    ev_mnav = ev / btc_val

    # Model 2: two-point line through (floor_btc, floor_multiple) and (anchor_btc, observed_mnav)
    m2_calibratable = (observed_mnav > floor_multiple) and (anchor_btc > floor_btc)
    if m2_calibratable:
        m2_slope = (observed_mnav - floor_multiple) / (anchor_btc - floor_btc)
        m2_denom = 1.0 / m2_slope
    else:
        m2_slope = 0.0
        m2_denom = None

    active_m2_denom = (
        m2_denom if (auto_calibrate and m2_denom is not None) else manual_denominator
    )

    # Model 3: PV Carry-Adjusted NAV + Two-Anchor Empirical Regression
    pv_factor = pv_annuity_factor(carry_horizon_years, carry_discount_rate)
    carry_drag = profile.annual_carry_billions * 1_000_000_000.0 * pv_factor

    m3_nav_raw, _, _ = compute_nav_details(
        anchor_btc,
        profile,
        carry_drag_usd=carry_drag,
        conversion_aware=conversion_aware,
        include_itm_awards=include_itm_awards,
        known_share_price=anchor_mstr,
    )
    m3_anchor_nav = max(0.01, m3_nav_raw)
    m3_anchor_prem = anchor_mstr / m3_anchor_nav

    upper_btc = profile.regression_anchor_btc
    upper_mstr = profile.regression_anchor_mstr
    m3_two_anchor = (
        upper_btc is not None
        and upper_mstr is not None
        and abs(upper_btc - anchor_btc) > 1.0
    )

    if m3_two_anchor:
        assert upper_btc is not None and upper_mstr is not None
        m3_up_raw, _, _ = compute_nav_details(
            upper_btc,
            profile,
            carry_drag_usd=carry_drag,
            conversion_aware=conversion_aware,
            include_itm_awards=include_itm_awards,
            known_share_price=upper_mstr,
        )
        m3_upper_nav = max(0.01, m3_up_raw)
        m3_upper_prem = upper_mstr / m3_upper_nav
        m3_b = (m3_upper_prem - m3_anchor_prem) / (upper_btc - anchor_btc)
        m3_a = m3_anchor_prem - m3_b * anchor_btc
        m3_mode = "two-anchor regression (current + STRC IPO)"
    elif m3_anchor_prem > floor_multiple and anchor_btc > floor_btc:
        m3_upper_nav = None
        m3_upper_prem = None
        m3_b = (m3_anchor_prem - floor_multiple) / (anchor_btc - floor_btc)
        m3_a = floor_multiple - m3_b * floor_btc
        m3_mode = "floor + current anchor"
    else:
        m3_upper_nav = None
        m3_upper_prem = None
        m3_b = 0.0
        m3_a = m3_anchor_prem
        m3_mode = "flat (anchor below floor)"

    return ValuationCalibration(
        anchor_btc=anchor_btc,
        anchor_mstr=anchor_mstr,
        alpha=alpha,
        floor_btc=floor_btc,
        floor_multiple=floor_multiple,
        anchor_nav_per_share=raw_nav,
        observed_mnav=observed_mnav,
        ev_mnav=ev_mnav,
        m2_calibratable=m2_calibratable,
        m2_slope=m2_slope,
        m2_denominator=m2_denom,
        active_m2_denominator=active_m2_denom,
        carry_horizon_years=carry_horizon_years,
        carry_discount_rate=carry_discount_rate,
        carry_pv_factor=pv_factor,
        carry_drag_usd=carry_drag,
        m3_anchor_nav_per_share=m3_anchor_nav,
        m3_anchor_premium=m3_anchor_prem,
        m3_two_anchor=m3_two_anchor,
        m3_upper_btc=upper_btc,
        m3_upper_mstr=upper_mstr,
        m3_upper_nav_per_share=m3_upper_nav,
        m3_upper_premium=m3_upper_prem,
        m3_a=m3_a,
        m3_b=m3_b,
        m3_mode=m3_mode,
        conversion_aware=conversion_aware,
        include_itm_awards=include_itm_awards,
    )


def evaluate_models(
    btc_price: float,
    profile: EraProfile,
    cal: ValuationCalibration,
    debt_tranches: tuple[DebtTranche, ...] = CURRENT_DEBT_TRANCHES,
) -> ModelPoint:
    """Evaluate Models 1, 2, and 3 at ``btc_price``."""
    m1_price = cal.alpha * btc_price

    m2_mult = max(
        cal.floor_multiple,
        cal.floor_multiple + ((btc_price - cal.floor_btc) / cal.active_m2_denominator),
    )
    nav_sh, eff_sh, conv_debt = compute_nav_details(
        btc_price,
        profile,
        carry_drag_usd=0.0,
        conversion_aware=cal.conversion_aware,
        include_itm_awards=cal.include_itm_awards,
        debt_tranches=debt_tranches,
        price_multiplier_for_conversion=m2_mult,
    )
    m2_price = nav_sh * m2_mult

    m3_mult = max(cal.floor_multiple, cal.m3_a + cal.m3_b * btc_price)
    m3_nav_sh, _, _ = compute_nav_details(
        btc_price,
        profile,
        carry_drag_usd=cal.carry_drag_usd,
        conversion_aware=cal.conversion_aware,
        include_itm_awards=cal.include_itm_awards,
        debt_tranches=debt_tranches,
        price_multiplier_for_conversion=m3_mult,
    )
    m3_price = m3_nav_sh * m3_mult

    return ModelPoint(
        btc_price=btc_price,
        m1_price=m1_price,
        nav_per_share=nav_sh,
        effective_shares=eff_sh,
        converted_debt_usd=conv_debt,
        m2_multiple=m2_mult,
        m2_price=m2_price,
        m3_nav_per_share=m3_nav_sh,
        m3_multiple=m3_mult,
        m3_price=m3_price,
    )


# ---------------------------------------------------------------------------
# 2. Cash Runway & Debt Put Wall Simulator (Nov 2026 -> Nov 2030)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunwayParams:
    """Scenario configuration for the monthly liquidity waterfall."""

    label: str
    pay_strd: bool = True
    pay_strk_in_stock: bool = False
    strc_stepdown_to_sofr: bool = False
    honor_puts_in_cash: bool = True
    cash_yield: float = 0.035
    software_burn_annual_usd: float = 50_000_000.0
    weekly_strc_buyback_usd: float = 0.0
    buyback_weeks_cap: int = 0
    assumed_mstr_price_for_puts: float = 65.90
    sofr_floor: float = DEFAULT_SOFR_FLOOR
    eurusd: float = 1.0675
    horizon_months: int = 48


@dataclass(frozen=True)
class RunwayResult:
    """Monthly schedule and exhaustion summary from ``simulate_cash_runway``."""

    params: RunwayParams
    schedule: pd.DataFrame
    exhaustion_date: str | None
    months_to_exhaustion: int | None
    policy_breach_date: str | None
    cash_end_2029_usd: float
    min_cash_usd: float
    total_puts_paid_usd: float


def simulate_cash_runway(
    params: RunwayParams,
    starting_usd_reserve: float = 3_640_000_000.0,
    starting_usd_cash: float = 1_137_400_000.0,
    debt_tranches: tuple[DebtTranche, ...] = CURRENT_DEBT_TRANCHES,
    preferred_stack: tuple[PreferredSeries, ...] = CURRENT_PREFERRED_STACK,
) -> RunwayResult:
    """Simulate monthly USD liquidity from Dec 2026 onward under zero new ATM / BTC sales."""
    pref_by_ticker = {p.ticker: p for p in preferred_stack}
    strc_shares = float(pref_by_ticker["STRC"].shares_outstanding)
    strc_rate = pref_by_ticker["STRC"].dividend_rate

    # Balances are as of Dec 27; deduct the 27 days of December STRC dividends
    # already reflected in cash so the full-month schedule does not double count.
    dec_stub_strc_div = (strc_shares * 100.0 * strc_rate) * 27.0 / 365.0
    cash = starting_usd_reserve + starting_usd_cash - dec_stub_strc_div

    # Build monthly debt put & coupon calendar
    put_map: dict[tuple[int, int], float] = {}
    for tr in debt_tranches:
        if not params.honor_puts_in_cash and not tr.secured:
            continue
        # If MSTR exceeds conversion price, holders convert to shares instead of putting for cash.
        if (
            tr.conversion_price is not None
            and params.assumed_mstr_price_for_puts >= tr.conversion_price
        ):
            continue
        if tr.secured:
            # Q3 10-Q Note (6): ~$31M matures Q4 2026, ~$8.9M matures Jun 2027.
            put_map[(2026, 12)] = put_map.get((2026, 12), 0.0) + 31_000_000.0
            put_map[(2027, 6)] = put_map.get((2027, 6), 0.0) + max(
                0.0, tr.principal_usd - 31_000_000.0
            )
        else:
            ym = (tr.put_date.year, tr.put_date.month)
            put_map[ym] = put_map.get(ym, 0.0) + tr.principal_usd

    # Semi-annual convertible coupons: Mar & Sep ($8.30M each), Jun & Dec ($9.00M each)
    def conv_interest_for_month(month: int, active_debt: list[DebtTranche]) -> float:
        out = 0.0
        for tr in active_debt:
            if not tr.secured and month in tr.interest_months:
                out += tr.principal_usd * tr.coupon_rate / len(tr.interest_months)
        return out

    active_debt = list(debt_tranches)
    rows = []
    exhaustion_date: str | None = None
    months_to_exhaustion: int | None = None
    policy_breach_date: str | None = None
    total_puts_paid = 0.0

    y, m = 2026, 12
    remaining_buyback_weeks = params.buyback_weeks_cap

    for step in range(1, params.horizon_months + 1):
        # STRC rate step-down option (-25 bps/mo per Certificate of Designations, floor = SOFR)
        if params.strc_stepdown_to_sofr and step > 1:
            strc_rate = max(params.sofr_floor, strc_rate - 0.0025)

        # Optional ongoing STRC open-market buybacks (assumed at $95/sh, capped by weeks)
        buyback_out = 0.0
        if params.weekly_strc_buyback_usd > 0.0 and remaining_buyback_weeks > 0:
            weeks_this_month = min(4.33, float(remaining_buyback_weeks))
            buyback_out = params.weekly_strc_buyback_usd * weeks_this_month
            retired_shares = buyback_out / 95.0
            strc_shares = max(0.0, strc_shares - retired_shares)
            remaining_buyback_weeks = max(0, remaining_buyback_weeks - 4)

        # Interest income on positive USD cash balance
        interest_in = max(0.0, cash) * (params.cash_yield / 12.0)

        # Preferred dividends
        strc_annual = strc_shares * 100.0 * strc_rate
        strf_annual = pref_by_ticker["STRF"].annual_dividend_usd(params.eurusd)
        stre_annual = pref_by_ticker["STRE"].annual_dividend_usd(params.eurusd)
        strk_annual = (
            0.0
            if params.pay_strk_in_stock
            else pref_by_ticker["STRK"].annual_dividend_usd(params.eurusd)
        )
        strd_annual = (
            pref_by_ticker["STRD"].annual_dividend_usd(params.eurusd)
            if params.pay_strd
            else 0.0
        )

        div_out = strc_annual / 12.0
        if (y, m) == (2026, 12):
            # Final quarterly cash dividend on STRF, STRE, STRK, STRD (payable Dec 31, 2026)
            div_out += (strf_annual + stre_annual + strk_annual + strd_annual) / 4.0
        else:
            # Effective Jan 1, 2027: STRF/STRK/STRD accrue daily (~1/12/mo); STRE stays quarterly
            div_out += (strf_annual + strk_annual + strd_annual) / 12.0
            if m in (3, 6, 9, 12):
                div_out += stre_annual / 4.0

        # Debt interest (before retiring any puts occurring this month)
        debt_int_out = conv_interest_for_month(m, active_debt)

        # Debt puts / maturities
        put_out = put_map.get((y, m), 0.0)
        if put_out > 0.0:
            total_puts_paid += put_out
            # Remove retired tranches so their future coupons stop
            active_debt = [
                tr
                for tr in active_debt
                if not (
                    not tr.secured
                    and params.honor_puts_in_cash
                    and (tr.put_date.year, tr.put_date.month) == (y, m)
                    and (
                        tr.conversion_price is None
                        or params.assumed_mstr_price_for_puts < tr.conversion_price
                    )
                )
            ]

        opex_out = params.software_burn_annual_usd / 12.0
        cash = cash + interest_in - div_out - debt_int_out - opex_out - put_out - buyback_out

        # Board USD Reserve policy floor = 12 months of then-current expected carry
        annual_conv_int = sum(
            tr.principal_usd * tr.coupon_rate for tr in active_debt if not tr.secured
        )
        policy_floor = (
            strc_annual
            + strf_annual
            + stre_annual
            + strk_annual
            + strd_annual
            + annual_conv_int
        )

        ym_str = f"{y}-{m:02d}"
        if cash < policy_floor and policy_breach_date is None:
            policy_breach_date = ym_str
        if cash < 0.0 and exhaustion_date is None:
            exhaustion_date = ym_str
            months_to_exhaustion = step

        rows.append(
            {
                "date": pd.Timestamp(year=y, month=m, day=1),
                "ym": ym_str,
                "cash_balance_usd": cash,
                "cash_balance_b": cash / 1e9,
                "policy_floor_b": policy_floor / 1e9,
                "dividends_m": div_out / 1e6,
                "debt_interest_m": debt_int_out / 1e6,
                "puts_m": put_out / 1e6,
                "buybacks_m": buyback_out / 1e6,
                "interest_in_m": interest_in / 1e6,
                "strc_rate_pct": strc_rate * 100.0,
            }
        )

        m += 1
        if m > 12:
            m = 1
            y += 1

    sched = pd.DataFrame(rows)
    end_2029_rows = sched[sched["ym"] == "2029-12"]
    cash_end_2029 = (
        float(end_2029_rows["cash_balance_usd"].iloc[0])
        if not end_2029_rows.empty
        else float(sched["cash_balance_usd"].iloc[-1])
    )

    return RunwayResult(
        params=params,
        schedule=sched,
        exhaustion_date=exhaustion_date,
        months_to_exhaustion=months_to_exhaustion,
        policy_breach_date=policy_breach_date,
        cash_end_2029_usd=cash_end_2029,
        min_cash_usd=float(sched["cash_balance_usd"].min()),
        total_puts_paid_usd=total_puts_paid,
    )


# ---------------------------------------------------------------------------
# 3. Capital Stack Solvency Ladder & BTC Liquidation Stress Matrix
# ---------------------------------------------------------------------------
def compute_solvency_ladder(
    btc_holdings: int,
    usd_assets_usd: float,
    debt_tranches: tuple[DebtTranche, ...] = CURRENT_DEBT_TRANCHES,
    preferred_stack: tuple[PreferredSeries, ...] = CURRENT_PREFERRED_STACK,
    eurusd: float = 1.0988,
) -> pd.DataFrame:
    """Compute exact BTC breakeven price for each seniority layer of the capital stack."""
    debt_total = sum(tr.principal_usd for tr in debt_tranches)
    layers: list[tuple[str, str, float]] = [
        ("1. Senior Debt (Converts + Secured)", "Debt", debt_total)
    ]
    for pref in sorted(preferred_stack, key=lambda p: p.seniority_rank):
        layers.append(
            (
                f"{pref.seniority_rank + 1}. {pref.ticker} ({pref.name})",
                pref.ticker,
                pref.notional_usd(eurusd),
            )
        )

    rows = []
    cum = 0.0
    for label, short, amt in layers:
        cum += amt
        btc_with_cash = max(0.0, (cum - usd_assets_usd) / btc_holdings)
        btc_ex_cash = cum / btc_holdings
        rows.append(
            {
                "Layer": label,
                "Ticker": short,
                "Layer Notional ($B)": amt / 1e9,
                "Cumulative Claims ($B)": cum / 1e9,
                "BTC Breakeven (Incl. USD Assets)": btc_with_cash,
                "BTC Breakeven (Ex-Cash / Depleted)": btc_ex_cash,
            }
        )
    return pd.DataFrame(rows)


def compute_btc_liquidation_stress(
    btc_prices: list[float] | np.ndarray,
    btc_holdings: int,
    usd_assets_usd: float,
    basic_shares: float,
    cash_deficit_through_2029_usd: float,
    debt_principal_usd: float,
    preferred_notional_usd: float,
    avg_cost_basis: float = BTC_AVG_COST_PER_COIN,
    cap_gains_tax_rate: float = 0.25,
) -> pd.DataFrame:
    """Evaluate forced BTC liquidation needed to bridge a frozen-market cash gap through 2029.

    Above ``avg_cost_basis`` ($75,340), realized gains incur ``cap_gains_tax_rate`` so
    gross proceeds per BTC sold are net of tax: ``P - tax * (P - cost)``.
    Below ``avg_cost_basis``, sales realize capital losses with zero cash tax.
    """
    senior_total = debt_principal_usd + preferred_notional_usd
    rows = []
    for p in btc_prices:
        btc_val = btc_holdings * p
        total_assets = btc_val + usd_assets_usd
        nav_sh = (total_assets - senior_total) / basic_shares
        cov_debt = total_assets / debt_principal_usd
        cov_all = total_assets / senior_total

        if cash_deficit_through_2029_usd <= 0.0:
            btc_sold = 0.0
        else:
            net_proceeds_per_btc = (
                p - cap_gains_tax_rate * max(0.0, p - avg_cost_basis)
            )
            btc_sold = min(
                float(btc_holdings),
                cash_deficit_through_2029_usd / max(1.0, net_proceeds_per_btc),
            )

        pct_sold = (btc_sold / btc_holdings) * 100.0
        rem_btc = max(0.0, btc_holdings - btc_sold)
        # After paying all puts + 3y carry through end-2029, debt is $0, preferred remains.
        post_2029_equity = rem_btc * p - preferred_notional_usd

        rows.append(
            {
                "BTC Price": float(p),
                "BTC Value ($B)": btc_val / 1e9,
                "Current NAV / Share": nav_sh,
                "Asset / Debt": cov_debt,
                "Asset / (Debt + Pref)": cov_all,
                "BTC Sold Through 2029": btc_sold,
                "% Stack Sold": pct_sold,
                "Remaining BTC": rem_btc,
                "Post-2029 Common Equity ($B)": post_2029_equity / 1e9,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. STRC Buyback NAV-Accretion & BTC-Yield Break-even Analytics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BuybackParityMetrics:
    """Exact accretion math for funding STRC repurchases via MSTR common ATM."""

    mnav: float
    strc_price: float
    strc_effective_yield: float
    parity_threshold_mnav: float
    accretion_spread: float
    is_nav_accretive: bool
    nav_change_pct_per_100m: float
    btc_per_share_change_pct_per_100m: float


def compute_buyback_parity(
    mnav: float,
    strc_price: float,
    nav_total_usd: float,
    strc_dividend_rate: float = 0.12,
    trade_size_usd: float = 100_000_000.0,
) -> BuybackParityMetrics:
    """Compute exact NAV/share and BTC/share effects of selling MSTR ATM to buy back STRC.

    Algebraic proof:
        Issuing ΔV of MSTR at ``m * NAV/share`` increases share count by
        ``ΔS / S = ΔV / (m * NAV)``.
        Using ΔV to retire STRC at price ``P`` extinguishes ``(100 / P) * ΔV`` of
        senior liquidation preference, raising NAV by ``ΔNAV / NAV = (100/P) * ΔV / NAV``.
        Therefore NAV/share increases iff ``(100 / P) > (1 / m)  <=>  m > P / 100``.
    """
    threshold = strc_price / 100.0
    spread = mnav - threshold
    eff_yield = (strc_dividend_rate * 100.0) / max(1.0, strc_price)

    if nav_total_usd <= 0.0 or mnav <= 0.0 or strc_price <= 0.0:
        nav_chg = 0.0
        btc_chg = 0.0
    else:
        rel_share_inc = trade_size_usd / (mnav * nav_total_usd)
        rel_nav_inc = (100.0 / strc_price) * trade_size_usd / nav_total_usd
        nav_chg = ((1.0 + rel_nav_inc) / (1.0 + rel_share_inc) - 1.0) * 100.0
        # Zero BTC purchased when proceeds fund STRC buybacks -> pure share dilution on BPS
        btc_chg = (1.0 / (1.0 + rel_share_inc) - 1.0) * 100.0

    return BuybackParityMetrics(
        mnav=mnav,
        strc_price=strc_price,
        strc_effective_yield=eff_yield,
        parity_threshold_mnav=threshold,
        accretion_spread=spread,
        is_nav_accretive=spread > 0.0,
        nav_change_pct_per_100m=nav_chg,
        btc_per_share_change_pct_per_100m=btc_chg,
    )


def build_premium_history_df(era_data: dict[str, EraProfile]) -> pd.DataFrame:
    """Build time-series DataFrame of era mNAV, BTC/share, liquidity, and break-even multiples."""
    rows = []
    for name, prof in era_data.items():
        shares = prof.shares_millions * 1_000_000.0
        btc_val = prof.historical_btc_price * prof.btc_holdings
        nav_total = (
            btc_val
            + prof.total_usd_assets_billions * 1_000_000_000.0
            - prof.senior_claims_billions * 1_000_000_000.0
        )
        nav_sh = nav_total / shares
        btc_backing_mult = (btc_val / shares) / nav_sh if nav_sh > 0 else float("nan")
        f_btc = prof.atm_btc_fraction or 0.0
        rows.append(
            {
                "Era": name,
                "As of": pd.Timestamp(prof.as_of),
                "Premium": prof.historical_mstr_price / nav_sh if nav_sh > 0 else float("nan"),
                "NAV / Share": nav_sh,
                "Anchor MSTR": prof.historical_mstr_price,
                "Anchor BTC": prof.historical_btc_price,
                "Basic Shares (M)": prof.shares_millions,
                "BTC per 1M Shares": prof.btc_holdings / prof.shares_millions,
                "USD Reserve ($B)": prof.usd_reserve_billions,
                "USD Cash ($B)": prof.usd_cash_billions,
                "Total USD Assets ($B)": prof.total_usd_assets_billions,
                "STRC Notional ($B)": (
                    prof.strc_shares_millions * 0.1
                    if prof.strc_shares_millions is not None
                    else float("nan")
                ),
                "Annual Carry ($B)": prof.annual_carry_billions,
                "Break-even (f=1)": btc_backing_mult,
                "Break-even (actual f)": (
                    btc_backing_mult / f_btc if f_btc > 0 else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("As of").reset_index(drop=True)
