"""Focused unit tests for MSTR data reconciliation, valuation, and survival engines."""

from __future__ import annotations

import math

from data import CURRENT_DEBT_TRANCHES, CURRENT_PREFERRED_STACK, ERA_DATA
from model import (
    RunwayParams,
    build_premium_history_df,
    calibrate_models,
    compute_btc_liquidation_stress,
    compute_buyback_parity,
    compute_nav_details,
    compute_solvency_ladder,
    evaluate_models,
    pv_annuity_factor,
    simulate_cash_runway,
)


def test_sec_share_count_reconciliation() -> None:
    """Verify Q3 2026 10-Q basic shares (Class A + 19.64M Class B) and Dec 27 roll-forward."""
    q3 = ERA_DATA["Mid 2026 (ATM Reopened / Q3 Close)"]
    nov15 = ERA_DATA["Mid 2026 (Buyback-Heavy ATM)"]
    assert abs(q3.shares_millions - 421.98) < 0.02
    assert abs(nov15.shares_millions - 427.65) < 0.02
    assert abs(nov15.debt_principal_billions - 6.75) < 0.02
    assert abs(nov15.preferred_billions - 12.71) < 0.02
    assert abs(nov15.annual_carry_billions - 1.43) < 0.02
    nov29 = ERA_DATA["Mid 2026 (Cash-Funded BTC)"]
    assert abs(nov29.shares_millions - 429.83) < 0.02
    assert abs(nov29.preferred_billions - 12.26) < 0.02
    assert abs(nov29.annual_carry_billions - 1.38) < 0.02
    dec6 = ERA_DATA["Mid 2026 (Buyback-Dominated ATM)"]
    assert abs(dec6.shares_millions - 434.20) < 0.02
    assert abs(dec6.preferred_billions - 11.94) < 0.02
    assert abs(dec6.annual_carry_billions - 1.34) < 0.02
    dec13 = ERA_DATA["Mid 2026 (Buyback Program to $5B)"]
    assert abs(dec13.shares_millions - 439.75) < 0.02
    assert abs(dec13.preferred_billions - 11.60) < 0.02
    assert abs(dec13.annual_carry_billions - 1.30) < 0.02
    dec20 = ERA_DATA["Mid 2026 (Cash-Building ATM)"]
    assert abs(dec20.shares_millions - 450.68) < 0.02
    assert abs(dec20.preferred_billions - 11.24) < 0.02
    assert abs(dec20.annual_carry_billions - 1.26) < 0.02
    dec27 = ERA_DATA["Mid 2026 (BTC Buying Paused)"]
    assert abs(dec27.shares_millions - 455.55) < 0.02
    assert abs(dec27.preferred_billions - 10.99) < 0.02
    assert abs(dec27.annual_carry_billions - 1.23) < 0.02


def test_model2_reproduces_discount_to_nav_anchor() -> None:
    """Model 2 must reproduce today's live discount-to-NAV anchor (mNAV < 1.0x)."""
    nov15 = ERA_DATA["Mid 2026 (Buyback-Heavy ATM)"]
    cal = calibrate_models(
        profile=nov15,
        anchor_btc=61380.75,
        anchor_mstr=84.75,
        floor_btc=30000.0,
        floor_multiple=0.75,
        conversion_aware=False,
    )
    assert cal.observed_mnav < 1.0
    assert cal.m2_calibratable
    pt = evaluate_models(61380.75, nov15, cal)
    assert abs(pt.m2_price - 84.75) < 0.02


def test_model3_reproduces_both_real_anchors_with_pv_carry() -> None:
    """Model 3 must hit both the current anchor and Jul 2025 STRC IPO anchor."""
    nov15 = ERA_DATA["Mid 2026 (Buyback-Heavy ATM)"]
    for rate in (0.0, 0.08):
        for conv in (False, True):
            cal = calibrate_models(
                profile=nov15,
                anchor_btc=65305.06,
                anchor_mstr=111.62,
                floor_btc=30000.0,
                floor_multiple=0.75,
                carry_horizon_years=5.0,
                carry_discount_rate=rate,
                conversion_aware=conv,
            )
            assert cal.m3_two_anchor
            p_curr = evaluate_models(65305.06, nov15, cal)
            p_up = evaluate_models(118368.0, nov15, cal)
            assert abs(p_curr.m3_price - 111.62) < 0.05
            assert abs(p_up.m3_price - 414.92) < 0.05
    assert abs(pv_annuity_factor(5.0, 0.0) - 5.0) < 1e-9
    assert pv_annuity_factor(5.0, 0.10) < 5.0


def test_conversion_aware_nav_converts_itm_tranches() -> None:
    """At very high BTC prices, convertible tranches convert from debt into shares."""
    nov15 = ERA_DATA["Mid 2026 (Buyback-Heavy ATM)"]
    _, eff_low, debt_low = compute_nav_details(
        60000.0, nov15, conversion_aware=True, debt_tranches=CURRENT_DEBT_TRANCHES
    )
    assert debt_low == 0.0
    assert abs(eff_low - nov15.shares_millions * 1e6) < 1.0

    _, eff_high, debt_high = compute_nav_details(
        250000.0, nov15, conversion_aware=True, debt_tranches=CURRENT_DEBT_TRANCHES
    )
    assert debt_high > 2_000_000_000.0
    assert eff_high > nov15.shares_millions * 1e6 + 10_000_000


def test_cash_runway_exhaustion_matches_put_wall() -> None:
    """Verify Base Freeze, Dividend Triage, and Carry-Only runway exhaustion dates."""
    base = simulate_cash_runway(RunwayParams(label="base"))
    triage = simulate_cash_runway(
        RunwayParams(label="triage", pay_strd=False, pay_strk_in_stock=True)
    )
    refi = simulate_cash_runway(RunwayParams(label="refi", honor_puts_in_cash=False))

    assert base.exhaustion_date == "2028-04"
    assert triage.exhaustion_date == "2028-06"
    assert refi.exhaustion_date == "2030-10"
    assert base.cash_end_2029_usd < triage.cash_end_2029_usd < refi.cash_end_2029_usd


def test_solvency_ladder_strictly_monotonic_by_seniority() -> None:
    """Legal seniority Debt > STRF > STRC > STRE > STRK > STRD must have rising breakevens."""
    df = compute_solvency_ladder(
        btc_holdings=855_000,
        usd_assets_usd=4_777_400_000.0,
        debt_tranches=CURRENT_DEBT_TRANCHES,
        preferred_stack=CURRENT_PREFERRED_STACK,
    )
    ex_cash = list(df["BTC Breakeven (Ex-Cash / Depleted)"])
    assert all(b > a for a, b in zip(ex_cash, ex_cash[1:]))
    assert 7_500 < ex_cash[0] < 8_500       # Debt insolvency ex-cash ~$7,937
    assert 20_000 < ex_cash[-1] < 22_000    # Common equity zero ex-cash ~$20,784


def test_strc_buyback_parity_algebra() -> None:
    """ATM-funded STRC repurchase is NAV-accretive iff mNAV > STRC / 100."""
    acc = compute_buyback_parity(mnav=0.962, strc_price=94.45, nav_total_usd=37.67e9)
    dil = compute_buyback_parity(mnav=0.920, strc_price=94.45, nav_total_usd=37.67e9)
    eq = compute_buyback_parity(mnav=0.9445, strc_price=94.45, nav_total_usd=37.67e9)

    assert acc.is_nav_accretive and acc.nav_change_pct_per_100m > 0
    assert (not dil.is_nav_accretive) and dil.nav_change_pct_per_100m < 0
    assert math.isclose(eq.nav_change_pct_per_100m, 0.0, abs_tol=1e-9)
    assert acc.btc_per_share_change_pct_per_100m < 0


def test_liquidation_stress_and_premium_history_no_nans() -> None:
    """Stress matrix and premium history generate clean, finite core outputs."""
    stress = compute_btc_liquidation_stress(
        btc_prices=[20000, 49236.99, 100000],
        btc_holdings=855_000,
        usd_assets_usd=4_777_400_000.0,
        basic_shares=455_550_000.0,
        cash_deficit_through_2029_usd=6_210_000_000.0,
        debt_principal_usd=6_753_553_000.0,
        preferred_notional_usd=10_990_000_000.0,
    )
    assert len(stress) == 3
    assert stress.iloc[0]["Post-2029 Common Equity ($B)"] < 0
    assert stress.iloc[1]["Post-2029 Common Equity ($B)"] > 20

    hist = build_premium_history_df(ERA_DATA)
    assert len(hist) == len(ERA_DATA)
    assert hist["Premium"].notna().all()
    assert hist["NAV / Share"].notna().all()
