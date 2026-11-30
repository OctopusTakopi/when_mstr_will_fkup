"""Strategy Inc (MSTR) Valuation, Credit Stress & Survival Engine.

Run locally with:

    python -m streamlit run main.py

Educational quantitative research dashboard — not investment advice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

from data import (
    CURRENT_DEBT_TRANCHES,
    CURRENT_PREFERRED_STACK,
    DEFAULT_SOFR_FLOOR,
    ERA_DATA,
    MSTR_ATM_REMAINING_USD,
    PREFERRED_REPURCHASE_REMAINING_USD,
    REFERENCE_MARKET_SNAPSHOT,
    LiveMarketSnapshot,
)
from model import (
    RunwayParams,
    build_premium_history_df,
    calibrate_models,
    compute_btc_liquidation_stress,
    compute_buyback_parity,
    compute_solvency_ladder,
    evaluate_models,
    simulate_cash_runway,
)

st.set_page_config(
    page_title="MSTR Valuation & Survival Engine",
    page_icon="📉",
    layout="wide",
)

st.title("Strategy Inc (MSTR) — Valuation, Credit Stress & Survival Engine")
st.caption(
    "SEC-reconciled balance sheet (Q3 2026 Form 10-Q + Form 8-Ks through Nov 29, 2026; "
    "Class A + 19.64M Class B shares). Combines levered NAV valuation models with a "
    "monthly debt-put & dividend runway simulator."
)


# ---------------------------------------------------------------------------
# 1. LIVE MARKET FETCH (ALL CAPITAL-STACK TICKERS)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900)
def fetch_live_market_snapshot() -> LiveMarketSnapshot | None:
    """Fetch latest closes for BTC, MSTR, preferreds (STRC/STRF/STRK/STRD), and EUR/USD."""
    tickers = {
        "btc_usd": "BTC-USD",
        "mstr": "MSTR",
        "strc": "STRC",
        "strf": "STRF",
        "strk": "STRK",
        "strd": "STRD",
        "eurusd": "EURUSD=X",
    }
    vals: dict[str, float] = {}
    as_of = REFERENCE_MARKET_SNAPSHOT.as_of
    try:
        for key, sym in tickers.items():
            hist = yf.Ticker(sym).history(period="5d")
            if hist.empty:
                return None
            vals[key] = float(hist["Close"].iloc[-1])
            if key == "mstr":
                as_of = hist.index[-1].strftime("%Y-%m-%d")
        return LiveMarketSnapshot(
            as_of=as_of,
            btc_usd=vals["btc_usd"],
            mstr=vals["mstr"],
            strc=vals["strc"],
            strf=vals["strf"],
            strk=vals["strk"],
            strd=vals["strd"],
            eurusd=vals["eurusd"],
            is_live=True,
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 2. SIDEBAR CONTROLS
# ---------------------------------------------------------------------------
era_names = list(ERA_DATA.keys())
st.sidebar.header("1. Balance Sheet Snapshot")
selected_era_name = st.sidebar.selectbox(
    "SEC Filing Profile",
    era_names,
    index=len(era_names) - 1,
)
profile = ERA_DATA[selected_era_name]
if profile.notes:
    st.sidebar.caption(profile.notes)

st.sidebar.markdown("---")
st.sidebar.header("2. Market Price Anchor")
use_live = st.sidebar.checkbox("Override with Live Spot Prices (yfinance)", value=False)

market_snap = REFERENCE_MARKET_SNAPSHOT
if use_live:
    live = fetch_live_market_snapshot()
    if live is not None:
        market_snap = live
        anchor_btc = live.btc_usd
        anchor_mstr = live.mstr
    else:
        st.sidebar.warning("Live yfinance fetch failed; using era historical anchor.")
        anchor_btc = profile.historical_btc_price
        anchor_mstr = profile.historical_mstr_price
else:
    anchor_btc = profile.historical_btc_price
    anchor_mstr = profile.historical_mstr_price

col_sb1, col_sb2 = st.sidebar.columns(2)
col_sb1.metric("Anchor BTC", f"${anchor_btc:,.0f}")
col_sb2.metric("Anchor MSTR", f"${anchor_mstr:,.2f}")

st.sidebar.markdown("---")
st.sidebar.header("3. Valuation Model Settings")
floor_btc = st.sidebar.slider(
    "Cyclical Floor BTC Price ($)",
    min_value=15000,
    max_value=45000,
    value=int(profile.floor_btc),
    step=1000,
    help="BTC level at which MSTR trades at its distressed multiple floor.",
)
floor_multiple = st.sidebar.slider(
    "Distressed Multiple Floor (x NAV)",
    min_value=0.50,
    max_value=1.00,
    value=0.75,
    step=0.05,
    help="Allows Model 2 & Model 3 to calibrate cleanly even when MSTR trades at a "
    "closed-end fund discount (< 1.0x NAV).",
)
conversion_aware = st.sidebar.checkbox(
    "Conversion-Aware Convertible Debt",
    value=True,
    help="Automatically converts each convertible tranche from debt to shares once "
    "implied MSTR exceeds its strike ($149.77–$672.40).",
)
include_itm_awards = st.sidebar.checkbox(
    "Include ITM Equity Awards (+3.87M sh)",
    value=False,
    help="Adds 3.12M options (avg strike $43.90) + 0.75M RSUs/PSUs from Q3 10-Q Note 9.",
)
auto_calibrate = st.sidebar.checkbox("Auto-Calibrate Model 2 Slope", value=True)
manual_denom = st.sidebar.slider(
    "Manual Model 2 Denominator",
    min_value=50000,
    max_value=200000,
    value=120600,
    step=1000,
    disabled=auto_calibrate,
)

st.sidebar.markdown("---")
st.sidebar.header("4. Model 3: Carry Drag")
carry_horizon_years = st.sidebar.slider(
    "Carry Horizon (Years)",
    min_value=0,
    max_value=15,
    value=5,
    step=1,
)
carry_discount_rate = st.sidebar.slider(
    "Carry Discount Rate (%)",
    min_value=0.0,
    max_value=15.0,
    value=0.0,
    step=0.5,
    help="0% = undiscounted horizon sum (C × T); >0% = present value annuity of carry.",
) / 100.0

# ---------------------------------------------------------------------------
# 3. CALIBRATE CORE VALUATION ENGINE
# ---------------------------------------------------------------------------
cal = calibrate_models(
    profile=profile,
    anchor_btc=anchor_btc,
    anchor_mstr=anchor_mstr,
    floor_btc=float(floor_btc),
    floor_multiple=float(floor_multiple),
    auto_calibrate=auto_calibrate,
    manual_denominator=float(manual_denom),
    carry_horizon_years=float(carry_horizon_years),
    carry_discount_rate=carry_discount_rate,
    conversion_aware=conversion_aware,
    include_itm_awards=include_itm_awards,
)

nav_total_usd = (
    anchor_btc * profile.btc_holdings
    + profile.total_usd_assets_billions * 1e9
    - profile.senior_claims_billions * 1e9
)
buyback_parity = compute_buyback_parity(
    mnav=cal.observed_mnav,
    strc_price=market_snap.strc,
    nav_total_usd=nav_total_usd,
)

# Era-specific common equity zero lines (for Tab 1 chart — stays accurate for 2023/2024/2025 eras too)
era_common_zero_with_cash = max(
    0.0,
    (profile.senior_claims_billions - profile.total_usd_assets_billions)
    * 1e9
    / profile.btc_holdings,
)
era_common_zero_ex_cash = (
    profile.senior_claims_billions * 1e9 / profile.btc_holdings
)

# Current capital-stack solvency ladder (always anchored to latest Nov 29, 2026 balance sheet)
latest_profile = ERA_DATA[era_names[-1]]
solvency_df = compute_solvency_ladder(
    btc_holdings=latest_profile.btc_holdings,
    usd_assets_usd=latest_profile.total_usd_assets_billions * 1e9,
    eurusd=market_snap.eurusd,
)
common_zero_with_cash = float(
    solvency_df.iloc[-1]["BTC Breakeven (Incl. USD Assets)"]
)
common_zero_ex_cash = float(
    solvency_df.iloc[-1]["BTC Breakeven (Ex-Cash / Depleted)"]
)
strc_row = solvency_df[solvency_df["Ticker"] == "STRC"].iloc[0]
strc_zero_ex_cash = float(strc_row["BTC Breakeven (Ex-Cash / Depleted)"])
debt_zero_ex_cash = float(solvency_df.iloc[0]["BTC Breakeven (Ex-Cash / Depleted)"])

# ---------------------------------------------------------------------------
# 4. TOP CREDIT & VALUATION STATUS STRIP
# ---------------------------------------------------------------------------
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric(
    "Basic NAV / Share",
    f"${cal.anchor_nav_per_share:,.2f}",
    delta=f"{profile.shares_millions:.2f}M sh (A+B)",
    delta_color="off",
)
c2.metric(
    "Equity mNAV (P / NAV)",
    f"{cal.observed_mnav:.3f}x",
    delta="DISCOUNT TO NAV" if cal.observed_mnav < 1.0 else "Premium to NAV",
    delta_color="inverse" if cal.observed_mnav < 1.0 else "normal",
)
c3.metric(
    "EV / BTC Value",
    f"{cal.ev_mnav:.3f}x",
    delta=f"Debt ${profile.debt_principal_billions:.2f}B + Pref ${profile.preferred_billions:.2f}B",
    delta_color="off",
)
c4.metric(
    f"STRC ({market_snap.as_of})",
    f"${market_snap.strc:.2f}",
    delta=f"{buyback_parity.strc_effective_yield * 100:.2f}% eff. yield",
    delta_color="inverse" if market_snap.strc < 98.0 else "off",
)
c5.metric(
    "ATM→STRC Parity Spread",
    f"{buyback_parity.accretion_spread:+.3f}x",
    delta=(
        f"mNAV vs {buyback_parity.parity_threshold_mnav:.3f}x"
        + (" (Accretive)" if buyback_parity.is_nav_accretive else " (DILUTIVE)")
    ),
    delta_color="normal" if buyback_parity.is_nav_accretive else "inverse",
)
carry_cov_yrs = (
    profile.total_usd_assets_billions / profile.annual_carry_billions
    if profile.annual_carry_billions > 0
    else float("inf")
)
c6.metric(
    "USD Carry Coverage",
    f"{carry_cov_yrs:.2f} yrs" if np.isfinite(carry_cov_yrs) else "∞",
    delta=f"${profile.total_usd_assets_billions:.2f}B / ${profile.annual_carry_billions:.2f}B yr",
    delta_color="off",
)

if cal.observed_mnav < 1.0 or market_snap.strc < 96.0:
    st.warning(
        f"**Credit & Flywheel Stress Alert:** MSTR mNAV is **{cal.observed_mnav:.3f}x** "
        f"(below 1.0x NAV issuance break-even) and STRC is **${market_snap.strc:.2f}** "
        f"({buyback_parity.strc_effective_yield * 100:.2f}% yield). "
        f"USD Cash is down to **${profile.usd_cash_billions * 1e3:.1f}M** and preferred "
        f"buyback authorization has **${PREFERRED_REPURCHASE_REMAINING_USD / 1e6:.1f}M** remaining."
    )

# ---------------------------------------------------------------------------
# 5. FOUR-TAB DASHBOARD
# ---------------------------------------------------------------------------
tab_val, tab_runway, tab_flywheel, tab_math = st.tabs(
    [
        "📊 Valuation & Curves",
        "💀 Survival & Cash Runway",
        "📈 Premium & STRC Flywheel",
        "🧮 Mathematical Derivations",
    ]
)

# ===========================================================================
# TAB 1: VALUATION & PRICE CURVES
# ===========================================================================
with tab_val:
    st.subheader(f"Active Balance Sheet: {selected_era_name} (as of {profile.as_of})")

    lookup_min = 15000
    lookup_max = max(160000, int(anchor_btc * 1.4))
    default_lookup = int(min(max(anchor_btc, lookup_min), lookup_max))

    lookup_btc = st.slider(
        "Simulate Target Bitcoin Spot Price ($)",
        min_value=lookup_min,
        max_value=lookup_max,
        value=default_lookup,
        step=500,
    )
    pt = evaluate_models(float(lookup_btc), profile, cal)

    m1c, m2c, m3c, m4c, m5c = st.columns(5)
    m1c.metric("Model 1: Linear Fit", f"${pt.m1_price:,.2f}")
    m2c.metric(
        "Pure 1x Levered NAV",
        f"${pt.nav_per_share:,.2f}",
        delta=(
            f"-${pt.converted_debt_usd / 1e9:.2f}B debt converted"
            if pt.converted_debt_usd > 0
            else "No converts ITM"
        ),
        delta_color="off",
    )
    m3c.metric(
        f"Model 2 ({pt.m2_multiple:.2f}x)",
        f"${pt.m2_price:,.2f}",
    )
    m4c.metric(
        f"Model 3 Carry-Adj NAV ({carry_horizon_years}y)",
        f"${pt.m3_nav_per_share:,.2f}",
    )
    m5c.metric(
        f"Model 3 Target ({pt.m3_multiple:.2f}x)",
        f"${pt.m3_price:,.2f}",
        delta=f"${pt.m3_price - pt.m2_price:+,.2f} vs M2",
    )

    # Trajectory Chart
    btc_axis = np.linspace(lookup_min, lookup_max, 300)
    pts = [evaluate_models(float(bx), profile, cal) for bx in btc_axis]

    fig_val = go.Figure()
    fig_val.add_trace(
        go.Scatter(
            x=btc_axis,
            y=[p.m1_price for p in pts],
            mode="lines",
            name="Model 1: Linear Fit",
            line=dict(color="#eab308", width=2),
        )
    )
    fig_val.add_trace(
        go.Scatter(
            x=btc_axis,
            y=[p.nav_per_share for p in pts],
            mode="lines",
            name="1.0x Levered NAV",
            line=dict(color="#8b5cf6", width=2, dash="dash"),
        )
    )
    fig_val.add_trace(
        go.Scatter(
            x=btc_axis,
            y=[p.m2_price for p in pts],
            mode="lines",
            name=f"Model 2: Calibrated ({floor_multiple:.2f}x floor)",
            line=dict(color="#f97316", width=3.5),
        )
    )
    fig_val.add_trace(
        go.Scatter(
            x=btc_axis,
            y=[p.m3_price for p in pts],
            mode="lines",
            name=f"Model 3: PV Carry ({carry_horizon_years}y @ {carry_discount_rate*100:.1f}%)",
            line=dict(color="#10b981", width=3, dash="dot"),
        )
    )

    # Observed anchors
    ax_x = [anchor_btc]
    ax_y = [anchor_mstr]
    ax_lbl = [f"Anchor (${anchor_mstr:.2f})"]
    if cal.m3_two_anchor and cal.m3_upper_btc and cal.m3_upper_mstr:
        ax_x.append(cal.m3_upper_btc)
        ax_y.append(cal.m3_upper_mstr)
        ax_lbl.append("STRC IPO (Jul 2025)")

    fig_val.add_trace(
        go.Scatter(
            x=ax_x,
            y=ax_y,
            mode="markers+text",
            marker=dict(size=10, color="#3b82f6"),
            text=ax_lbl,
            textposition="top center",
            name="Observed Market Anchors",
        )
    )
    fig_val.add_trace(
        go.Scatter(
            x=[lookup_btc],
            y=[pt.m2_price],
            mode="markers",
            marker=dict(size=13, color="#ef4444", symbol="cross"),
            name="Selected Target (Model 2)",
        )
    )

    # Solvency vertical guidelines (era-specific)
    if lookup_min <= era_common_zero_with_cash <= lookup_max:
        fig_val.add_vline(
            x=era_common_zero_with_cash,
            line=dict(color="#ef4444", width=1.5, dash="dashdot"),
            annotation_text=f"Common Equity = $0 (${era_common_zero_with_cash:,.0f})",
            annotation_position="top right",
        )
    if (
        era_common_zero_ex_cash > era_common_zero_with_cash + 500
        and lookup_min <= era_common_zero_ex_cash <= lookup_max
    ):
        fig_val.add_vline(
            x=era_common_zero_ex_cash,
            line=dict(color="#f97316", width=1.2, dash="dot"),
            annotation_text=f"Ex-Cash Equity = $0 (${era_common_zero_ex_cash:,.0f})",
            annotation_position="bottom right",
        )

    fig_val.update_layout(
        title="MSTR Price Trajectory vs. Bitcoin Spot (with Solvency Thresholds)",
        xaxis_title="Bitcoin Spot Price (USD)",
        yaxis_title="Implied MSTR Share Price (USD)",
        hovermode="x unified",
        height=540,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_val, width="stretch")

    # Valuation Comparison Matrix
    st.subheader("Valuation Matrix")
    grid_btc = sorted(
        set(
            [
                20000,
                30000,
                40000,
                50000,
                round(anchor_btc),
                70000,
                80000,
                100000,
                120000,
                150000,
            ]
        )
    )
    mat_rows = []
    for bx in grid_btc:
        p = evaluate_models(float(bx), profile, cal)
        mat_rows.append(
            {
                "BTC Price": f"${bx:,.0f}",
                "Model 1 (Linear)": f"${p.m1_price:,.2f}",
                "1x NAV": f"${p.nav_per_share:,.2f}",
                "M2 Mult": f"{p.m2_multiple:.2f}x",
                "Model 2": f"${p.m2_price:,.2f}",
                "M3 Carry NAV": f"${p.m3_nav_per_share:,.2f}",
                "Model 3": f"${p.m3_price:,.2f}",
                "Converts Triggered": (
                    f"${p.converted_debt_usd / 1e9:.2f}B"
                    if p.converted_debt_usd > 0
                    else "—"
                ),
            }
        )
    st.dataframe(pd.DataFrame(mat_rows), width="stretch", hide_index=True)


# ===========================================================================
# TAB 2: SURVIVAL & CASH RUNWAY ("WHEN MSTR WILL FKUP")
# ===========================================================================
with tab_runway:
    st.subheader("Frozen-Market Liquidity Waterfall & Debt Put Wall (Dec 2026 – Nov 2030)")
    st.caption(
        f"Simulates Strategy's ${latest_profile.usd_reserve_billions:.2f}B USD Reserve + "
        f"${latest_profile.usd_cash_billions * 1e3:.1f}M USD Cash against exact Q3 2026 10-Q "
        "preferred dividends and convertible note put dates assuming ZERO new ATM issuance and ZERO BTC sales."
    )

    with st.expander("Customize Defense & Cash Flow Assumptions", expanded=True):
        rc1, rc2, rc3, rc4 = st.columns(4)
        pay_strd = rc1.checkbox("Pay Non-Cumulative STRD ($140M/yr)", value=True)
        pay_strk_stock = rc1.checkbox("Pay STRK in MSTR Stock (-$112M/yr)", value=False)
        strc_stepdown = rc2.checkbox(
            "Step-Down STRC -25 bps/mo to SOFR",
            value=False,
            help=f"Per STRC Certificate of Designations, max cut is 25 bps/mo down to ~{DEFAULT_SOFR_FLOOR*100:.2f}% SOFR (requires no arrears).",
        )
        honor_puts = rc2.checkbox("Honor Convertible Puts in Cash", value=True)
        cash_yield_pct = rc3.slider("USD Reserve Yield (%)", 0.0, 6.0, 3.5, 0.25)
        sw_burn_m = rc3.slider("Core Software + Corp Burn ($M/yr)", 0, 120, 50, 5)
        weekly_buyback_m = rc4.slider(
            "Ongoing STRC Buybacks ($M/wk)",
            0,
            250,
            0,
            25,
            help=(
                "Remaining board authorization as of Nov 29 is "
                f"${PREFERRED_REPURCHASE_REMAINING_USD / 1e6:.1f}M."
            ),
        )
        buyback_weeks = rc4.slider("Buyback Duration (Weeks)", 0, 26, 2, 1)

    custom_params = RunwayParams(
        label="Custom Scenario",
        pay_strd=pay_strd,
        pay_strk_in_stock=pay_strk_stock,
        strc_stepdown_to_sofr=strc_stepdown,
        honor_puts_in_cash=honor_puts,
        cash_yield=cash_yield_pct / 100.0,
        software_burn_annual_usd=sw_burn_m * 1e6,
        weekly_strc_buyback_usd=weekly_buyback_m * 1e6,
        buyback_weeks_cap=buyback_weeks,
        assumed_mstr_price_for_puts=anchor_mstr,
        eurusd=market_snap.eurusd,
    )
    base_res = simulate_cash_runway(
        RunwayParams(
            label="A. Base Freeze (All Divs + All Puts)",
            eurusd=market_snap.eurusd,
            assumed_mstr_price_for_puts=anchor_mstr,
        )
    )
    triage_res = simulate_cash_runway(
        RunwayParams(
            label="B. Dividend Triage (No STRD, STRK in Stock)",
            pay_strd=False,
            pay_strk_in_stock=True,
            eurusd=market_snap.eurusd,
            assumed_mstr_price_for_puts=anchor_mstr,
        )
    )
    refi_res = simulate_cash_runway(
        RunwayParams(
            label="C. Refinance Debt Puts (Carry-Only)",
            honor_puts_in_cash=False,
            eurusd=market_snap.eurusd,
            assumed_mstr_price_for_puts=anchor_mstr,
        )
    )
    custom_res = simulate_cash_runway(custom_params)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Custom Cash Exhaustion",
        custom_res.exhaustion_date or "Survives > 4 yrs",
        delta=(
            f"{custom_res.months_to_exhaustion} months"
            if custom_res.months_to_exhaustion is not None
            else "Positive through 2030"
        ),
        delta_color="inverse" if custom_res.exhaustion_date else "normal",
    )
    k2.metric(
        "12m Reserve Floor Breach",
        custom_res.policy_breach_date or "Never",
        delta="Board policy threshold",
        delta_color="off",
    )
    gap_2029_usd = max(0.0, -custom_res.cash_end_2029_usd)
    k3.metric(
        "Cash Gap Through End-2029",
        f"${gap_2029_usd / 1e9:.2f}B",
        delta=f"Puts paid: ${custom_res.total_puts_paid_usd / 1e9:.2f}B",
        delta_color="inverse" if gap_2029_usd > 0 else "normal",
    )
    k4.metric(
        "Common Equity = $0 (Ex-Cash)",
        f"${common_zero_ex_cash:,.0f} / BTC",
        delta=f"${common_zero_with_cash:,.0f} incl. USD assets",
        delta_color="off",
    )
    k5.metric(
        "Debt Bankruptcy (Ex-Cash)",
        f"${debt_zero_ex_cash:,.0f} / BTC",
        delta=f"STRC impaired < ${strc_zero_ex_cash:,.0f}",
        delta_color="off",
    )

    # Chart 2A: Monthly Cash Runway Waterfall
    fig_run = make_subplots(specs=[[{"secondary_y": True}]])
    sched_c = custom_res.schedule
    fig_run.add_trace(
        go.Bar(
            x=sched_c["date"],
            y=sched_c["puts_m"] / 1e3,
            name="Debt Put Outflows ($B, right)",
            marker_color="rgba(239, 68, 68, 0.35)",
        ),
        secondary_y=True,
    )
    fig_run.add_trace(
        go.Bar(
            x=sched_c["date"],
            y=(sched_c["dividends_m"] + sched_c["debt_interest_m"]) / 1e3,
            name="Monthly Div + Int Outflows ($B, right)",
            marker_color="rgba(249, 115, 22, 0.30)",
        ),
        secondary_y=True,
    )

    for res, color, dash, width in [
        (base_res, "#ef4444", "solid", 2.0),
        (triage_res, "#f59e0b", "dash", 2.0),
        (refi_res, "#10b981", "dot", 2.5),
        (custom_res, "#3b82f6", "solid", 3.5),
    ]:
        fig_run.add_trace(
            go.Scatter(
                x=res.schedule["date"],
                y=res.schedule["cash_balance_b"],
                mode="lines",
                name=res.params.label,
                line=dict(color=color, dash=dash, width=width),
            ),
            secondary_y=False,
        )

    fig_run.add_trace(
        go.Scatter(
            x=sched_c["date"],
            y=sched_c["policy_floor_b"],
            mode="lines",
            name="Board 12m Reserve Policy Floor",
            line=dict(color="#94a3b8", dash="dashdot", width=1.5),
        ),
        secondary_y=False,
    )
    fig_run.add_hline(y=0.0, line=dict(color="#dc2626", width=1.5))
    fig_run.add_vrect(
        x0="2028-02-15",
        x1="2028-09-30",
        fillcolor="rgba(239, 68, 68, 0.08)",
        line_width=0,
        annotation_text="2028 Put Wall ($4.90B)",
        annotation_position="top left",
    )
    fig_run.update_layout(
        title="Monthly USD Liquidity Runway Across Stress Regimes (Zero ATM, Zero BTC Sales)",
        barmode="stack",
        hovermode="x unified",
        height=490,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig_run.update_yaxes(title_text="Cumulative USD Balance ($B)", secondary_y=False)
    fig_run.update_yaxes(
        title_text="Monthly Cash Outflow ($B)", secondary_y=True, range=[0, 3.0]
    )
    st.plotly_chart(fig_run, width="stretch")

    # Chart 2B & 2C Side-by-Side: Capital Stack Solvency Ladder + BTC Liquidation Stress
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### Capital Stack Seniority & BTC Liquidation Thresholds")
        fig_lad = go.Figure()
        fig_lad.add_trace(
            go.Bar(
                y=solvency_df["Layer"],
                x=solvency_df["BTC Breakeven (Incl. USD Assets)"],
                name="Today (Incl. $4.90B USD Assets)",
                orientation="h",
                marker_color="#3b82f6",
                text=[
                    f"${v:,.0f}"
                    for v in solvency_df["BTC Breakeven (Incl. USD Assets)"]
                ],
                textposition="auto",
            )
        )
        fig_lad.add_trace(
            go.Bar(
                y=solvency_df["Layer"],
                x=solvency_df["BTC Breakeven (Ex-Cash / Depleted)"],
                name="If USD Assets Burned to $0",
                orientation="h",
                marker_color="#ef4444",
                text=[
                    f"${v:,.0f}"
                    for v in solvency_df["BTC Breakeven (Ex-Cash / Depleted)"]
                ],
                textposition="auto",
            )
        )
        fig_lad.add_vline(
            x=anchor_btc,
            line=dict(color="#10b981", dash="dash", width=2),
            annotation_text=f"Spot BTC ${anchor_btc:,.0f}",
            annotation_position="top left",
        )
        fig_lad.update_layout(
            barmode="group",
            xaxis_title="BTC Price Where Seniority Layer Is Impaired (USD)",
            yaxis=dict(autorange="reversed"),
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_lad, width="stretch")

    with col_r:
        st.markdown("#### Forced BTC Liquidation to Cross 2028–2029 Debt Wall")
        stress_prices = [15000, 20000, 25000, 30000, 40000, 50000, 61381, 80000, 100000]
        stress_df = compute_btc_liquidation_stress(
            btc_prices=stress_prices,
            btc_holdings=latest_profile.btc_holdings,
            usd_assets_usd=latest_profile.total_usd_assets_billions * 1e9,
            basic_shares=latest_profile.shares_millions * 1e6,
            cash_deficit_through_2029_usd=gap_2029_usd,
            debt_principal_usd=latest_profile.debt_principal_billions * 1e9,
            preferred_notional_usd=latest_profile.preferred_billions * 1e9,
        )
        fig_liq = make_subplots(specs=[[{"secondary_y": True}]])
        fig_liq.add_trace(
            go.Bar(
                x=[f"${int(p):,}" for p in stress_df["BTC Price"]],
                y=stress_df["% Stack Sold"],
                name="% BTC Stack Sold (Left)",
                marker_color="#f97316",
                text=[f"{v:.1f}%" for v in stress_df["% Stack Sold"]],
                textposition="outside",
            ),
            secondary_y=False,
        )
        fig_liq.add_trace(
            go.Scatter(
                x=[f"${int(p):,}" for p in stress_df["BTC Price"]],
                y=stress_df["Post-2029 Common Equity ($B)"],
                mode="lines+markers",
                name="Post-2029 Common Equity ($B, Right)",
                line=dict(color="#10b981", width=3),
                marker=dict(size=8),
            ),
            secondary_y=True,
        )
        fig_liq.add_hline(y=0.0, secondary_y=True, line=dict(color="#ef4444", dash="dot"))
        fig_liq.update_layout(
            xaxis_title="Assumed Flat BTC Liquidation Price",
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        fig_liq.update_yaxes(
            title_text=f"% of {latest_profile.btc_holdings:,} BTC Sold",
            secondary_y=False,
        )
        fig_liq.update_yaxes(title_text="Residual Common Equity ($B)", secondary_y=True)
        st.plotly_chart(fig_liq, width="stretch")

    # Detailed Debt Put Wall & Stress Tables
    col_t1, col_t2 = st.columns([1.05, 1.35])
    with col_t1:
        st.markdown("#### Convertible Debt Put Schedule (Q3 2026 10-Q Note 6)")
        debt_rows = [
            {
                "Instrument": tr.name,
                "Principal": f"${tr.principal_usd / 1e6:,.1f}M",
                "Coupon": f"{tr.coupon_rate * 100:.3f}%",
                "Put Date": tr.put_date.isoformat(),
                "Maturity": tr.maturity_date.isoformat(),
                "Conv. Strike": (
                    f"${tr.conversion_price:,.2f}" if tr.conversion_price else "N/A"
                ),
                "Status vs Anchor": (
                    "Secured"
                    if tr.secured
                    else (
                        "ITM (Convert)"
                        if tr.conversion_price and anchor_mstr >= tr.conversion_price
                        else f"OTM ({(tr.conversion_price / anchor_mstr - 1) * 100:+.0f}%)"
                    )
                ),
            }
            for tr in CURRENT_DEBT_TRANCHES
        ]
        st.dataframe(pd.DataFrame(debt_rows), width="stretch", hide_index=True)

    with col_t2:
        st.markdown(f"#### BTC Liquidation Stress Matrix (2029 Gap = ${gap_2029_usd / 1e9:.2f}B)")
        disp_stress = stress_df.copy()
        disp_stress["BTC Price"] = disp_stress["BTC Price"].map(lambda x: f"${x:,.0f}")
        disp_stress["BTC Value ($B)"] = disp_stress["BTC Value ($B)"].map(lambda x: f"${x:.2f}B")
        disp_stress["Current NAV / Share"] = disp_stress["Current NAV / Share"].map(
            lambda x: f"${x:,.2f}"
        )
        disp_stress["Asset / Debt"] = disp_stress["Asset / Debt"].map(lambda x: f"{x:.2f}x")
        disp_stress["Asset / (Debt + Pref)"] = disp_stress["Asset / (Debt + Pref)"].map(
            lambda x: f"{x:.2f}x"
        )
        disp_stress["BTC Sold Through 2029"] = disp_stress["BTC Sold Through 2029"].map(
            lambda x: f"{x:,.0f}"
        )
        disp_stress["% Stack Sold"] = disp_stress["% Stack Sold"].map(lambda x: f"{x:.1f}%")
        disp_stress["Post-2029 Common Equity ($B)"] = disp_stress[
            "Post-2029 Common Equity ($B)"
        ].map(lambda x: f"${x:+.2f}B")
        st.dataframe(
            disp_stress.drop(columns=["Remaining BTC"]),
            width="stretch",
            hide_index=True,
        )


# ===========================================================================
# TAB 3: PREMIUM HISTORY & STRC FLYWHEEL
# ===========================================================================
with tab_flywheel:
    st.subheader("Historical mNAV Premium vs. BTC-per-Share & Issuance Break-Even")
    st.caption(
        "Reconciled to Basic Shares Outstanding (Class A + 19.64M Class B). "
        "ATM-funded BTC only increases coin per share when observed mNAV exceeds "
        "the break-even multiple (BTC value / NAV) / f."
    )

    prem_df = build_premium_history_df(ERA_DATA)

    fig_prem = make_subplots(specs=[[{"secondary_y": True}]])
    fig_prem.add_trace(
        go.Scatter(
            x=prem_df["As of"],
            y=prem_df["Premium"],
            mode="lines+markers",
            name="Observed mNAV (P / NAV)",
            line=dict(color="#3b82f6", width=2.5),
            marker=dict(size=7),
            text=prem_df["Era"],
            customdata=np.stack(
                [prem_df["NAV / Share"], prem_df["Anchor MSTR"], prem_df["Basic Shares (M)"]],
                axis=-1,
            ),
            hovertemplate=(
                "%{text}<br>%{x|%Y-%m-%d} — mNAV %{y:.3f}x"
                "<br>NAV/sh $%{customdata[0]:,.2f} | MSTR $%{customdata[1]:,.2f}"
                "<br>Basic Shares %{customdata[2]:.2f}M<extra></extra>"
            ),
        ),
        secondary_y=False,
    )
    fig_prem.add_trace(
        go.Scatter(
            x=prem_df["As of"],
            y=prem_df["Break-even (f=1)"],
            mode="lines+markers",
            name="BTC-Yield Break-Even (100% to BTC)",
            line=dict(color="#8b5cf6", width=1.5, dash="dot"),
            marker=dict(size=5),
        ),
        secondary_y=False,
    )
    fig_prem.add_trace(
        go.Scatter(
            x=prem_df["As of"],
            y=prem_df["Break-even (actual f)"],
            mode="markers",
            name="BTC-Yield Break-Even (Actual 8-K Split f)",
            marker=dict(size=9, symbol="diamond", color="#ef4444"),
        ),
        secondary_y=False,
    )
    fig_prem.add_trace(
        go.Scatter(
            x=prem_df["As of"],
            y=prem_df["BTC per 1M Shares"],
            mode="lines+markers",
            name="BTC per 1M Basic Shares (Right)",
            line=dict(color="#f97316", width=2, dash="dot"),
            marker=dict(size=6, symbol="diamond"),
        ),
        secondary_y=True,
    )
    fig_prem.add_hline(
        y=1.0,
        line=dict(color="#10b981", dash="dash", width=1.5),
        annotation_text="1.0x NAV (Issuance Break-Even)",
        annotation_position="bottom right",
    )

    active_row = prem_df[prem_df["Era"] == selected_era_name].iloc[0]
    fig_prem.add_trace(
        go.Scatter(
            x=[active_row["As of"]],
            y=[active_row["Premium"]],
            mode="markers",
            marker=dict(size=15, color="#ef4444", symbol="circle-open", line=dict(width=3)),
            name="Selected Era",
        ),
        secondary_y=False,
    )
    fig_prem.update_layout(
        height=460,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig_prem.update_yaxes(title_text="mNAV Multiple (x)", secondary_y=False)
    fig_prem.update_yaxes(title_text="BTC per 1M Basic Shares", secondary_y=True)
    st.plotly_chart(fig_prem, width="stretch")

    # Bottom two charts: Liquidity Drain + STRC Buyback Parity Frontier
    col_f1, col_f2 = st.columns(2)

    with col_f1:
        st.markdown("#### Mid-2026 Liquidity Drain vs. STRC Retirement")
        mid26 = prem_df[prem_df["As of"] >= pd.Timestamp("2026-08-01")]
        fig_liq_hist = make_subplots(specs=[[{"secondary_y": True}]])
        fig_liq_hist.add_trace(
            go.Bar(
                x=mid26["As of"],
                y=mid26["USD Reserve ($B)"],
                name="USD Reserve ($B)",
                marker_color="#3b82f6",
            ),
            secondary_y=False,
        )
        fig_liq_hist.add_trace(
            go.Bar(
                x=mid26["As of"],
                y=mid26["USD Cash ($B)"],
                name="USD Cash ($B)",
                marker_color="#10b981",
            ),
            secondary_y=False,
        )
        fig_liq_hist.add_trace(
            go.Scatter(
                x=mid26["As of"],
                y=mid26["STRC Notional ($B)"],
                mode="lines+markers",
                name="STRC Outstanding Notional ($B, Right)",
                line=dict(color="#ef4444", width=3),
                marker=dict(size=7),
            ),
            secondary_y=True,
        )
        fig_liq_hist.update_layout(
            barmode="stack",
            hovermode="x unified",
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        fig_liq_hist.update_yaxes(title_text="USD Assets ($B)", secondary_y=False)
        fig_liq_hist.update_yaxes(title_text="STRC Notional ($B)", secondary_y=True)
        st.plotly_chart(fig_liq_hist, width="stretch")

    with col_f2:
        st.markdown("#### ATM-Funded STRC Buyback Frontier (mNAV vs. STRC Price)")
        strc_grid = np.linspace(70.0, 102.0, 100)
        parity_mnav = strc_grid / 100.0
        fig_par = go.Figure()
        fig_par.add_trace(
            go.Scatter(
                x=strc_grid,
                y=parity_mnav,
                mode="lines",
                name="NAV Parity Line: mNAV = STRC / 100",
                line=dict(color="#f97316", width=2.5, dash="dash"),
            )
        )
        fig_par.add_trace(
            go.Scatter(
                x=np.concatenate([strc_grid, strc_grid[::-1]]),
                y=np.concatenate([parity_mnav, np.full_like(strc_grid, 1.40)]),
                fill="toself",
                fillcolor="rgba(16, 185, 129, 0.12)",
                line=dict(width=0),
                name="NAV-Accretive Buyback Zone",
                hoverinfo="skip",
            )
        )
        fig_par.add_trace(
            go.Scatter(
                x=np.concatenate([strc_grid, strc_grid[::-1]]),
                y=np.concatenate([np.full_like(strc_grid, 0.65), parity_mnav[::-1]]),
                fill="toself",
                fillcolor="rgba(239, 68, 68, 0.12)",
                line=dict(width=0),
                name="NAV-Dilutive Buyback Zone",
                hoverinfo="skip",
            )
        )
        fig_par.add_trace(
            go.Scatter(
                x=[market_snap.strc],
                y=[cal.observed_mnav],
                mode="markers+text",
                marker=dict(size=14, color="#3b82f6", symbol="star"),
                text=[f"Current ({market_snap.strc:.2f}, {cal.observed_mnav:.3f}x)"],
                textposition="top left",
                name="Current Operating Point",
            )
        )
        fig_par.update_layout(
            xaxis_title="STRC Repurchase Price ($)",
            yaxis_title="MSTR Issuance Multiple (mNAV, x)",
            yaxis=dict(range=[0.65, 1.40]),
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_par, width="stretch")

    st.caption(
        f"Per $100M of MSTR ATM sold at {cal.observed_mnav:.3f}x NAV to retire STRC at "
        f"${market_snap.strc:.2f}: NAV/share changes by "
        f"**{buyback_parity.nav_change_pct_per_100m:+.4f}%**, while BTC/share is diluted by "
        f"**{buyback_parity.btc_per_share_change_pct_per_100m:+.4f}%**. "
        f"Remaining MSTR ATM capacity: **${MSTR_ATM_REMAINING_USD / 1e9:.2f}B**."
    )


# ===========================================================================
# TAB 4: MATHEMATICAL DERIVATIONS & CALIBRATION CHECK
# ===========================================================================
with tab_math:
    st.header("Mathematical Specification & Live Calibration Verification")

    st.subheader("1. Capital Structure & Conversion-Aware NAV")
    st.latex(
        r"\text{NAV/sh}(x) = \frac{x \cdot H_{\text{BTC}} + \text{USD}_{\text{Reserve}} + \text{USD}_{\text{Cash}}"
        r" - \bigl(D_{\text{hard}} - D_{\text{conv}}(p)\bigr) - P_{\text{pref}}}"
        r"{S_{\text{basic}} + S_{\text{awards}} + S_{\text{conv}}(p)}"
    )
    st.write(
        f"* **BTC Holdings ($H_{{\\text{{BTC}}}}$):** `{profile.btc_holdings:,} BTC` (100% unencumbered)\n"
        f"* **USD Assets:** `${profile.usd_reserve_billions:.2f}B` USD Reserve + "
        f"`${profile.usd_cash_billions:.4f}B` USD Cash = `${profile.total_usd_assets_billions:.2f}B`\n"
        f"* **Hard Debt Principal ($D_{{\\text{{hard}}}}$):** `${profile.debt_principal_billions:.2f}B` | "
        f"**Preferred Notional ($P_{{\\text{{pref}}}}$):** `${profile.preferred_billions:.2f}B`\n"
        f"* **Basic Shares ($S_{{\\text{{basic}}}}$):** `{profile.shares_millions:.2f}M` "
        f"(Class A + 19.64M Class B, reconciled to Q3 2026 Form 10-Q)"
    )

    st.markdown("---")
    st.subheader("2. Model 2 — Discount-Aware Levered NAV")
    st.latex(
        r"m_2(x) = \max\!\left(m_{\text{floor}},\; m_{\text{floor}} + "
        r"\frac{x - x_{\text{floor}}}{K}\right), \qquad "
        r"K = \frac{x_0 - x_{\text{floor}}}{m_0 - m_{\text{floor}}}"
    )
    st.write(
        f"Allowing $m_{{\\text{{floor}}}} = {floor_multiple:.2f}\\text{{x}} < 1.0\\text{{x}}$ "
        f"lets Model 2 calibrate cleanly in closed-end-fund discount regimes (e.g. `mNAV = 0.96x`)."
    )
    anchor_eval = evaluate_models(anchor_btc, profile, cal)
    m2_err = anchor_eval.m2_price - anchor_mstr
    st.latex(
        rf"\text{{Model 2}}({anchor_btc:,.2f}) = \${anchor_eval.m2_price:,.2f}"
        rf"\quad\text{{vs anchor }}\${anchor_mstr:,.2f}\quad(\Delta = \${m2_err:+,.2f})"
    )
    if abs(m2_err) < max(0.05, 0.005 * anchor_mstr):
        st.success("✅ Model 2 reproduces the active anchor price.")
    else:
        st.warning("⚠️ Model 2 deviates from anchor (manual denominator or anchor ≤ floor).")

    st.markdown("---")
    st.subheader("3. Model 3 — PV Carry-Adjusted NAV (Two-Anchor Regression)")
    st.latex(
        r"\text{CarryDrag}(T, r) = C_{\text{annual}} \cdot "
        r"\begin{cases} T & r = 0 \\ \dfrac{1 - (1+r)^{-T}}{r} & r > 0 \end{cases}"
    )
    st.latex(
        r"\text{NAV}_3(x) = \frac{x \cdot H_{\text{BTC}} + \text{USD}_{\text{Reserve}} + \text{USD}_{\text{Cash}}"
        r" - \text{SeniorClaims} - \text{CarryDrag}(T, r)}{S_{\text{eff}}},"
        r"\qquad m_3(x) = \max(m_{\text{floor}},\; a + b\,x)"
    )
    st.write(
        f"* **Annual Carry ($C_{{\\text{{annual}}}}$):** `${profile.annual_carry_billions:.2f}B/yr` | "
        f"**PV Factor:** `{cal.carry_pv_factor:.3f}x` | "
        f"**Carry Drag:** `${cal.carry_drag_usd / 1e9:.2f}B`\n"
        f"* **Calibration Mode:** `{cal.m3_mode}` ($a = {cal.m3_a:.4f}$, $b = {cal.m3_b:.3e}$)"
    )
    m3_check = (
        rf"\text{{Model 3}}({anchor_btc:,.0f}) = \${anchor_eval.m3_price:,.2f}"
        rf"\;\text{{vs }}\${anchor_mstr:,.2f}"
    )
    if cal.m3_two_anchor and cal.m3_upper_btc and cal.m3_upper_mstr:
        up_eval = evaluate_models(cal.m3_upper_btc, profile, cal)
        m3_check += (
            rf";\quad \text{{Model 3}}({cal.m3_upper_btc:,.0f}) = \${up_eval.m3_price:,.2f}"
            rf"\;\text{{vs }}\${cal.m3_upper_mstr:,.2f}"
        )
    st.latex(m3_check)

    st.markdown("---")
    st.subheader("4. STRC Buyback Accretion & BTC-Yield Break-Even")
    st.latex(
        r"\frac{\Delta\text{NAV}}{\text{NAV}_0} > \frac{\Delta S}{S_0}"
        r"\iff \frac{100}{P_{\text{STRC}}} > \frac{1}{m_{\text{NAV}}}"
        r"\iff m_{\text{NAV}} > \frac{P_{\text{STRC}}}{100}"
    )
    st.latex(
        r"m_{\text{BTC-yield break-even}} = \frac{x \cdot H_{\text{BTC}} / \text{NAV}_0}{f_{\text{BTC}}}"
    )
    st.write(
        "Even when $m_{\\text{NAV}} > P_{\\text{STRC}}/100$ makes ATM-funded STRC retirement "
        "marginally NAV-accretive (and reduces perpetual 12% carry), $f_{\\text{BTC}} = 0$ on "
        "buyback dollars strictly dilutes Bitcoin per share."
    )

    st.markdown("---")
    st.subheader("5. Preferred Stock Legal Seniority Stack (Nov 29, 2026)")
    pref_table = [
        {
            "Rank": p.seniority_rank,
            "Ticker": p.ticker,
            "Shares (M)": f"{p.shares_outstanding / 1e6:.2f}M",
            "Notional ($B)": f"${p.notional_usd(market_snap.eurusd) / 1e9:.3f}B",
            "Rate": f"{p.dividend_rate * 100:.1f}%",
            "Annual Div": f"${p.annual_dividend_usd(market_snap.eurusd) / 1e6:.1f}M",
            "Cumulative": "Yes" if p.cumulative else "No",
            "Stock Payable": "Yes (Class A)" if p.stock_payable else "Cash only",
            "Board Seats": "Yes (4/8 qtrs)" if p.board_rights else "None",
        }
        for p in CURRENT_PREFERRED_STACK
    ]
    st.dataframe(pd.DataFrame(pref_table), width="stretch", hide_index=True)
