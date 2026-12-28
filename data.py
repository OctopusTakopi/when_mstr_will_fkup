"""Primary SEC-filing balance sheet archive and capital stack definitions for Strategy Inc (MSTR).

All historical and 2026 figures are reconciled to Strategy Inc's SEC Form 10-K,
Q3 2026 Form 10-Q (for the period ended September 30, 2026; CIK 0001050446),
and weekly Form 8-K filings through December 27, 2026.

Key conventions
---------------
* ``shares_millions`` is **Basic Shares Outstanding** (Class A + 19.640M Class B),
  reconciled directly to the Q3 2026 Form 10-Q KPI table (421.978M on Sep 30, 2026)
  and rolled backward/forward by exact weekly Form 8-K Class A ATM sales.
* Senior claims are split explicitly into ``debt_principal_billions`` (hard
  indebtedness carrying maturity/put default risk) and ``preferred_billions``
  (perpetual preferred stock stated liquidation preference).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class EraProfile:
    """Point-in-time balance sheet snapshot and market price anchor."""

    name: str
    as_of: str
    btc_holdings: int
    debt_principal_billions: float
    preferred_billions: float
    annual_carry_billions: float
    usd_reserve_billions: float
    usd_cash_billions: float
    shares_millions: float
    historical_btc_price: float
    historical_mstr_price: float
    floor_btc: float
    atm_btc_fraction: float | None = None
    strc_shares_millions: float | None = None
    regression_anchor_btc: float | None = None
    regression_anchor_mstr: float | None = None
    notes: str = ""

    @property
    def senior_claims_billions(self) -> float:
        """Total claims senior to common equity (debt principal + preferred notional)."""
        return self.debt_principal_billions + self.preferred_billions

    @property
    def total_usd_assets_billions(self) -> float:
        """Combined USD Reserve + USD Cash pool."""
        return self.usd_reserve_billions + self.usd_cash_billions


@dataclass(frozen=True)
class DebtTranche:
    """Single debt instrument from Q3 2026 Form 10-Q Note (6)."""

    name: str
    principal_usd: float
    coupon_rate: float
    put_date: date
    maturity_date: date
    conversion_price: float | None
    conversion_shares: int
    interest_months: tuple[int, ...]
    secured: bool = False


@dataclass(frozen=True)
class PreferredSeries:
    """Perpetual preferred stock series from Q3 2026 Form 10-Q Note (10) & Dec 28 8-K.

    Ordered strictly by legal liquidation seniority (Q3 2026 10-Q, Item 1A):
    STRF > STRC > STRE > STRK > STRD.
    """

    ticker: str
    name: str
    seniority_rank: int
    shares_outstanding: int
    stated_amount: float
    currency: str
    dividend_rate: float
    cumulative: bool
    stock_payable: bool
    board_rights: bool
    variable_rate: bool
    daily_dividend_start: date | None

    def notional_usd(self, eurusd: float = 1.0988) -> float:
        fx = eurusd if self.currency == "EUR" else 1.0
        return self.shares_outstanding * self.stated_amount * fx

    def annual_dividend_usd(
        self, eurusd: float = 1.0988, rate_override: float | None = None
    ) -> float:
        rate = self.dividend_rate if rate_override is None else rate_override
        return self.notional_usd(eurusd) * rate


@dataclass(frozen=True)
class LiveMarketSnapshot:
    """Observed spot prices across MSTR's capital stack."""

    as_of: str
    btc_usd: float
    mstr: float
    strc: float
    strf: float
    strk: float
    strd: float
    eurusd: float
    is_live: bool = False


# Reference observed market snapshot (Dec 24, 2026 closes) used as offline
# reference metadata for the STRC/preferred credit metrics when live fetch is off.
REFERENCE_MARKET_SNAPSHOT = LiveMarketSnapshot(
    as_of="2026-12-24",
    btc_usd=49187.50,
    mstr=65.90,
    strc=98.76,
    strf=95.13,
    strk=65.57,
    strd=66.98,
    eurusd=1.0675,
    is_live=False,
)

# Upper empirical regression anchor for Model 3: STRC IPO pricing day (Jul 24, 2025).
STRC_IPO_BTC = 118368.0
STRC_IPO_MSTR = 414.92

# Q3 2026 10-Q Note (9): ~3.124M options (avg strike $43.90), 0.633M RSUs, 0.115M PSUs.
ITM_EQUITY_AWARD_SHARES = 3_872_000
BTC_AGGREGATE_COST_BASIS_USD = 64_420_000_000.0
BTC_AVG_COST_PER_COIN = 75_340.0
PREFERRED_REPURCHASE_REMAINING_USD = 722_500_000.0  # As of Dec 27, 2026 (Dec 28 8-K)
COMMON_REPURCHASE_REMAINING_USD = 1_000_000_000.0
MSTR_ATM_REMAINING_USD = 16_277_000_000.0
DEFAULT_SOFR_FLOOR = 0.0375  # ~3.75% 1M Term SOFR reference floor for STRC CoD cuts

# ---------------------------------------------------------------------------
# Current Debt Stack (Q3 2026 Form 10-Q, Note 6 — unchanged through Dec 27, 2026)
# ---------------------------------------------------------------------------
CURRENT_DEBT_TRANCHES: tuple[DebtTranche, ...] = (
    DebtTranche(
        name="Other Secured Loans",
        principal_usd=39_894_000.0,
        coupon_rate=0.075,
        put_date=date(2026, 12, 31),
        maturity_date=date(2027, 6, 30),
        conversion_price=None,
        conversion_shares=0,
        interest_months=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
        secured=True,
    ),
    DebtTranche(
        name="2028 Convertible Notes (0.625%)",
        principal_usd=1_010_000_000.0,
        coupon_rate=0.00625,
        put_date=date(2027, 9, 15),
        maturity_date=date(2028, 9, 15),
        conversion_price=183.19,
        conversion_shares=5_513_489,
        interest_months=(3, 9),
    ),
    DebtTranche(
        name="2030B Convertible Notes (0.000%)",
        principal_usd=2_000_000_000.0,
        coupon_rate=0.0,
        put_date=date(2028, 3, 1),
        maturity_date=date(2030, 3, 1),
        conversion_price=433.43,
        conversion_shares=4_614_400,
        interest_months=(),
    ),
    DebtTranche(
        name="2029 Convertible Notes (0.000%)",
        principal_usd=1_500_000_000.0,
        coupon_rate=0.0,
        put_date=date(2028, 6, 1),
        maturity_date=date(2029, 12, 1),
        conversion_price=672.40,
        conversion_shares=2_230_800,
        interest_months=(),
    ),
    DebtTranche(
        name="2030A Convertible Notes (0.625%)",
        principal_usd=800_000_000.0,
        coupon_rate=0.00625,
        put_date=date(2028, 9, 15),
        maturity_date=date(2030, 3, 15),
        conversion_price=149.77,
        conversion_shares=5_341_600,
        interest_months=(3, 9),
    ),
    DebtTranche(
        name="2031 Convertible Notes (0.875%)",
        principal_usd=603_659_000.0,
        coupon_rate=0.00875,
        put_date=date(2028, 9, 15),
        maturity_date=date(2031, 3, 15),
        conversion_price=232.72,
        conversion_shares=2_593_923,
        interest_months=(3, 9),
    ),
    DebtTranche(
        name="2032 Convertible Notes (2.250%)",
        principal_usd=800_000_000.0,
        coupon_rate=0.0225,
        put_date=date(2029, 6, 15),
        maturity_date=date(2032, 6, 15),
        conversion_price=204.33,
        conversion_shares=3_915_200,
        interest_months=(6, 12),
    ),
)

# ---------------------------------------------------------------------------
# Current Preferred Stack (Q3 2026 Form 10-Q Note 10 rolled to Dec 27, 2026)
# Exact liquidation seniority per Q3 10-Q Item 1A: STRF > STRC > STRE > STRK > STRD
# ---------------------------------------------------------------------------
CURRENT_PREFERRED_STACK: tuple[PreferredSeries, ...] = (
    PreferredSeries(
        ticker="STRF",
        name="10.00% Perpetual Strife",
        seniority_rank=1,
        shares_outstanding=12_839_689,
        stated_amount=100.0,
        currency="USD",
        dividend_rate=0.10,
        cumulative=True,
        stock_payable=False,
        board_rights=True,
        variable_rate=False,
        daily_dividend_start=date(2027, 1, 1),
    ),
    PreferredSeries(
        ticker="STRC",
        name="Variable Rate Perpetual Stretch",
        seniority_rank=2,
        shares_outstanding=60_769_241,  # 90.965M (Sep 30) - 30.196M (Oct 1-Dec 27 10-Q/8-Ks)
        stated_amount=100.0,
        currency="USD",
        dividend_rate=0.12,
        cumulative=True,
        stock_payable=False,
        board_rights=False,
        variable_rate=True,
        daily_dividend_start=date(2026, 11, 1),
    ),
    PreferredSeries(
        ticker="STRE",
        name="10.00% Perpetual Stream (EUR)",
        seniority_rank=3,
        shares_outstanding=7_750_000,
        stated_amount=100.0,
        currency="EUR",
        dividend_rate=0.10,
        cumulative=True,
        stock_payable=False,
        board_rights=False,
        variable_rate=False,
        daily_dividend_start=None,  # Quarterly EUR
    ),
    PreferredSeries(
        ticker="STRK",
        name="8.00% Convertible Perpetual Strike",
        seniority_rank=4,
        shares_outstanding=14_020_744,
        stated_amount=100.0,
        currency="USD",
        dividend_rate=0.08,
        cumulative=True,
        stock_payable=True,  # May settle dividends in Class A common stock
        board_rights=True,
        variable_rate=False,
        daily_dividend_start=date(2027, 1, 1),
    ),
    PreferredSeries(
        ticker="STRD",
        name="10.00% Non-Cumulative Perpetual Stride",
        seniority_rank=5,
        shares_outstanding=14_024_221,
        stated_amount=100.0,
        currency="USD",
        dividend_rate=0.10,
        cumulative=False,
        stock_payable=False,
        board_rights=False,
        variable_rate=False,
        daily_dividend_start=date(2027, 1, 1),
    ),
)

# ---------------------------------------------------------------------------
# Historical & Mid-2026 Era Archive (Reconciled to Q3 2026 Form 10-Q + 8-Ks)
# ---------------------------------------------------------------------------
_ERA_LIST: tuple[EraProfile, ...] = (
    EraProfile(
        name="End of 2023 (Bear Recovery)",
        as_of="2023-12-31",
        btc_holdings=189_150,
        debt_principal_billions=2.20,
        preferred_billions=0.0,
        annual_carry_billions=0.02,
        usd_reserve_billions=0.0,
        usd_cash_billions=0.0,
        shares_millions=166.00,
        historical_btc_price=42000.0,
        historical_mstr_price=63.00,
        floor_btc=25000.0,
        notes="10-K FY2023 (post 10:1 split basis); convertible/senior notes only.",
    ),
    EraProfile(
        name="End of 2024 (ETF Options Launch)",
        as_of="2024-12-31",
        btc_holdings=446_400,
        debt_principal_billions=7.19,
        preferred_billions=0.0,
        annual_carry_billions=0.05,
        usd_reserve_billions=0.0,
        usd_cash_billions=0.0,
        shares_millions=245.78,  # 226.138M Class A + 19.640M Class B (10-K)
        historical_btc_price=93429.20,
        historical_mstr_price=289.62,
        floor_btc=30000.0,
        notes="10-K FY2024; exact Dec 31, 2024 market closes.",
    ),
    EraProfile(
        name="End of 2025 (Preferred Stack)",
        as_of="2025-12-31",
        btc_holdings=672_500,
        debt_principal_billions=8.25,  # $8.214B converts + $0.040B secured (10-Q comp)
        preferred_billions=8.03,       # $8.032B liquidation preference (10-Q comp)
        annual_carry_billions=0.75,
        usd_reserve_billions=2.25,     # U.S. cash & equivalents at Dec 31, 2025 (Q3 10-Q)
        usd_cash_billions=0.0,
        shares_millions=312.06,        # 292.422M Class A + 19.640M Class B (Q3 10-Q)
        historical_btc_price=87509.0,
        historical_mstr_price=151.95,
        floor_btc=30000.0,
        notes="FY2025 year-end; USD Reserve launched Dec 1, 2025 (~$2.25B U.S. cash).",
    ),
    EraProfile(
        name="Mid 2026 (Current Leverage)",
        as_of="2026-08-02",
        btc_holdings=842_138,
        debt_principal_billions=6.75,  # After May 19, 2026 $1.5B 2029 convert repurchase
        preferred_billions=15.31,
        annual_carry_billions=1.75,
        usd_reserve_billions=4.00,
        usd_cash_billions=0.0,
        shares_millions=387.67,        # Class A + 19.64M Class B (reconciled to Q3 10-Q)
        historical_btc_price=63482.00,  # BTC close Aug 2, 2026
        historical_mstr_price=93.28,    # MSTR close Jul 31, 2026 (Fri before Aug 2)
        floor_btc=30000.0,
        atm_btc_fraction=0.0,
        strc_shares_millions=103.69,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Aug 3: 1,638 BTC sold @ $63,957; 3.01M MSTR ATM ($290.6M); 0.91M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (Active BTC Selling)",
        as_of="2026-08-09",
        btc_holdings=840_447,
        debt_principal_billions=6.75,
        preferred_billions=15.19,
        annual_carry_billions=1.73,
        usd_reserve_billions=4.65,
        usd_cash_billions=0.0,
        shares_millions=394.26,
        historical_btc_price=64844.89,  # BTC close Aug 9, 2026
        historical_mstr_price=100.01,   # MSTR close Aug 7, 2026 (Fri before Aug 9)
        floor_btc=30000.0,
        atm_btc_fraction=0.0,
        strc_shares_millions=102.54,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Aug 10: 1,690 BTC sold @ $64,262; 6.59M MSTR ATM ($653.1M); 1.15M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (BTC Sales Paused)",
        as_of="2026-08-16",
        btc_holdings=840_447,
        debt_principal_billions=6.75,
        preferred_billions=15.06,
        annual_carry_billions=1.71,
        usd_reserve_billions=4.80,
        usd_cash_billions=0.0,
        shares_millions=397.72,
        historical_btc_price=62818.65,
        historical_mstr_price=93.04,
        floor_btc=30000.0,
        atm_btc_fraction=0.0,
        strc_shares_millions=101.15,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Aug 17: BTC sales paused; 3.46M MSTR ATM ($333.7M); 1.39M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (USD Cash Launch)",
        as_of="2026-08-23",
        btc_holdings=840_447,
        debt_principal_billions=6.75,
        preferred_billions=14.91,
        annual_carry_billions=1.70,
        usd_reserve_billions=5.10,
        usd_cash_billions=1.59,
        shares_millions=415.98,
        historical_btc_price=77755.27,
        historical_mstr_price=119.25,
        floor_btc=30000.0,
        atm_btc_fraction=0.0,
        strc_shares_millions=99.72,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Aug 24: USD Cash launched via 18.26M MSTR ATM ($2.01B); 1.43M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (BTC Buying Resumed)",
        as_of="2026-08-30",
        btc_holdings=845_050,
        debt_principal_billions=6.75,
        preferred_billions=14.76,
        annual_carry_billions=1.68,
        usd_reserve_billions=5.10,
        usd_cash_billions=1.61,
        shares_millions=420.51,
        historical_btc_price=77658.0,
        historical_mstr_price=127.31,
        floor_btc=30000.0,
        atm_btc_fraction=0.613,
        strc_shares_millions=98.17,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Aug 31: 4,603 BTC bought @ $80,318; 4.53M MSTR ATM ($602.8M); 1.56M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (STRC Buyback Scale-Up)",
        as_of="2026-09-07",
        btc_holdings=845_050,
        debt_principal_billions=6.75,
        preferred_billions=14.58,
        annual_carry_billions=1.66,
        usd_reserve_billions=5.10,
        usd_cash_billions=1.44,
        shares_millions=420.51,
        historical_btc_price=79115.85,
        historical_mstr_price=142.80,
        floor_btc=30000.0,
        atm_btc_fraction=None,
        strc_shares_millions=96.35,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Sep 8: Buyback upsized to $2.0B; 1.81M STRC retired from USD Cash; no ATM.",
    ),
    EraProfile(
        name="Mid 2026 (USD Cash Drawdown)",
        as_of="2026-09-13",
        btc_holdings=845_050,
        debt_principal_billions=6.75,
        preferred_billions=14.43,
        annual_carry_billions=1.64,
        usd_reserve_billions=5.10,
        usd_cash_billions=1.30,
        shares_millions=420.51,
        historical_btc_price=76838.16,
        historical_mstr_price=130.97,
        floor_btc=30000.0,
        atm_btc_fraction=None,
        strc_shares_millions=94.93,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Sep 14: 1.42M STRC retired from USD Cash ($139.3M); no ATM or BTC activity.",
    ),
    EraProfile(
        name="Mid 2026 (USD Cash Deployed)",
        as_of="2026-09-20",
        btc_holdings=846_000,
        debt_principal_billions=6.75,
        preferred_billions=14.26,
        annual_carry_billions=1.62,
        usd_reserve_billions=5.04,
        usd_cash_billions=1.05,
        shares_millions=420.51,
        historical_btc_price=81142.61,
        historical_mstr_price=153.92,
        floor_btc=30000.0,
        atm_btc_fraction=None,
        strc_shares_millions=93.16,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Sep 21: 950 BTC bought from USD Cash; 1.77M STRC retired ($174.0M); no ATM.",
    ),
    EraProfile(
        name="Mid 2026 (ATM Reopened / Q3 Close)",
        as_of="2026-09-27",
        btc_holdings=847_666,
        debt_principal_billions=6.75,
        preferred_billions=14.10,
        annual_carry_billions=1.60,
        usd_reserve_billions=5.02,
        usd_cash_billions=1.00,
        shares_millions=421.98,        # Exact Q3 10-Q Sep 30 basic shares (402.338M A + 19.640M B)
        historical_btc_price=84458.09,
        historical_mstr_price=158.61,
        floor_btc=30000.0,
        atm_btc_fraction=0.580,
        strc_shares_millions=91.63,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Sep 28 / Q3 10-Q anchor: 1,665 BTC bought; 1.47M MSTR ATM; 1.53M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (Issuance Trickle)",
        as_of="2026-10-04",
        btc_holdings=848_000,
        debt_principal_billions=6.75,
        preferred_billions=13.93,
        annual_carry_billions=1.58,
        usd_reserve_billions=4.88,
        usd_cash_billions=0.8334,
        shares_millions=422.07,
        historical_btc_price=86480.30,
        historical_mstr_price=160.01,
        floor_btc=30000.0,
        atm_btc_fraction=1.0,
        strc_shares_millions=89.85,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Oct 5: 334 BTC bought; 93k MSTR ATM (100% to BTC); 1.77M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (Largest STRC Week)",
        as_of="2026-10-11",
        btc_holdings=848_250,
        debt_principal_billions=6.75,
        preferred_billions=13.73,
        annual_carry_billions=1.56,
        usd_reserve_billions=4.88,
        usd_cash_billions=0.6405,
        shares_millions=422.20,
        historical_btc_price=83679.47,
        historical_mstr_price=154.34,
        floor_btc=30000.0,
        atm_btc_fraction=1.0,
        strc_shares_millions=87.92,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Oct 12: 250 BTC bought; 125k MSTR ATM; 1.93M STRC retired ($192.4M USD Cash).",
    ),
    EraProfile(
        name="Mid 2026 (Buyback Program Upsized)",
        as_of="2026-10-18",
        btc_holdings=848_517,
        debt_principal_billions=6.75,
        preferred_billions=13.54,
        annual_carry_billions=1.53,
        usd_reserve_billions=4.83,
        usd_cash_billions=0.4473,
        shares_millions=422.34,
        historical_btc_price=82001.58,
        historical_mstr_price=136.83,
        floor_btc=30000.0,
        atm_btc_fraction=1.0,
        strc_shares_millions=85.98,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Oct 19: Buyback upsized to $3.0B; 267 BTC bought; 1.94M STRC retired ($193.1M).",
    ),
    EraProfile(
        name="Mid 2026 (Buyback-Only Week)",
        as_of="2026-10-25",
        btc_holdings=848_517,
        debt_principal_billions=6.75,
        preferred_billions=13.33,
        annual_carry_billions=1.51,     # Exact Q3 10-Q Oct 25 disclosure ($1.51B)
        usd_reserve_billions=4.83,
        usd_cash_billions=0.2424,
        shares_millions=422.34,
        historical_btc_price=80024.01,
        historical_mstr_price=146.01,
        floor_btc=30000.0,
        atm_btc_fraction=None,
        strc_shares_millions=83.91,     # Exact Q3 10-Q Oct 25 disclosure (~83.9M)
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Oct 26: 2.07M STRC retired ($204.9M USD Cash); no ATM or BTC trades.",
    ),
    EraProfile(
        name="Mid 2026 (ATM Reopened, Split Proceeds)",
        as_of="2026-11-01",
        btc_holdings=849_327,
        debt_principal_billions=6.75,
        preferred_billions=13.12,
        annual_carry_billions=1.48,
        usd_reserve_billions=4.79,
        usd_cash_billions=0.1327,
        shares_millions=423.52,
        historical_btc_price=78248.45,
        historical_mstr_price=130.51,
        floor_btc=30000.0,
        atm_btc_fraction=0.399,
        strc_shares_millions=81.82,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Nov 2: STRC daily dividends start; 1.18M MSTR ATM ($164M); 2.09M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (ATM Funds Buybacks)",
        as_of="2026-11-08",
        btc_holdings=850_364,
        debt_principal_billions=6.75,
        preferred_billions=12.93,
        annual_carry_billions=1.46,
        usd_reserve_billions=4.77,
        usd_cash_billions=0.1462,
        shares_millions=425.57,
        historical_btc_price=74584.65,
        historical_mstr_price=128.93,
        floor_btc=30000.0,
        atm_btc_fraction=0.289,
        strc_shares_millions=79.94,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Nov 9: 2.05M MSTR ATM ($283.8M, 66% to STRC); 1,036 BTC bought; 1.89M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (Buyback-Heavy ATM)",
        as_of="2026-11-15",
        btc_holdings=850_849,
        debt_principal_billions=6.75,
        preferred_billions=12.71,
        annual_carry_billions=1.43,
        usd_reserve_billions=4.75,
        usd_cash_billions=0.1512,
        shares_millions=427.65,         # 408.01M Class A + 19.64M Class B
        historical_btc_price=65305.06,
        historical_mstr_price=111.62,
        floor_btc=30000.0,
        atm_btc_fraction=0.136,
        strc_shares_millions=77.65,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Nov 16: 2.09M MSTR ATM ($244.7M, 84% to STRC); 2.28M STRC retired; $332.2M auth left.",
    ),
    EraProfile(
        name="Mid 2026 (Reserve Reallocated)",
        as_of="2026-11-22",
        btc_holdings=851_305,
        debt_principal_billions=6.75,
        preferred_billions=12.49,
        annual_carry_billions=1.41,
        usd_reserve_billions=3.73,
        usd_cash_billions=1.09,
        shares_millions=429.58,         # 409.94M Class A + 19.64M Class B
        historical_btc_price=61161.91,
        historical_mstr_price=77.80,
        floor_btc=30000.0,
        atm_btc_fraction=0.168,
        strc_shares_millions=75.47,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Nov 23: 1.93M MSTR ATM ($176.7M, 83% to STRC); 457 BTC bought; 2.18M STRC retired; $1B reserve reallocated to cash; buyback program upsized to $4.0B.",
    ),
    EraProfile(
        name="Mid 2026 (Cash-Funded BTC)",
        as_of="2026-11-29",
        btc_holdings=852_500,
        debt_principal_billions=6.75,
        preferred_billions=12.26,
        annual_carry_billions=1.38,
        usd_reserve_billions=3.71,
        usd_cash_billions=0.8106,
        shares_millions=429.83,         # 410.19M Class A + 19.64M Class B
        historical_btc_price=59959.48,
        historical_mstr_price=81.62,
        floor_btc=30000.0,
        atm_btc_fraction=1.0,
        strc_shares_millions=73.15,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Nov 30: 254k MSTR ATM ($22.8M) all to BTC; 1,195 BTC bought ($48.7M USD Cash); 2.32M STRC retired.",
    ),
    EraProfile(
        name="Mid 2026 (Buyback-Dominated ATM)",
        as_of="2026-12-06",
        btc_holdings=853_000,
        debt_principal_billions=6.75,
        preferred_billions=11.94,
        annual_carry_billions=1.34,
        usd_reserve_billions=3.70,
        usd_cash_billions=0.8135,
        shares_millions=434.20,         # 414.56M Class A + 19.64M Class B
        historical_btc_price=46408.95,
        historical_mstr_price=64.40,
        floor_btc=30000.0,
        atm_btc_fraction=0.075,
        strc_shares_millions=70.12,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Dec 7: 4.37M MSTR ATM ($319.7M, 92% to STRC); 500 BTC bought; 3.03M STRC retired; $600.6M auth left.",
    ),
    EraProfile(
        name="Mid 2026 (Buyback Program to $5B)",
        as_of="2026-12-13",
        btc_holdings=853_500,
        debt_principal_billions=6.75,
        preferred_billions=11.60,
        annual_carry_billions=1.30,
        usd_reserve_billions=3.68,
        usd_cash_billions=0.8474,
        shares_millions=439.75,         # 420.11M Class A + 19.64M Class B
        historical_btc_price=47585.77,
        historical_mstr_price=60.16,
        floor_btc=30000.0,
        atm_btc_fraction=0.065,
        strc_shares_millions=66.78,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Dec 14: 5.55M MSTR ATM ($364.9M, 84% to STRC); 500 BTC bought; 3.34M STRC retired; program upsized to $5.0B.",
    ),
    EraProfile(
        name="Mid 2026 (Cash-Building ATM)",
        as_of="2026-12-20",
        btc_holdings=855_000,
        debt_principal_billions=6.75,
        preferred_billions=11.24,
        annual_carry_billions=1.26,
        usd_reserve_billions=3.66,
        usd_cash_billions=1.08,
        shares_millions=450.68,         # 431.04M Class A + 19.64M Class B
        historical_btc_price=46406.33,
        historical_mstr_price=59.15,
        floor_btc=30000.0,
        atm_btc_fraction=0.109,
        strc_shares_millions=63.25,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Dec 21: 10.93M MSTR ATM ($629.5M, 52% STRC, 37% cash); 1,500 BTC bought; 3.53M STRC retired; $965.1M auth left.",
    ),
    EraProfile(
        name="Mid 2026 (BTC Buying Paused)",
        as_of="2026-12-27",
        btc_holdings=855_000,
        debt_principal_billions=6.75,
        preferred_billions=10.99,
        annual_carry_billions=1.23,
        usd_reserve_billions=3.64,
        usd_cash_billions=1.1374,
        shares_millions=455.55,         # 435.91M Class A + 19.64M Class B
        historical_btc_price=49236.99,
        historical_mstr_price=65.90,
        floor_btc=30000.0,
        atm_btc_fraction=0.0,
        strc_shares_millions=60.77,
        regression_anchor_btc=STRC_IPO_BTC,
        regression_anchor_mstr=STRC_IPO_MSTR,
        notes="8-K Dec 28: 4.87M MSTR ATM ($300.0M, 81% STRC, 19% cash); no BTC buys/sells; 2.48M STRC retired; $722.5M auth left.",
    ),
)

ERA_DATA: dict[str, EraProfile] = {p.name: p for p in _ERA_LIST}
