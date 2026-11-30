# when mstr will fkup

A quantitative Streamlit dashboard for **Strategy Inc (MSTR)** that pairs levered
net-asset-value (NAV) valuation models with a SEC-reconciled capital-stack
solvency and monthly cash-runway simulator.

Educational research tool — not investment advice.

![App screenshot](docs/screenshot.png)

## Run it

```bash
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Opens at http://localhost:8501.

## Models & Tabs

- **📊 Valuation & Curves**
  - **Model 1** — naive proportional fit (`MSTR = alpha * BTC`).
  - **Model 2** — discount-aware levered NAV (`floor_multiple` configurable down to `0.50x` so it calibrates cleanly even when MSTR trades below `1.0x NAV`), with optional **conversion-aware convertible debt dilution** across all 6 convertible tranches (`$149.77–$672.40`).
  - **Model 3** — present-value carry-adjusted NAV (horizon $T$ and discount rate $r$) calibrated through two real market anchors (current anchor + Jul 24, 2025 STRC IPO).
- **💀 Survival & Cash Runway** — monthly USD Reserve + USD Cash waterfall (Dec 2026 – Nov 2030) against exact Q3 2026 Form 10-Q convertible put dates (`2027-09` through `2029-06`) and preferred dividends (`STRF > STRC > STRE > STRK > STRD`), with toggles for skipping non-cumulative `STRD`, settling `STRK` in Class A stock, stepping down `STRC` by `-25 bps/mo` toward SOFR, refinancing puts, and a frozen-market BTC liquidation stress matrix.
- **📈 Premium & STRC Flywheel** — SEC-reconciled basic share (`Class A + 19.64M Class B`) mNAV history vs. BTC per share and issuance break-even multiples, weekly USD Reserve/USD Cash drawdown vs. STRC retirement, and the ATM-to-STRC buyback NAV-accretion frontier ($m_{\text{NAV}} > P_{\text{STRC}} / 100$).
- **🧮 Mathematical Derivations** — exact formulas and live anchor calibration checks.

## Files

- `data.py` — SEC-reconciled balance-sheet eras (Q3 2026 Form 10-Q + Form 8-Ks through Nov 29, 2026), debt tranches, and preferred stock stack
- `model.py` — pure valuation, solvency-ladder, cash-runway, and buyback-parity engine
- `main.py` — Streamlit UI and Plotly visualizations
- `tests/test_model.py` — unit tests for data reconciliation and financial math
- `requirements.txt` — dependencies

## License

MIT — see [LICENSE](LICENSE).
