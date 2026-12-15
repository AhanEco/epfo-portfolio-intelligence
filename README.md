# EPFO | PORTFOLIO INTELLIGENCE

**Institutional Investment Strategy & Risk Simulation Platform**

An interactive financial research terminal built for High Powered Committee and Central Board of Trustees (CBT) deliberations on the Employees’ Provident Fund (EPF) long-term investment strategy, cash-flow sustainability, and risk governance.

## Key Capabilities
1. **Executive Overview** — Authoritative end-2025 portfolio composition (Equity, SDL, Central G-Sec, Corporate AAA), 10,000-path corpus projection fan, liquidity milestones, and dynamically generated model observations.
2. **Allocation Simulator & Gradual Equity Transition** — Real-time 0%–100% custom allocation engine with separate Corporate/G-Sec weights, Common Random Numbers, individual path inspection, validated baseline vs. methodological extensions (`Full-MTM Debt`, `Student-t`, `GARCH(1,1)-t`, `Mid-Year XIRR`), session scenario saving, and Immediate / 3Y / 5Y / 10Y phased equity glidepath comparison.
3. **Portfolio Comparison** — Simultaneous Common-Random-Number comparison of up to six strategies with selectable benchmark, risk–return frontier, drawdown bars, percentile whiskers, and outperformance probabilities.
4. **Long-Term Projections** — Reconciled 66-cohort deterministic model (2010–2098) with exact accounting closure (`< 10⁻⁷ ₹ crore` residual), sleeve trajectories, allocation overlays, and CSV ledger export.
5. **Risk & Stress Testing** — Eight Historical-Calibrated and Hypothetical adverse scenarios with editable shock parameters, recovery-period estimation, liquidity coverage diagnostics, and cross-allocation stress heatmaps.
6. **Member Sustainability** — Partial withdrawal (Para 68) stress ladder, FY26 empirical reconciliation against reported EPFO figures, and explicit separation of total portfolio return from member credited interest rates.
7. **Equalisation Reserve** — Rule-based return-smoothing policy design proposal simulator quantifying credited-rate volatility reduction and adverse-outcome mitigation.
8. **Research & Methodology** — Full data-quality audit panel, econometric diagnostics (ADF, KPSS, Vasicek/OU + Kendall bias correction, Jarque–Bera, ARCH-LM, GARCH(1,1)-t, rolling correlation, yield-curve PCA), and cell-by-cell workbook reconciliation.
9. **Board-Ready PDF Report Generator** — One-click institutional 11-section PDF report generated via ReportLab with embedded charts, tables, model version, and reproducible simulation seed.

## Quick Start

```bash
cd /Users/ahan/Desktop/EPFO/epfo_portfolio_intelligence
.venv/bin/streamlit run app.py
```

## Running Automated Verification Tests

```bash
cd /Users/ahan/Desktop/EPFO/epfo_portfolio_intelligence
.venv/bin/pytest -v tests/
```

## Project Structure

```
epfo_portfolio_intelligence/
├── app.py                      # Main Streamlit application entrypoint
├── .streamlit/config.toml      # White & institutional crimson theme
├── data/input/                 # Preserved read-only copy of EPF_Quantitative_Validation.xlsx
├── engine/                     # Quantitative models (cohort, Monte Carlo, stress, risk, validation)
├── views/                      # Modular renderers for all 8 institutional sections
├── components/                 # Editorial layout, Plotly chart factory, institutional tables
├── reports/report_generator.py # ReportLab 11-section Board PDF report engine
├── styles/custom.css           # Bespoke minimalist institutional styling & Presentation Mode
└── tests/test_engine.py        # Automated pytest suite
```
