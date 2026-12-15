"""Page 8: Research & Methodology — Full econometric diagnostics, data-quality validation, and workbook reconciliation."""

from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from engine.data_loader import EPFModelInputs
from engine.validation import audit_data_quality, run_econometric_diagnostics, reconcile_baseline_against_workbook
from components.layout import render_page_header, render_section_header, render_kpi_strip
from components.tables import render_institutional_table
from components.charts import CRIMSON, SLATE, TAUPE, _base_layout


def render_methodology(
    inputs: EPFModelInputs,
    audit: dict,
    econ: dict,
    reconciliation: dict,
    presentation: bool = False,
) -> None:
    render_page_header(
        kicker="Section 08 · Scientific Transparency & Model Audit",
        title="Research, Econometric Validation & Methodology",
        description=(
            "Complete documentation of source data, statistical calibration tests, workbook reconciliation, "
            "data-quality disclosures, and analytical limitations. No data anomalies or model caveats are concealed."
        ),
    )

    render_kpi_strip(
        [
            {
                "label": "Cohort Model Max Deviation",
                "value": f"{max(audit['max_cohort_diffs'].values()):.1e} ₹ Cr",
                "sub": "Exact 89-year replication vs. EPF Projections",
            },
            {
                "label": "Monte Carlo Mean IRR MAE",
                "value": f"{reconciliation['mae_mean_bps']:.2f} bps",
                "sub": f"Max diff: {reconciliation['max_mean_bps']:.2f} bps · SD MAE: {reconciliation['mae_sd_bps']:.2f} bps",
                "emphasis": True,
            },
            {
                "label": "Non-Convergent IRRs",
                "value": str(reconciliation["total_non_conv"]),
                "sub": "100% convergence via damped Newton + Brent fallback",
            },
            {
                "label": "Market History Audited",
                "value": f"{len(inputs.consolidated_markets)} Months",
                "sub": "Nov 1998 – Aug 2026 (pre-2026 clean cutoff for tests)",
            },
        ],
        cols=4,
    )

    tab_val, tab_econ, tab_rec, tab_spec = st.tabs([
        "Data Validation & Audit Flags",
        "Econometric Diagnostics",
        "Workbook Reconciliation",
        "Model Specification & Limitations",
    ])

    # ==========================================================================
    # TAB 1: DATA VALIDATION PANEL
    # ==========================================================================
    with tab_val:
        render_section_header("Automated Data Quality & Structural Audit Flags", "Source workbook preserved read-only in data/input/")
        render_institutional_table(audit["flags"], left_align_cols=[0, 1, 2])

        render_section_header("Consolidated Markets Coverage & Missingness Audit", "Exact span and internal missing monthly observations")
        render_institutional_table(audit["series_coverage"], left_align_cols=[0, 2, 3])

    # ==========================================================================
    # TAB 2: ECONOMETRIC DIAGNOSTICS
    # ==========================================================================
    with tab_econ:
        render_section_header("Econometric Test Summary (Clean Pre-2026 Cutoff: Nov 1998 – Dec 2025)")
        render_institutional_table(econ["summary"], left_align_cols=[0, 1, 2, 3])

        e1, e2 = st.columns(2, gap="medium")
        with e1:
            render_section_header("Stationarity Tests (ADF & KPSS)")
            render_institutional_table(econ["stationarity"], left_align_cols=[0])
        with e2:
            render_section_header("Vasicek / Ornstein–Uhlenbeck Mean Reversion")
            render_institutional_table(econ["vasicek_ou"], left_align_cols=[0])

        # Interactive Plotly econometric charts
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            gv = econ["garch_cond_vol"]
            fig_g = go.Figure()
            fig_g.add_trace(go.Scatter(x=gv.index, y=gv.values, name="GARCH(1,1)-t Cond. Ann. Vol (%)", line=dict(color=SLATE, width=1.8)))
            fig_g.add_hline(y=inputs.eq_vol_base * 100.0, line_color=CRIMSON, line_dash="dash", line_width=1.4, annotation_text=f"Workbook Constant EWMA ({inputs.eq_vol_base*100:.2f}%)")
            lay_g = _base_layout("NIFTY50 TRI Volatility Clustering: GARCH(1,1)-t vs. Constant Vol", height=320, presentation=presentation)
            lay_g["yaxis"]["title"] = "Annualised Volatility (%)"
            fig_g.update_layout(**lay_g)
            st.plotly_chart(fig_g, use_container_width=True, config={"displayModeBar": False})

        with c2:
            rc = econ["rolling_corr_60m"]
            fig_rc = go.Figure()
            fig_rc.add_trace(go.Scatter(x=rc.index, y=rc.values, name="Rolling 60-Month Correlation", line=dict(color=SLATE, width=1.9)))
            fig_rc.add_hline(y=inputs.rho_eq_y, line_color=CRIMSON, line_dash="dash", line_width=1.4, annotation_text=f"Workbook Fixed ρ = +{inputs.rho_eq_y:.3f}")
            fig_rc.add_hline(y=0.0, line_color="#B8B2AC", line_dash="dot", line_width=1.0)
            lay_rc = _base_layout("Rolling 60-Month Equity vs. 10Y IGB Yield-Change Correlation", height=320, presentation=presentation)
            lay_rc["yaxis"]["title"] = "Correlation (ρ)"
            fig_rc.update_layout(**lay_rc)
            st.plotly_chart(fig_rc, use_container_width=True, config={"displayModeBar": False})

        # Spread history
        fig_sp = go.Figure()
        fig_sp.add_trace(go.Scatter(x=econ["aaa10_spread"].index, y=econ["aaa10_spread"].values, name="FIMMDA AAA 10Y Spread (bps)", line=dict(color=SLATE, width=1.6)))
        fig_sp.add_trace(go.Scatter(x=econ["sdl10_spread"].index, y=econ["sdl10_spread"].values, name="SDL 10Y Spread (bps)", line=dict(color=TAUPE, width=1.7)))
        fig_sp.add_hline(y=60, line_color=CRIMSON, line_dash="dash", line_width=1.2, annotation_text="Workbook Fixed AAA (60bp)")
        fig_sp.add_hline(y=50, line_color=TAUPE, line_dash="dot", line_width=1.1, annotation_text="Workbook Fixed SDL (50bp)")
        lay_sp = _base_layout("Historical 10Y Corporate AAA & SDL Spreads Over 10Y IGB (bps)", height=310, presentation=presentation)
        lay_sp["yaxis"]["title"] = "Spread (bps)"
        fig_sp.update_layout(**lay_sp)
        st.plotly_chart(fig_sp, use_container_width=True, config={"displayModeBar": False})

    # ==========================================================================
    # TAB 3: WORKBOOK RECONCILIATION
    # ==========================================================================
    with tab_rec:
        render_section_header("Base Setting Cell-by-Cell Reconciliation (2050 & 2070, Scenarios A–F)", "10,000 paths · Seed 20260930 · PCG64")
        render_institutional_table(reconciliation["table"], highlight_substring="2070")
        st.markdown(
            '<div class="epfo-note-strip"><b>Deviation Note:</b> The original executable simulation script and path-level random draws '
            'were not supplied in the source package. Replicated Mean IRRs match the workbook within ~1.67 bps MAE (SD MAE 0.61 bps), '
            'consistent with 1–2 Monte Carlo standard errors (0.71 bps at 10,000 paths) arising from RNG draw-ordering differences.</div>',
            unsafe_allow_html=True,
        )

    # ==========================================================================
    # TAB 4: SPECIFICATION & LIMITATIONS
    # ==========================================================================
    with tab_spec:
        spec_df = pd.DataFrame([
            {"Component": "Authoritative Data Sources", "Specification": "EPF_Quantitative_Validation.xlsx (EPF Projections, Consolidated Markets, Market Returns, Policy Comparison, Scenario Inputs 10K, Sensitivity Results 10K)."},
            {"Component": "Historical Calibration Window", "Specification": "Monthly NIFTY50 TRI (Jun 1999–Aug 2026) and 10Y IGB (Nov 1998–Aug 2026); econometric diagnostics strictly cut off at Dec 2025 to eliminate look-ahead bias."},
            {"Component": "Interest-Rate Modelling", "Specification": "Discrete Vasicek / Ornstein-Uhlenbeck process: y_t = max(2%, y_{t-1} + κ(θ − y_{t-1}) + σ_Δy z_t), κ=0.15, σ_Δy=0.7425 pp, 5/10/15Y tenor weights 15/40/45%, 75% SDL share in GOI sleeve."},
            {"Component": "Equity & Correlation Model", "Specification": "r_eq,t = max(−95%, y_{10Y,t-1} + ERP + σ_eq z_eq,t) with 4-factor correlated shocks (ρ_eq,y=0.307, ρ_sdl=0.90, ρ_corp=0.65). Extensions add Student-t(5) & GARCH(1,1)-t clustering."},
            {"Component": "Debt Accrual vs. Full-MTM", "Specification": "Validated baseline uses Policy Comparison blended-carry accrual (3% annual redemption rate). Full-MTM extension applies blended modified duration D_mod = 7.975."},
            {"Component": "Rebalancing & IRR Convention", "Specification": "Annual start-of-year rebalancing to target (plus optional ±2.5% tolerance-band or phased transition). Discrete EOY IRR solved via damped Newton–Raphson + Brent fallback (0% non-convergence)."},
            {"Component": "Principal Limitations", "Specification": "(1) Annual sampling understates intra-year crashes; (2) Coupon coverage is an aggregate approximation, not security-level maturity cash flows; (3) Cohort model omits pre-2010 legacy corpus and assumes zero baseline partial withdrawals; (4) EPS and ETF realization tax/harvesting rules are outside scope."},
        ])
        render_institutional_table(spec_df, left_align_cols=[0, 1])
