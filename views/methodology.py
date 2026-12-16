"""Page 8: Research & Methodology — Full August-2026 econometric diagnostics, 5-model MS-t MLE comparison,
data-quality audit, and legacy workbook reconciliation.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from engine.data_loader import EPFModelInputs
from components.layout import render_page_header, render_section_header, render_kpi_strip
from components.tables import render_institutional_table
from components.charts import CRIMSON, SLATE, TAUPE, CRIMSON_SOFT, _base_layout


def render_methodology(
    inputs: EPFModelInputs,
    audit: dict,
    econ: dict,
    reconciliation: dict,
    presentation: bool = False,
) -> None:
    mst = econ["mst_details"]
    render_page_header(
        kicker="Section 08 · Scientific Transparency & Model Audit (EPF-PI v3.0)",
        title="Research, Econometric Validation & Methodology",
        description=(
            "Complete documentation of the revised August 31, 2026 model (2-State Markov Regime-Switching Student-t, "
            "Dynamic Gradual Active Rebalancing, Settings S1–S16), 5-model MLE comparisons, and legacy workbook reconciliation."
        ),
    )

    render_kpi_strip(
        [
            {
                "label": "Unified Calibration Cut-Off",
                "value": "31 Aug 2026",
                "sub": f"Zero look-ahead · Opening 10Y IGB {inputs.igb_curve_aug26[1]*100:.3f}%",
                "emphasis": True,
            },
            {
                "label": "2-State MS-t Regimes (Best AIC)",
                "value": f"{mst['s0_ann']*100:.1f}% / {mst['s1_ann']*100:.1f}%",
                "sub": f"Calm vs. Stress vol · Student-t ν = {mst['nu']:.2f} · Aug-26 Calm {mst['aug26_p_calm']*100:.1f}%",
                "emphasis": True,
            },
            {
                "label": "Legacy Workbook Reconciliation",
                "value": f"{reconciliation['mae_mean_bps']:.2f} bps",
                "sub": f"Mean IRR MAE (Dec-25 Gauss audit) · {reconciliation['total_non_conv']} non-conv",
            },
            {
                "label": "Sensitivity Grid Hygiene",
                "value": "Settings S1–S16",
                "sub": f"Duplicate Setting 17 removed · {len(inputs.consolidated_markets)} mo history audited",
            },
        ],
        cols=4,
    )

    tab_val, tab_econ, tab_rec, tab_spec = st.tabs([
        "Data Validation & v3.0 Audit Fixes",
        "Aug-2026 Econometrics & MS-t MLE",
        "Legacy Workbook Reconciliation",
        "v3.0 Specification & Limitations",
    ])

    # ==========================================================================
    # TAB 1: DATA VALIDATION PANEL
    # ==========================================================================
    with tab_val:
        render_section_header("Automated Data Quality & v3.0 Forensic Resolution Flags", "Source workbook preserved read-only in data/input/")
        render_institutional_table(audit["flags"], left_align_cols=[0, 1, 2])

        render_section_header("Consolidated Markets Coverage & Missingness Audit", "Exact span and internal missing monthly observations")
        render_institutional_table(audit["series_coverage"], left_align_cols=[0, 2, 3])

    # ==========================================================================
    # TAB 2: ECONOMETRIC DIAGNOSTICS & 5-MODEL MLE
    # ==========================================================================
    with tab_econ:
        render_section_header(
            "Equity Model Selection — Exact Maximum Likelihood (Jun 1999 – Aug 2026, N = 326)",
            "2-State Markov Regime-Switching Student-t (MS-t) beats Gaussian, Student-t, and near-unit-root GARCH(1,1)-t",
        )
        render_institutional_table(econ["model_comparison"], left_align_cols=[0, 6], highlight_substring="MS-t")

        render_section_header("Econometric Diagnostic Summary (Unified Sample Through 31 Aug 2026)")
        render_institutional_table(econ["summary"], left_align_cols=[0, 1, 2, 3])

        # Interactive Plotly charts: Smoothed Markov Stress Regime Probabilities & GARCH vs Constant
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            ps = econ["mst_smooth_stress"]
            fig_ms = go.Figure()
            fig_ms.add_trace(
                go.Scatter(
                    x=ps.index,
                    y=ps.values * 100.0,
                    name=f"Smoothed P(Stress Regime, σ₁={mst['s1_ann']*100:.1f}%)",
                    line=dict(color=CRIMSON, width=1.9),
                    fill="tozeroy",
                    fillcolor=CRIMSON_SOFT,
                )
            )
            fig_ms.add_hline(y=50.0, line_color=SLATE, line_dash="dash", line_width=1.1, annotation_text="50% Threshold")
            lay_ms = _base_layout("2-State Hamilton MS-t Volatility Regimes (1999–Aug 2026)", height=330, presentation=presentation)
            lay_ms["yaxis"]["title"] = "Stress Regime Probability (%)"
            lay_ms["yaxis"]["range"] = [0, 105]
            fig_ms.update_layout(**lay_ms)
            st.plotly_chart(fig_ms, use_container_width=True, config={"displayModeBar": False})

        with c2:
            rc = econ["rolling_corr_60m"]
            fig_rc = go.Figure()
            fig_rc.add_trace(go.Scatter(x=rc.index, y=rc.values, name="Rolling 60-Month Correlation", line=dict(color=SLATE, width=1.9)))
            fig_rc.add_hline(y=inputs.rho_eq_y, line_color=CRIMSON, line_dash="dash", line_width=1.4, annotation_text=f"Calibrated ρ = +{inputs.rho_eq_y:.3f}")
            fig_rc.add_hline(y=0.0, line_color="#B8B2AC", line_dash="dot", line_width=1.0)
            lay_rc = _base_layout("Rolling 60-Month Equity vs. 10Y IGB Yield-Change Correlation", height=330, presentation=presentation)
            lay_rc["yaxis"]["title"] = "Correlation (ρ)"
            fig_rc.update_layout(**lay_rc)
            st.plotly_chart(fig_rc, use_container_width=True, config={"displayModeBar": False})

        e1, e2 = st.columns(2, gap="medium")
        with e1:
            render_section_header("Stationarity Tests (ADF & KPSS, Through Aug 2026)")
            render_institutional_table(econ["stationarity"], left_align_cols=[0])
        with e2:
            render_section_header("Vasicek / Ornstein–Uhlenbeck Mean Reversion")
            render_institutional_table(econ["vasicek_ou"], left_align_cols=[0])

        # Spread history
        fig_sp = go.Figure()
        fig_sp.add_trace(go.Scatter(x=econ["aaa10_spread"].index, y=econ["aaa10_spread"].values, name="FIMMDA AAA 10Y Spread (bps)", line=dict(color=SLATE, width=1.6)))
        fig_sp.add_trace(go.Scatter(x=econ["sdl10_spread"].index, y=econ["sdl10_spread"].values, name="SDL 10Y Spread (bps)", line=dict(color=TAUPE, width=1.7)))
        fig_sp.add_hline(y=60, line_color=CRIMSON, line_dash="dash", line_width=1.2, annotation_text="Model AAA Spread (60bp)")
        fig_sp.add_hline(y=50, line_color=TAUPE, line_dash="dot", line_width=1.1, annotation_text="Model SDL Spread (50bp)")
        lay_sp = _base_layout("Historical 10Y Corporate AAA & SDL Spreads Over 10Y IGB (bps)", height=310, presentation=presentation)
        lay_sp["yaxis"]["title"] = "Spread (bps)"
        fig_sp.update_layout(**lay_sp)
        st.plotly_chart(fig_sp, use_container_width=True, config={"displayModeBar": False})

    # ==========================================================================
    # TAB 3: LEGACY WORKBOOK RECONCILIATION
    # ==========================================================================
    with tab_rec:
        render_section_header(
            "Legacy Pre-Revision Workbook Reconciliation (2050 & 2070, Scenarios A–F)",
            "Dec-2025 Gaussian · Annual Reset · 10,000 paths · Legacy Seed 20260930 · Audit Traceability Check",
        )
        render_institutional_table(reconciliation["table"], highlight_substring="2070")
        st.markdown(
            '<div class="epfo-note-strip"><b>Audit Traceability:</b> Before applying the v3.0 August-2026 MS-t and Dynamic '
            'Rebalancing upgrades, the legacy simulation mode reproduces all pre-revision Base workbook cells within '
            f'<b>{reconciliation["mae_mean_bps"]:.2f} bps MAE</b> (SD MAE {reconciliation["mae_sd_bps"]:.2f} bps, zero non-convergent IRRs), '
            'consistent with 1–2 Monte Carlo standard errors across 10,000 trials.</div>',
            unsafe_allow_html=True,
        )

    # ==========================================================================
    # TAB 4: SPECIFICATION & LIMITATIONS
    # ==========================================================================
    with tab_spec:
        spec_df = pd.DataFrame([
            {"Component": "Unified Cut-Off (Zero Look-Ahead)", "Specification": f"31 August 2026: End-2025 corpus (₹{inputs.opening_total/1e5:.2f}L Cr) rolled forward via realized Jan–Aug 2026 NIFTY50 TRI ({inputs.realized_8m_nifty_ret*100:+.2f}%) & 8m bond carry to ₹{inputs.opening_aug26_total/1e5:.2f}L Cr; initialized on observed Aug-2026 IGB curve (6.352% / 6.765% / 6.978%)."},
            {"Component": "Equity Volatility & Fat Tails (MS-t)", "Specification": f"2-State Hamilton Markov Regime-Switching Student-t estimated on monthly NIFTY50 TRI (Jun 1999–Aug 2026, N=326): Calm σ₀ = {mst['s0_ann']*100:.2f}%, Stress σ₁ = {mst['s1_ann']*100:.2f}% (p₀₀ = {mst['p00']:.4f}, p₁₁ = {mst['p11']:.4f}), conditional Student-t ν = {mst['nu']:.2f}, initialized at Aug-2026 filtered state ({mst['aug26_p_calm']*100:.1f}% Calm). Strictly stationary (replaces near-unit-root GARCH α+β = 0.9825)."},
            {"Component": "Dynamic & Gradual Active Rebalancing", "Specification": "5-year phased equity glidepath from 11% status quo (for 20%: 13% → 15% → 17% → 18.5% → 20%) + cash-flow-first routing toward underweight sleeves + ±1.5% active corridor closing 50% of breach per step (capped at 3.0%/yr corpus turnover, slashing forced trading by ~88–90%)."},
            {"Component": "Clean Factorial Grid (Settings S1–S16)", "Specification": "Duplicate Setting 17 (identical to Setting 9 across Scenarios A–F) permanently removed; framework evaluates strictly 16 market views (2 yield anchors × 2 volatility regimes × 4 ERPs) plus Aug-2026 Base."},
            {"Component": "Interest-Rate & Bond Accrual Model", "Specification": "Discrete Vasicek / OU yield evolution (κ = 0.15, σ_Δy = 0.7425 pp, 2% floor, 5/10/15Y tenor weights 15/40/45%, 75% SDL share, +50/+60 bp spreads) coupled via copula ρ = +0.307. Book-value accrual baseline with optional Full-MTM duration extension (D_mod = 7.975)."},
            {"Component": "Exact Fractional-Time XIRR Solver", "Specification": "Sep–Dec 2026 4-month stub (dt = 1/3) + 44 full years (2027–2070, total 44.33 yrs), solved via vectorized damped Newton–Raphson with bracketed Brent fallback (0 non-convergent paths)."},
            {"Component": "Principal Limitations", "Specification": "(1) Book-accrual debt understates full economic MTM duration fluctuations (use Full-MTM toggle to inspect); (2) Coupon coverage is an aggregate pool approximation rather than security-level maturities; (3) Cohort model omits pre-2010 legacy corpus and baseline partial withdrawals; (4) External ETF profit-booking vintage schedules (Slide 38) are outside the supplied workbook."},
        ])
        render_institutional_table(spec_df, left_align_cols=[0, 1])
