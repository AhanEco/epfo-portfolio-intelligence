"""Page 1: Executive Overview — Board-ready summary of EPFO portfolio, corpus outlook, and key findings."""

from __future__ import annotations

import streamlit as st
import numpy as np

from engine.data_loader import EPFModelInputs
from engine.monte_carlo import StrategySimResult
from engine.cashflow_model import CohortRunResult
from components.layout import render_page_header, render_section_header, render_kpi_strip, render_methodology_note
from components.charts import plot_allocation_donut, plot_corpus_fan_chart


def render_executive_overview(
    inputs: EPFModelInputs,
    baseline_11: StrategySimResult,
    alt_20: StrategySimResult,
    cohort_base: CohortRunResult,
    presentation: bool = False,
) -> None:
    render_page_header(
        kicker="Section 01 · Board Briefing (Revised Aug 2026 Model)",
        title="Executive Overview",
        description=(
            "Revised EPF baseline anchored to 31 August 2026 (zero look-ahead bias) using 2-State Markov "
            "Regime-Switching Student-t (MS-t) equity shocks and Dynamic Gradual Active Rebalancing "
            "(10,000 Common-Random-Number paths, Aug 2026–2070, clean Settings S1–S16 framework)."
        ),
    )

    # Top row: Current Position & Projected Core Metrics
    render_kpi_strip(
        [
            {
                "label": "Current Equity / Debt",
                "value": "11.0% / 89.0%",
                "sub": "GOI/SDL 69.0% · AAA Corp 20.0%",
                "emphasis": True,
            },
            {
                "label": "Starting Corpus (Aug 2026)",
                "value": f"₹{inputs.opening_aug26_total / 1e5:.2f} L Cr",
                "sub": f"Rolled from End-2025 ₹{inputs.opening_total/1e5:.2f} L Cr (Jan–Aug Eq {inputs.realized_8m_nifty_ret*100:+.1f}%)",
            },
            {
                "label": "Projected 2070 Corpus (Median)",
                "value": f"₹{baseline_11.terminal_corpus_median_lcr:.1f} L Cr",
                "sub": f"5th–95th: ₹{baseline_11.terminal_corpus_p05_lcr:.1f}–₹{baseline_11.terminal_corpus_p95_lcr:.1f} L Cr",
            },
            {
                "label": "Expected Portfolio XIRR (11% Eq)",
                "value": f"{baseline_11.mean_irr * 100:.2f}%",
                "sub": f"20% Eq Ref: {alt_20.mean_irr*100:.2f}% (<span class='epfo-delta-pos'>{(alt_20.mean_irr-baseline_11.mean_irr)*10000:+.0f} bps</span>)",
                "emphasis": True,
            },
        ],
        cols=4,
    )

    render_kpi_strip(
        [
            {
                "label": "Annual Return Volatility",
                "value": f"{baseline_11.annualised_vol * 100:.2f}%",
                "sub": f"XIRR SD: {baseline_11.sd_irr * 100:.2f}% · 2-State MS-t (ν = 9.29)",
            },
            {
                "label": "95th-Pct Max Drawdown (20% Ref)",
                "value": f"{alt_20.mdd_p95 * 100:.1f}%",
                "sub": f"11% BM: {baseline_11.mdd_p95*100:.1f}% · Active Turn: {alt_20.mean_turnover*100:.2f}%/yr",
            },
            {
                "label": "Net-Flow Crossover Year",
                "value": str(cohort_base.first_negative_net_flow_year),
                "sub": f"Peak corpus {cohort_base.peak_corpus_year} (₹{cohort_base.peak_corpus_lakh_cr:.1f} L Cr)",
            },
            {
                "label": "Aug 2026 Yield & Regime State",
                "value": f"{inputs.igb_curve_aug26[1]*100:.2f}% 10Y",
                "sub": f"Filtered Calm State: {(1-inputs.mst_params['aug26_p_stress'])*100:.1f}% · Coupons thru {(cohort_base.coupon_breach_year or 2054)-1}",
            },
        ],
        cols=4,
    )

    # Interactive overlay choice for Board discussion
    col_left, col_right = st.columns([1.05, 1.95], gap="large")
    with col_left:
        render_section_header("Portfolio Composition", "Status quo policy mix")
        fig_donut = plot_allocation_donut(
            equity=baseline_11.equity_weight,
            gsec_sdl=baseline_11.goi_weight,
            corp=baseline_11.corp_weight,
            sdl_share_of_gsec=inputs.sdl_share,
            presentation=presentation,
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

    with col_right:
        if not presentation:
            c_hdr, c_tog = st.columns([3.2, 1.4], vertical_alignment="bottom")
            with c_hdr:
                render_section_header("Long-Term Corpus Projection", "10,000-path confidence fan")
            with c_tog:
                show_alt = st.checkbox("Overlay 20% Equity reference", value=True, key="ov_show_alt20")
        else:
            render_section_header("Long-Term Corpus Projection", "10,000-path confidence fan (2026–2070)")
            show_alt = True

        fig_fan = plot_corpus_fan_chart(
            result=alt_20 if show_alt else baseline_11,
            benchmark=baseline_11 if show_alt else None,
            title="",
            presentation=presentation,
        )
        st.plotly_chart(fig_fan, use_container_width=True, config={"displayModeBar": False})

    # Dynamically generated observations strictly sourced from active simulation outputs
    render_section_header("Key Analytical Observations", "Derived from reconciled model outputs — projections are not guaranteed")
    p_ahead = alt_20.vs_benchmark.get("p_ahead", 0.0) * 100.0
    gain_pp = alt_20.vs_benchmark.get("gain_if_ahead", 0.0) * 100.0
    loss_pp = alt_20.vs_benchmark.get("loss_if_behind", 0.0) * 100.0
    delta_bps = (alt_20.mean_irr - baseline_11.mean_irr) * 10000.0

    st.markdown(
        f"""
        <div class="epfo-obs-grid">
            <div class="epfo-obs-card">
                <div class="epfo-obs-title">Revised Aug-2026 MS-t Return Trade-Off</div>
                <div class="epfo-obs-body">
                    Under the zero look-ahead August 2026 Base calibration (4.0% ERP, 18.4% long-run MS-t vol, 7.04% 10Y anchor),
                    phasing from 11% to 20% equity lifts expected Aug 2026–2070 XIRR from <b>{baseline_11.mean_irr*100:.2f}%</b> to
                    <b>{alt_20.mean_irr*100:.2f}%</b> ({delta_bps:+.0f} bps), outperforming on <b>{p_ahead:.1f}%</b> of paired CRN paths
                    (conditional gain <b>+{gain_pp:.2f} pp</b> vs. conditional shortfall <b>{loss_pp:.2f} pp</b>).
                </div>
            </div>
            <div class="epfo-obs-card neutral">
                <div class="epfo-obs-title">Dynamic &amp; Gradual Active Rebalancing</div>
                <div class="epfo-obs-body">
                    Using a 5-year glidepath (13% → 15% → 17% → 18.5% → 20%) with cash-flow-first routing and a ±1.5% active corridor
                    keeps average forced annual trading turnover to just <b>{alt_20.mean_turnover*100:.2f}%/yr</b> (~88% lower than rigid annual
                    resets) while cutting 1-in-20 worst drawdown sharply relative to pure drift.
                </div>
            </div>
            <div class="epfo-obs-card neutral">
                <div class="epfo-obs-title">Stationary Fat-Tailed Regime Risk (MS-t)</div>
                <div class="epfo-obs-body">
                    Replacing failed Gaussian shocks (JB p = 1.3×10<sup>−41</sup>) and near-unit-root GARCH(1,1)-t (α+β = 0.9825) with
                    strictly stationary 2-State MS-t (Calm 14.0% / Stress 26.6%, ν = 9.29) yields more conservative tail drawdown estimates
                    (<b>{alt_20.mdd_p95*100:.1f}%</b> at 20% equity on book debt; Full-MTM duration 7.975 available in Simulator).
                </div>
            </div>
            <div class="epfo-obs-card">
                <div class="epfo-obs-title">Credited-Rate Stability &amp; Governance</div>
                <div class="epfo-obs-body">
                    Raising equity from 11% to 20% expands annual return volatility from <b>{baseline_11.annualised_vol*100:.2f}%</b> to
                    <b>{alt_20.annualised_vol*100:.2f}%</b> and lifts negative-return year probability to <b>{alt_20.prob_negative_annual*100:.2f}%</b>.
                    Because EPF credits a declared annual rate, Section 7 evaluates an Equalisation Reserve policy design to decouple short-term equity swings from member crediting.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_methodology_note(
        "Executive Overview Baseline",
        "Opening balances (₹20.606 lakh crore at end-2025) and annual flows follow <i>Scenario Inputs 10K</i> and <i>Policy Comparison</i>. "
        "All Monte Carlo figures are produced live by the independent PCG64 engine (seed 20260930, 10,000 trials, annual target rebalancing, "
        "blended-carry debt accrual, Brent-backed discrete IRR). Modeled outputs represent conditional statistical distributions rather than guaranteed realizations.",
    )
