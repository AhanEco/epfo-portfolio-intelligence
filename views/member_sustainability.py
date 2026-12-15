"""Page 6: Member Sustainability — Partial withdrawals, liquidity adequacy, and portfolio vs. credited return."""

from __future__ import annotations

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from engine.data_loader import EPFModelInputs
from engine.cashflow_model import run_cohort_projection, build_fy26_reconciliation_table
from engine.monte_carlo import SimulationConfig, generate_market_scenarios, simulate_strategy
from engine.risk_metrics import EqualisationReserveConfig, simulate_equalisation_reserve
from components.layout import render_page_header, render_section_header, render_kpi_strip, render_methodology_note
from components.charts import CRIMSON, SLATE, TAUPE, SLATE_LIGHT, _base_layout
from components.tables import render_institutional_table


def render_member_sustainability(inputs: EPFModelInputs, presentation: bool = False) -> None:
    render_page_header(
        kicker="Section 06 · Fiduciary & Liability Adequacy",
        title="Member Sustainability & Credited-Rate Stability",
        description=(
            "Assess EPFO’s capacity to honor retirement settlements and partial member advances while maintaining "
            "stable annual credited interest rates. Explicitly separates portfolio returns from member crediting."
        ),
    )

    st.markdown(
        '<div class="epfo-note-strip"><b>Portfolio Return vs. Credited Interest Rate:</b> Total portfolio return includes unrealized equity '
        'mark-to-market (MTM) gains and losses, whereas EPFO declares an annual statutory interest rate credited to individual member accounts. '
        'The two are not automatically identical; bridging them requires explicit realization rules or a smoothing reserve.</div>',
        unsafe_allow_html=True,
    )

    with st.form("member_sust_form", border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            eq_pct = st.slider("Portfolio Equity Allocation (%)", min_value=11, max_value=40, value=20, step=1)
        with c2:
            partial_wd_pct = st.slider(
                "Annual Partial Withdrawal Rate (%)",
                min_value=0.0,
                max_value=4.0,
                value=1.5,
                step=0.25,
                help="0% = workbook baseline (final exits only). 2.5% approximates broader ₹2.30L Cr reported claim regime.",
            )
        with c3:
            target_cred_pct = st.number_input("Reference Member Crediting Rate (%)", min_value=6.5, max_value=9.0, value=8.00, step=0.25)
        with c4:
            use_buffer = st.checkbox("Evaluate With Equalisation Reserve (5% Cap)", value=True)
        run_ms = st.form_submit_button("EVALUATE MEMBER SUSTAINABILITY", type="primary")

    # Deterministic cohort model with partial withdrawals separated from retirement exits
    cohort_pw = run_cohort_projection(inputs, partial_withdrawal_rate=partial_wd_pct / 100.0, equity_weight=eq_pct / 100.0)
    cohort_base = run_cohort_projection(inputs, partial_withdrawal_rate=0.0, equity_weight=eq_pct / 100.0)
    df_pw = cohort_pw.annual_df

    # Stochastic 5,000-path run to measure credited-rate stability & liquidity shortfall probability
    cfg = SimulationConfig(
        n_paths=5000,
        seed=inputs.seed_default,
        horizon_years=45,
        erp=inputs.erp_base,
        eq_vol=inputs.eq_vol_base,
        dy_vol=inputs.dy_vol_base,
        y10_anchor=inputs.y10_anchor_base,
        rho_eq_y=inputs.rho_eq_y,
        extra_partial_wd=partial_wd_pct / 100.0,
        equalisation_config=EqualisationReserveConfig(draw_trigger=max(0.065, target_cred_pct / 100.0 - 0.0025)) if use_buffer else None,
    )
    sc = generate_market_scenarios(inputs, cfg)
    sim_eq = simulate_strategy(inputs, sc, equity_weight=eq_pct / 100.0, corp_weight=0.20)
    sim_11 = simulate_strategy(inputs, sc, equity_weight=0.11, corp_weight=0.20)

    # Credited rate distribution (with vs without buffer)
    if sim_eq.equalisation is not None:
        cred_rates = sim_eq.equalisation["credited_returns"]
        cred_vol = sim_eq.equalisation["smoothed_vol"]
        p_below_ref = float((cred_rates < target_cred_pct / 100.0).mean())
    else:
        cred_rates = sim_eq.annual_returns
        cred_vol = sim_eq.annualised_vol
        p_below_ref = float((cred_rates < target_cred_pct / 100.0).mean())

    render_kpi_strip(
        [
            {
                "label": "CY2026 Total Outflows (Exits + Partial)",
                "value": f"₹{df_pw.loc[2026, 'Outflow']/1e5:.2f} L Cr",
                "sub": f"Exits ₹{df_pw.loc[2026,'Outflow_Exit']/1e5:.2f} · Partial ₹{df_pw.loc[2026,'Outflow_Partial']/1e5:.2f} L Cr",
                "emphasis": True,
            },
            {
                "label": "Peak Corpus Under Partial Withdrawals",
                "value": f"₹{cohort_pw.peak_corpus_lakh_cr:.1f} L Cr",
                "sub": f"Base (0% partial): ₹{cohort_base.peak_corpus_lakh_cr:.1f} L Cr · Crossover {cohort_pw.first_negative_net_flow_year}",
            },
            {
                "label": f"Credited-Rate Vol ({eq_pct}% Eq)",
                "value": f"{cred_vol*100:.2f}%",
                "sub": f"Raw portfolio vol: {sim_eq.annualised_vol*100:.2f}% · 11% raw vol: {sim_11.annualised_vol*100:.2f}%",
            },
            {
                "label": f"P(Annual Rate < {target_cred_pct:.2f}%)",
                "value": f"{p_below_ref*100:.1f}%",
                "sub": f"Pre-2050 coupon shortfall prob: {sim_eq.prob_coupon_shortfall_pre_2050*100:.1f}%",
                "emphasis": p_below_ref > 0.45,
            },
        ],
        cols=4,
    )

    # Charts: (1) Decomposition of Member Withdrawals (Retirement Exits vs Partial Advances)
    #         (2) Distribution of Raw Portfolio Return vs. Credited Interest Rate
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        sub = df_pw.loc[2025:2075]
        fig_wd = go.Figure()
        fig_wd.add_trace(go.Bar(x=sub.index, y=sub["Outflow_Exit"] / 1e5, name="Retirement / Full-Exit Outflows", marker_color=SLATE))
        fig_wd.add_trace(go.Bar(x=sub.index, y=sub["Outflow_Partial"] / 1e5, name=f"Partial Withdrawals ({partial_wd_pct:.2f}% p.a.)", marker_color=CRIMSON))
        fig_wd.add_trace(go.Scatter(x=sub.index, y=sub["Inflow"] / 1e5, name="Member Contributions", line=dict(color=TAUPE, width=2.2, dash="dash")))
        lay_w = _base_layout("Member Obligations: Exits, Partial Advances & Inflows", height=355, presentation=presentation)
        lay_w["barmode"] = "stack"
        lay_w["xaxis"]["title"] = "Year"
        lay_w["yaxis"]["title"] = "₹ Lakh Crore"
        fig_wd.update_layout(**lay_w)
        st.plotly_chart(fig_wd, use_container_width=True, config={"displayModeBar": False})

    with g2:
        fig_cr = go.Figure()
        fig_cr.add_trace(
            go.Histogram(
                x=sim_eq.annual_returns.ravel() * 100.0,
                histnorm="probability density",
                nbinsx=48,
                name=f"Raw Portfolio Return ({eq_pct}% Eq)",
                marker_color="rgba(46, 58, 70, 0.30)",
                marker_line=dict(color=SLATE, width=0.5),
            )
        )
        fig_cr.add_trace(
            go.Histogram(
                x=cred_rates.ravel() * 100.0,
                histnorm="probability density",
                nbinsx=48,
                name="Member Credited Rate" + (" (With Reserve)" if use_buffer else " (Unbuffered)"),
                marker_color="rgba(166, 25, 46, 0.45)",
                marker_line=dict(color=CRIMSON, width=0.6),
            )
        )
        fig_cr.add_vline(x=target_cred_pct, line_color=CRIMSON, line_width=1.6, line_dash="dash", annotation_text=f"Ref {target_cred_pct:.2f}%")
        lay_cr = _base_layout("Portfolio Return vs. Member Credited-Rate Distribution", height=355, presentation=presentation)
        lay_cr["barmode"] = "overlay"
        lay_cr["hovermode"] = "closest"
        lay_cr["xaxis"]["title"] = "Annual Rate (%)"
        lay_cr["yaxis"]["title"] = "Density"
        fig_cr.update_layout(**lay_cr)
        st.plotly_chart(fig_cr, use_container_width=True, config={"displayModeBar": False})

    # Partial Withdrawal Sensitivity Ladder Table
    render_section_header("Partial Withdrawal & FY26 Claim Reconciliation", "Assessing sensitivity to Para 68 member advances")
    pw_rows = []
    for pw in [0.0, 1.0, 1.5, 2.0, 2.5, 3.5]:
        r_pw = run_cohort_projection(inputs, partial_withdrawal_rate=pw / 100.0, equity_weight=eq_pct / 100.0)
        d = r_pw.annual_df
        pw_rows.append({
            "Partial WD Assumption": f"{pw:.1f}% p.a." + (" (Workbook Base)" if pw == 0 else ""),
            "CY26 Total Outflow (L Cr)": f"{d.loc[2026,'Outflow']/1e5:.2f}",
            "CY26 Corpus (L Cr)": f"{d.loc[2026,'Closing_Corpus']/1e5:.2f}",
            "Net-Flow Crossover": str(r_pw.first_negative_net_flow_year),
            "Coupon Breach Year": str(r_pw.coupon_breach_year),
            "Peak Corpus (L Cr)": f"{r_pw.peak_corpus_lakh_cr:.1f} ({r_pw.peak_corpus_year})",
            "Cum Coupon Gap 26–70": f"₹{r_pw.cumulative_coupon_gap_2026_2070_lakh_cr:.1f} L Cr",
        })
    render_institutional_table(pd.DataFrame(pw_rows), highlight_substring=f"{partial_wd_pct:.1f}%")

    render_section_header("FY26 Empirical Reconciliation Against Reported EPFO Figures", "All amounts in ₹ lakh crore")
    render_institutional_table(build_fy26_reconciliation_table(inputs), left_align_cols=[0, 5])

    render_methodology_note(
        "Member Sustainability",
        "Partial withdrawals are modeled as an incremental annual cash drain on surviving non-exiting cohorts, reducing compounded balances "
        "and raising liquidity needs. Because EPF is a pooled defined-contribution fund declaring a uniform annual rate, aggregate coupon "
        "coverage does not eliminate individual-account crediting pressure during negative equity years.",
    )
