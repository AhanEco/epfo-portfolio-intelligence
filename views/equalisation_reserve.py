"""Page 7: Equalisation Reserve — Policy design simulator for return smoothing & crediting stability."""

from __future__ import annotations

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from engine.data_loader import EPFModelInputs
from engine.monte_carlo import SimulationConfig, generate_market_scenarios, simulate_strategy
from engine.risk_metrics import EqualisationReserveConfig, simulate_equalisation_reserve
from components.layout import render_page_header, render_section_header, render_kpi_strip, render_methodology_note
from components.charts import plot_equalisation_comparison, CRIMSON, CRIMSON_SOFT, SLATE, SLATE_LIGHT, _base_layout
from components.tables import render_institutional_table


def render_equalisation_reserve(inputs: EPFModelInputs, presentation: bool = False) -> None:
    render_page_header(
        kicker="Section 07 · Institutional Governance Design Proposal",
        title="Equalisation Reserve Simulator",
        description=(
            "Explore a rule-based return-smoothing buffer that retains a fraction of surplus returns in strong market years "
            "and releases funds during downturns to stabilise annual member crediting rates."
        ),
    )

    # Mandatory explicit governance caveat per prompt Section 10
    st.markdown(
        '<div class="epfo-caveat"><b>Governance &amp; Policy Status Notice:</b> The Equalisation Reserve analysed below is an '
        '<b>illustrative policy design proposal</b> intended for Committee evaluation. It is <b>not</b> an approved or existing '
        'EPFO statutory mechanism and would require formal actuarial valuation, accounting-standard alignment, and legal/CBT governance approval prior to adoption.</div>',
        unsafe_allow_html=True,
    )

    with st.form("eq_reserve_form", border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            eq_pct = st.slider("Portfolio Equity Allocation (%)", min_value=11, max_value=40, value=20, step=1)
            surplus_thresh = st.number_input("Surplus Skim Threshold Return (%)", min_value=7.0, max_value=11.0, value=8.25, step=0.25)
        with c2:
            skim_share = st.slider("Surplus Share Allocated to Reserve (%)", min_value=10, max_value=100, value=50, step=5)
            max_res = st.slider("Maximum Reserve Cap (% of Corpus)", min_value=1.0, max_value=12.0, value=5.0, step=0.5)
        with c3:
            draw_trigger = st.number_input("Reserve Utilisation Trigger Floor (%)", min_value=6.0, max_value=9.0, value=7.75, step=0.25)
            max_draw = st.slider("Annual Drawdown Cap (% of Corpus)", min_value=0.5, max_value=10.0, value=5.0, step=0.5)

        c4, c5, c6 = st.columns([1.2, 1.2, 1.4], vertical_alignment="bottom")
        with c4:
            init_res = st.slider("Opening Seed Reserve (% of Corpus)", min_value=0.0, max_value=3.0, value=1.0, step=0.25)
        with c5:
            sample_path = st.number_input("Inspect Sample Path #", min_value=1, max_value=10000, value=42, step=1)
        with c6:
            run_er = st.form_submit_button("SIMULATE EQUALISATION RESERVE", type="primary", use_container_width=True)

    er_cfg = EqualisationReserveConfig(
        surplus_threshold=surplus_thresh / 100.0,
        skim_share=skim_share / 100.0,
        max_reserve_pct=max_res / 100.0,
        draw_trigger=draw_trigger / 100.0,
        initial_reserve_pct=init_res / 100.0,
        max_annual_draw_pct=max_draw / 100.0,
        adverse_rate_floor=0.0750,
    )

    sim_cfg = SimulationConfig(
        n_paths=10000,
        seed=inputs.seed_default,
        horizon_years=45,
        erp=inputs.erp_base,
        eq_vol=inputs.eq_vol_base,
        dy_vol=inputs.dy_vol_base,
        y10_anchor=inputs.y10_anchor_base,
        rho_eq_y=inputs.rho_eq_y,
    )
    sc = generate_market_scenarios(inputs, sim_cfg)
    focal_sim = simulate_strategy(inputs, sc, equity_weight=eq_pct / 100.0, corp_weight=0.20)
    eq_out = simulate_equalisation_reserve(focal_sim.annual_returns, er_cfg)

    render_kpi_strip(
        [
            {
                "label": "Credited-Rate Volatility Reduction",
                "value": f"−{eq_out['vol_reduction_pct']*100:.1f}%",
                "sub": f"Raw {eq_out['raw_vol']*100:.2f}% → Buffered {eq_out['smoothed_vol']*100:.2f}%",
                "emphasis": True,
            },
            {
                "label": "Mean Credited Rate (2026–2070)",
                "value": f"{eq_out['smoothed_mean']*100:.2f}%",
                "sub": f"Unbuffered mean: {eq_out['raw_mean']*100:.2f}% (net drag {(eq_out['smoothed_mean']-eq_out['raw_mean'])*10000:+.1f} bps)",
            },
            {
                "label": "Adverse Years (< 7.50% Return)",
                "value": f"{eq_out['smoothed_p_adverse']*100:.1f}%",
                "sub": f"Unbuffered: {eq_out['raw_p_adverse']*100:.1f}% · Neg yrs: {eq_out['raw_p_negative']*100:.2f}% → {eq_out['smoothed_p_negative']*100:.2f}%",
                "emphasis": True,
            },
            {
                "label": "Terminal Reserve Balance (Mean)",
                "value": f"{eq_out['mean_end_reserve_pct']*100:.2f}%",
                "sub": f"Paths hitting zero reserve at any yr: {eq_out['p_reserve_exhausted']*100:.1f}%",
            },
        ],
        cols=4,
    )

    # Visualisations: (1) Single-path raw vs smoothed credited rate, (2) Reserve accumulation/utilisation bands
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        st.plotly_chart(
            plot_equalisation_comparison(focal_sim.years, focal_sim.annual_returns, eq_out, sample_path_idx=int(sample_path) - 1, presentation=presentation),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with g2:
        yrs_b = focal_sim.corpus_years
        fig_rb = go.Figure()
        fig_rb.add_trace(go.Scatter(x=yrs_b, y=eq_out["p90_reserve_path"] * 100.0, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_rb.add_trace(
            go.Scatter(
                x=yrs_b, y=eq_out["p10_reserve_path"] * 100.0, mode="lines",
                fill="tonexty", fillcolor=CRIMSON_SOFT, line=dict(width=0),
                name="10th–90th Percentile Reserve Band",
            )
        )
        fig_rb.add_trace(
            go.Scatter(
                x=yrs_b, y=eq_out["median_reserve_path"] * 100.0, mode="lines",
                line=dict(color=CRIMSON, width=2.4), name="Median Reserve Balance (% of Corpus)",
            )
        )
        fig_rb.add_hline(y=max_res, line_color=SLATE, line_dash="dash", line_width=1.2, annotation_text=f"Hard Cap ({max_res:.1f}%)")
        lay_rb = _base_layout("Reserve Accumulation & Utilisation Trajectory (% of Corpus)", height=350, presentation=presentation)
        lay_rb["xaxis"]["title"] = "Year"
        lay_rb["yaxis"]["title"] = "Reserve Balance (% of Corpus)"
        fig_rb.update_layout(**lay_rb)
        st.plotly_chart(fig_rb, use_container_width=True, config={"displayModeBar": False})

    # Side-by-side comparison across 11% to 35% equity allocations under active reserve parameters
    render_section_header("Cross-Allocation Smoothing Comparison (10,000 Paths, 2026–2070)", "Side-by-side: Unbuffered vs. Equalisation Reserve")
    ladder_rows = []
    eq_ladder = [11, 15, 20, 25, 30, 35]
    raw_vols, sm_vols = [], []
    for e in eq_ladder:
        sim_e = focal_sim if e == eq_pct else simulate_strategy(inputs, sc, equity_weight=e / 100.0, corp_weight=0.20)
        eo = eq_out if e == eq_pct else simulate_equalisation_reserve(sim_e.annual_returns, er_cfg)
        raw_vols.append(eo["raw_vol"] * 100.0)
        sm_vols.append(eo["smoothed_vol"] * 100.0)
        ladder_rows.append({
            "Equity Share": f"{e}% Equity" + (" (Selected)" if e == eq_pct else ""),
            "Raw Mean (%)": f"{eo['raw_mean']*100:.2f}%",
            "Buffered Mean (%)": f"{eo['smoothed_mean']*100:.2f}%",
            "Raw Vol (%)": f"{eo['raw_vol']*100:.2f}%",
            "Buffered Vol (%)": f"{eo['smoothed_vol']*100:.2f}%",
            "Vol Reduction": f"−{eo['vol_reduction_pct']*100:.1f}%",
            "P(<7.50%) Raw → Buf": f"{eo['raw_p_adverse']*100:.1f}% → {eo['smoothed_p_adverse']*100:.1f}%",
            "P(<0%) Raw → Buf": f"{eo['raw_p_negative']*100:.2f}% → {eo['smoothed_p_negative']*100:.2f}%",
            "End Reserve": f"{eo['mean_end_reserve_pct']*100:.2f}%",
        })

    render_institutional_table(pd.DataFrame(ladder_rows), highlight_substring="(Selected)")

    # Visual bar comparison of volatility reduction
    fig_vc = go.Figure()
    x_lbls = [f"{e}% Eq" for e in eq_ladder]
    fig_vc.add_trace(go.Bar(x=x_lbls, y=raw_vols, name="Unbuffered Annual Volatility", marker_color=SLATE_LIGHT))
    fig_vc.add_trace(go.Bar(x=x_lbls, y=sm_vols, name="With Equalisation Reserve", marker_color=CRIMSON))
    fig_vc.add_hline(y=raw_vols[1], line_color=SLATE, line_dash="dot", line_width=1.2, annotation_text=f"Unbuffered 15% Eq Vol ({raw_vols[1]:.2f}%)")
    lay_vc = _base_layout("Annual Credited-Rate Volatility: Unbuffered vs. Equalisation Reserve", height=320, presentation=presentation)
    lay_vc["barmode"] = "group"
    lay_vc["yaxis"]["title"] = "Annual Return Volatility (%)"
    fig_vc.update_layout(**lay_vc)
    st.plotly_chart(fig_vc, use_container_width=True, config={"displayModeBar": False})

    render_methodology_note(
        "Equalisation Reserve Mechanics",
        "Each year t, skim_t = min(skim_share × max(0, r_t − threshold), max(0, cap − B_{t−1})); "
        "draw_t = min(max(0, trigger − (r_t − skim_t)), min(B_{t−1} + skim_t, annual_draw_cap)); "
        "r_credited,t = r_t − skim_t + draw_t. Intergenerational equity rules for exiting cohorts must be specified in formal statutory design.",
    )
