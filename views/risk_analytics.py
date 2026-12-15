"""Page 5: Risk & Stress Testing — 8 predefined + customizable stress scenarios & cross-allocation heatmap."""

from __future__ import annotations

import copy
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from engine.data_loader import EPFModelInputs
from engine.stress_testing import get_predefined_stress_scenarios, evaluate_stress_scenario, build_stress_heatmap
from components.layout import render_page_header, render_section_header, render_kpi_strip, render_methodology_note
from components.charts import plot_stress_heatmap, CRIMSON, SLATE, _base_layout
from components.tables import render_institutional_table


def render_risk_analytics(inputs: EPFModelInputs, presentation: bool = False) -> None:
    render_page_header(
        kicker="Section 05 · Adverse Regime & Tail-Risk Analytics",
        title="Risk & Stress Testing",
        description=(
            "Evaluate portfolio resilience across eight historical-calibrated and hypothetical adverse regimes. "
            "Inspect Year-1 losses, corpus impact, recovery periods, credited-rate pressure, and liquidity coverage across equity allocations."
        ),
    )

    scenarios = get_predefined_stress_scenarios()
    scenario_map = {s.name: s for s in scenarios}

    # Interactive Stress Scenario Explorer + Custom Shock Overrides
    c_sel1, c_sel2, c_sel3 = st.columns([2.2, 1.1, 1.1])
    with c_sel1:
        chosen_name = st.selectbox("Select Stress Scenario", options=list(scenario_map.keys()), index=6)
    with c_sel2:
        focal_eq = st.slider("Focal Equity Share (%)", min_value=0, max_value=60, value=20, step=1)
    with c_sel3:
        hm_metric = st.selectbox(
            "Heatmap Metric",
            options=["yr1_return", "max_drawdown", "corpus_diff_yr3_pct"],
            format_func=lambda m: {
                "yr1_return": "Year-1 Portfolio Return (%)",
                "max_drawdown": "Max Index Drawdown (%)",
                "corpus_diff_yr3_pct": "Year-3 Corpus Change vs. Base (%)",
            }[m],
        )

    base_spec = copy.deepcopy(scenario_map[chosen_name])

    # Explicit Historical vs. Hypothetical badge & assumption transparency
    st.markdown(
        f'<div class="epfo-note-strip"><b>Classification:</b> <span class="badge-disclosed">{base_spec.category.upper()}</span> &nbsp; '
        f'{base_spec.description}<br><b>Baseline Shock Assumptions:</b> {base_spec.assumptions_note}</div>',
        unsafe_allow_html=True,
    )

    if not presentation:
        with st.expander("Customize Stress Parameters for Selected Scenario", expanded=False):
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                base_spec.eq_shock_yr1 = st.slider("Year-1 Equity Shock (%)", -65, 10, int(round(base_spec.eq_shock_yr1 * 100)), step=5) / 100.0
                base_spec.eq_shock_yr2 = st.slider("Year-2 Equity Return (%)", -35, 25, int(round(base_spec.eq_shock_yr2 * 100)), step=5) / 100.0
            with m2:
                base_spec.yield_shock_bps = float(st.slider("10Y Yield Shock (bps)", -200, 300, int(round(base_spec.yield_shock_bps)), step=25))
                base_spec.corp_spread_bps = float(st.slider("AAA Credit Spread Shock (bps)", 0, 350, int(round(base_spec.corp_spread_bps)), step=25))
            with m3:
                base_spec.withdrawal_surge = st.slider("Years 1–3 Withdrawal Multiplier (×)", 1.0, 2.0, float(base_spec.withdrawal_surge), step=0.05)
                base_spec.inflation_shock = st.slider("Stress CPI Inflation (%)", 2.0, 12.0, float(base_spec.inflation_shock * 100), step=0.5) / 100.0
            with m4:
                base_spec.mtm_bonds = st.checkbox("Apply Full-MTM Bond Repricing (D=7.975)", value=base_spec.mtm_bonds)
                st.caption("Toggle off to inspect book-accrual accounting impact only.")

    # Evaluate selected scenario on Focal Allocation AND 11% Benchmark
    res_focal = evaluate_stress_scenario(inputs, base_spec, equity_weight=focal_eq / 100.0, corp_weight=min(0.20, 1.0 - focal_eq / 100.0))
    res_bm = evaluate_stress_scenario(inputs, base_spec, equity_weight=0.11, corp_weight=0.20)

    render_kpi_strip(
        [
            {
                "label": f"Year-1 Portfolio Return ({focal_eq}% Eq)",
                "value": f"{res_focal['yr1_return']*100:+.2f}%",
                "sub": f"11% BM: {res_bm['yr1_return']*100:+.2f}% · Real: {res_focal['yr1_real_return']*100:+.2f}%",
                "emphasis": res_focal["yr1_return"] < 0,
            },
            {
                "label": "Year-3 Corpus Impact vs. Base",
                "value": f"₹{res_focal['corpus_diff_yr3_lcr']:+.2f} L Cr",
                "sub": f"{res_focal['corpus_diff_yr3_pct']*100:+.2f}% vs. unstressed ({res_bm['corpus_diff_yr3_pct']*100:+.2f}% at 11%)",
            },
            {
                "label": "Max Drawdown & Recovery",
                "value": f"{res_focal['max_drawdown']*100:.2f}%",
                "sub": f"Est. recovery: {res_focal['recovery_years']:.1f} yrs (11% BM: {res_bm['recovery_years']:.1f} yrs)",
                "emphasis": res_focal["max_drawdown"] > 0.10,
            },
            {
                "label": "Credited-Rate & Liquidity Impact",
                "value": f"{res_focal['credited_impact_bps']:+.0f} bps",
                "sub": f"Min Cash Coverage (In+Coup/WD): {res_focal['min_liquidity_coverage']:.2f}×",
            },
        ],
        cols=4,
    )

    # Trajectory charts: Stressed Index & Stressed Corpus
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        fig_idx = go.Figure()
        yrs = res_focal["corpus_years"]
        fig_idx.add_trace(go.Scatter(x=yrs, y=res_focal["base_index"] * 100, name=f"Unstressed ({focal_eq}% Eq)", line=dict(color="#9AA5B1", width=1.6, dash="dot")))
        fig_idx.add_trace(go.Scatter(x=yrs, y=res_bm["stressed_index"] * 100, name="Stressed 11% Benchmark", line=dict(color=SLATE, width=2.0, dash="dash")))
        fig_idx.add_trace(go.Scatter(x=yrs, y=res_focal["stressed_index"] * 100, name=f"Stressed {focal_eq}% Equity", line=dict(color=CRIMSON, width=2.5)))
        lay_i = _base_layout("Chained Return Index Path Under Stress (Base = 100)", height=340, presentation=presentation)
        lay_i["xaxis"]["title"] = "Year"
        lay_i["yaxis"]["title"] = "Chained Index (2025 = 100)"
        fig_idx.update_layout(**lay_i)
        st.plotly_chart(fig_idx, use_container_width=True, config={"displayModeBar": False})

    with g2:
        fig_cp = go.Figure()
        fig_cp.add_trace(go.Scatter(x=yrs, y=res_focal["base_corpus"] / 1e5, name=f"Unstressed Corpus ({focal_eq}% Eq)", line=dict(color="#9AA5B1", width=1.6, dash="dot")))
        fig_cp.add_trace(go.Scatter(x=yrs, y=res_bm["stressed_corpus"] / 1e5, name="Stressed 11% Benchmark", line=dict(color=SLATE, width=2.0, dash="dash")))
        fig_cp.add_trace(go.Scatter(x=yrs, y=res_focal["stressed_corpus"] / 1e5, name=f"Stressed {focal_eq}% Equity", line=dict(color=CRIMSON, width=2.5)))
        lay_c = _base_layout("Projected Corpus Under Stress (₹ Lakh Crore)", height=340, presentation=presentation)
        lay_c["xaxis"]["title"] = "Year"
        lay_c["yaxis"]["title"] = "Corpus (₹ Lakh Crore)"
        fig_cp.update_layout(**lay_c)
        st.plotly_chart(fig_cp, use_container_width=True, config={"displayModeBar": False})

    # Stress-Test Heatmap across ALL 8 scenarios x 7 equity allocations
    render_section_header("Cross-Allocation Stress-Test Heatmap", "Historical-Calibrated [Hist] vs. Hypothetical [Hypo] regimes")
    updated_specs = [base_spec if s.key == base_spec.key else s for s in scenarios]
    hm_df = build_stress_heatmap(
        inputs,
        updated_specs,
        equity_weights=[0.11, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
        corp_weight=0.20,
        metric=hm_metric,
    )
    hm_title_map = {
        "yr1_return": "Year-1 Portfolio Return Under Adverse Scenarios (%)",
        "max_drawdown": "Peak-to-Trough Index Drawdown Under Adverse Scenarios (%)",
        "corpus_diff_yr3_pct": "Year-3 Corpus Deviation vs. Unstressed Baseline (%)",
    }
    st.plotly_chart(plot_stress_heatmap(hm_df, title=hm_title_map[hm_metric], unit="%", presentation=presentation), use_container_width=True, config={"displayModeBar": False})

    # Summary Table across all 8 scenarios for Focal Equity Share
    render_section_header(f"Comprehensive 8-Scenario Diagnostic Table ({focal_eq}% Equity vs. 11% Benchmark)", "15-year stress window")
    t_rows = []
    for sp in updated_specs:
        rf = evaluate_stress_scenario(inputs, sp, equity_weight=focal_eq / 100.0, corp_weight=min(0.20, 1.0 - focal_eq / 100.0))
        rb = evaluate_stress_scenario(inputs, sp, equity_weight=0.11, corp_weight=0.20)
        t_rows.append({
            "Scenario": sp.name,
            "Origin": sp.category,
            "Basis": "Full-MTM" if sp.mtm_bonds else "Accrual",
            f"Yr-1 Ret ({focal_eq}%)": f"{rf['yr1_return']*100:+.2f}%",
            "Yr-1 Ret (11%)": f"{rb['yr1_return']*100:+.2f}%",
            f"MDD ({focal_eq}%)": f"{rf['max_drawdown']*100:.2f}%",
            "Recovery (Yrs)": f"{rf['recovery_years']:.1f}",
            "Yr-3 Corpus Δ": f"₹{rf['corpus_diff_yr3_lcr']:+.2f} L Cr",
            "Min Liq. Cov.": f"{rf['min_liquidity_coverage']:.2f}×",
        })
    render_institutional_table(pd.DataFrame(t_rows), highlight_substring=base_spec.name[:16], left_align_cols=[0, 1, 2])

    render_methodology_note(
        "Stress Testing & Duration Repricing",
        "Historical-Calibrated scenarios anchor shock magnitudes to observed Indian market crises (2008 GFC, 2011 equity drawdown, 2013/2022 rate spikes, "
        "2018–2019 NBFC credit spread widening). Hypothetical scenarios test tail combinations not observed simultaneously in the 1998–2025 sample. "
        "Full-MTM debt repricing applies the workbook's blended modified duration (D_mod = 7.975) to Year-1 yield shifts.",
    )
