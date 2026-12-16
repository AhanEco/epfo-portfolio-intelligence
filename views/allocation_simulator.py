"""Page 2: Allocation Simulator & Gradual Equity Transition Simulator.

Flagship interactive laboratory enabling Board members to test custom 0%-100%
equity allocations, separate G-Sec/Corp bond weights, baseline vs. extension
market assumptions, individual path inspection, scenario saving, and phased
glidepath transitions — strictly on-demand via RUN SIMULATION.
"""

from __future__ import annotations

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from engine.data_loader import EPFModelInputs
from engine.monte_carlo import SimulationConfig, StrategySimResult
from engine.portfolio_engine import run_single_allocation_suite, run_gradual_transition_suite
from engine.risk_metrics import EqualisationReserveConfig
from components.layout import render_page_header, render_section_header, render_kpi_strip, render_methodology_note
from components.charts import (
    plot_corpus_fan_chart,
    plot_histogram_distribution,
    CRIMSON,
    SLATE,
    TAUPE,
    _base_layout,
)
from components.tables import render_institutional_table

QUICK_EQUITY_PRESETS = [11, 15, 20, 25, 30, 35, 40]


def render_allocation_simulator(inputs: EPFModelInputs, presentation: bool = False) -> None:
    render_page_header(
        kicker="Section 02 · Interactive Strategy Engine",
        title="Allocation Simulator & Gradual Transition",
        description=(
            "Configure strategic asset weights, simulation horizon, and market-risk specifications, then click "
            "RUN SIMULATION to execute the full Monte Carlo engine using Common Random Numbers against the 11% benchmark."
        ),
    )

    tab_sim, tab_trans = st.tabs(["Strategic Allocation Simulator", "Gradual Equity Transition Simulator"])

    # ==========================================================================
    # TAB 1: STRATEGIC ALLOCATION SIMULATOR
    # ==========================================================================
    with tab_sim:
        if "sim_eq_pct" not in st.session_state:
            st.session_state["sim_eq_pct"] = 20
        if "sim_corp_pct" not in st.session_state:
            st.session_state["sim_corp_pct"] = 20

        # Quick-selection scenario buttons (update widget state cleanly before controls)
        st.markdown('<div style="font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;color:#777777;margin-bottom:0.35rem;">Quick-Selection Scenarios (Equity / Total Debt)</div>', unsafe_allow_html=True)
        q_cols = st.columns(len(QUICK_EQUITY_PRESETS))
        for idx, eq_p in enumerate(QUICK_EQUITY_PRESETS):
            with q_cols[idx]:
                lbl = f"{eq_p}% / {100-eq_p}%" + (" ★" if eq_p == 11 else "")
                if st.button(lbl, key=f"preset_eq_{eq_p}", use_container_width=True, type="secondary"):
                    st.session_state["sim_eq_pct"] = eq_p
                    st.session_state["sim_corp_pct"] = min(20, 100 - eq_p)
                    st.rerun()

        # Live allocation controls (weights update immediately; Monte Carlo runs ONLY on RUN SIMULATION)
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([1.3, 1.3, 1.1, 1.1])
            with c1:
                eq_pct = st.slider(
                    "Target Equity Allocation (%)",
                    min_value=0,
                    max_value=100,
                    step=1,
                    key="sim_eq_pct",
                    help="Total Debt automatically adjusts to 100% − Equity.",
                )
            total_debt_pct = 100 - eq_pct
            st.session_state["sim_corp_pct"] = min(int(st.session_state.get("sim_corp_pct", 20)), total_debt_pct)
            with c2:
                if total_debt_pct == 0:
                    st.slider(
                        "Corporate Bonds — AAA (% of Total)",
                        min_value=0,
                        max_value=1,
                        value=0,
                        step=1,
                        disabled=True,
                        key="sim_corp_pct_disabled",
                        help="Sub-sleeve within Total Debt. Unavailable when Equity is 100%.",
                    )
                    corp_pct = 0
                else:
                    corp_pct = st.slider(
                        "Corporate Bonds — AAA (% of Total)",
                        min_value=0,
                        max_value=total_debt_pct,
                        step=1,
                        key="sim_corp_pct",
                        help="Sub-sleeve within Total Debt. EPFO workbook Scenarios A–G hold Corporate Bonds at 20% and adjust Government Securities (75% SDL / 25% IGB) to absorb the remaining debt weight.",
                    )
            goi_pct = max(0, total_debt_pct - corp_pct)

            with c3:
                horizon_yrs = st.selectbox(
                    "Simulation Horizon",
                    options=[10, 15, 25, 35, 45],
                    index=4,
                    format_func=lambda y: f"Aug 2026–{2025+y} ({y}Y)",
                )
                n_paths = st.selectbox("Monte Carlo Paths", options=[2000, 5000, 10000, 20000], index=2)

            with c4:
                seed_val = st.number_input("Reproducibility Seed", min_value=1, max_value=999999999, value=int(inputs.seed_default), step=1)
                method_mode = st.selectbox(
                    "Model Specification",
                    options=[
                        "Revised Aug-2026 (2-State MS-t · Accrual Debt)",
                        "Extension: MS-t + Full-MTM Debt (D_mod = 7.975)",
                        "Extension: Constant-Vol Student-t (df = 4.90)",
                        "Legacy Pre-Revision (Dec-2025 Gaussian · Annual)",
                    ],
                    index=0,
                )

            # Live 3-sleeve allocation breakdown strip (updates immediately as sliders move)
            st.markdown(
                f"""
                <div style="background:#FAFAF8;border:1px solid #EAE7E5;border-radius:4px;padding:0.65rem 0.9rem;margin:0.35rem 0 0.75rem 0;">
                    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:0.75rem;margin-bottom:0.45rem;">
                        <div style="display:flex;flex-wrap:wrap;gap:1.15rem;font-size:0.83rem;color:#242424;">
                            <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{CRIMSON};margin-right:6px;vertical-align:middle;"></span><strong>Equity:</strong> {eq_pct}%</span>
                            <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{SLATE};margin-right:6px;vertical-align:middle;"></span><strong>G-Sec / SDL (Auto):</strong> {goi_pct}%</span>
                            <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{TAUPE};margin-right:6px;vertical-align:middle;"></span><strong>Corporate AAA:</strong> {corp_pct}%</span>
                        </div>
                        <div style="font-size:0.82rem;color:#242424;font-weight:600;">
                            Total Debt (Auto): <span style="color:{SLATE};">{total_debt_pct}%</span>
                            <span style="color:#777777;font-weight:400;"> &nbsp;|&nbsp; Portfolio Total: 100%</span>
                        </div>
                    </div>
                    <div style="display:flex;width:100%;height:7px;border-radius:3px;overflow:hidden;background:#EAE7E5;">
                        <div style="width:{eq_pct}%;background:{CRIMSON};transition:width 0.15s ease;"></div>
                        <div style="width:{goi_pct}%;background:{SLATE};transition:width 0.15s ease;"></div>
                        <div style="width:{corp_pct}%;background:{TAUPE};transition:width 0.15s ease;"></div>
                    </div>
                    <div style="font-size:0.73rem;color:#777777;margin-top:0.38rem;">
                        EPFO workbook Scenarios A–G hold Corporate Bonds (AAA) at 20% and auto-adjust Government Securities (75% SDL / 25% IGB) so Total Debt always equals 100% − Equity. Drag the Corporate Bonds slider to customize the debt split.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("Advanced Capital-Market, Cash-Flow & Rebalancing Assumptions", expanded=False):
                a1, a2, a3, a4 = st.columns(4)
                with a1:
                    erp_pct = st.number_input("Equity Risk Premium (%)", min_value=0.0, max_value=12.0, value=round(inputs.erp_base * 100, 2), step=0.25)
                    eq_vol_pct = st.number_input("Equity Volatility (%)", min_value=5.0, max_value=45.0, value=round(inputs.eq_vol_base * 100, 2), step=0.5)
                with a2:
                    y10_anc_pct = st.number_input("Long-Run 10Y IGB Anchor (%)", min_value=3.0, max_value=12.0, value=round(inputs.y10_anchor_base * 100, 2), step=0.25)
                    rho_ey = st.number_input("Equity / Yield Correlation (ρ)", min_value=-0.80, max_value=0.80, value=round(inputs.rho_eq_y, 3), step=0.05)
                with a3:
                    init_corp_lcr = st.number_input("Initial Corpus (₹ Lakh Cr)", min_value=5.0, max_value=100.0, value=round(inputs.opening_aug26_total / 1e5, 3), step=0.5)
                    contrib_mult = st.number_input("Contribution Scale (×)", min_value=0.5, max_value=1.5, value=1.0, step=0.05)
                with a4:
                    wd_mult = st.number_input("Withdrawal Scale (×)", min_value=0.5, max_value=2.0, value=1.0, step=0.05)
                    infl_pct = st.number_input("Illustrative CPI Inflation (%)", min_value=1.0, max_value=12.0, value=4.5, step=0.25)
                b1, b2, b3 = st.columns(3)
                with b1:
                    reb_rule = st.selectbox(
                        "Rebalancing Rule",
                        options=["dynamic_gradual", "annual", "tolerance_band", "none"],
                        index=0,
                        format_func=lambda x: {
                            "dynamic_gradual": "Dynamic & Gradual Active (±1.5% Corridor)",
                            "annual": "Rigid Annual 100% Reset",
                            "tolerance_band": "Tolerance Band (±2.5%)",
                            "none": "No Rebalancing (Pure Drift)",
                        }[x],
                    )
                with b2:
                    midyear_irr = st.checkbox("Use Mid-Year XIRR Timing (Extension)", value=False)
                with b3:
                    enable_eq_res = st.checkbox("Apply Equalisation Reserve (5% Cap)", value=False)

            staged_signature = (
                eq_pct,
                corp_pct,
                int(horizon_yrs),
                int(n_paths),
                int(seed_val),
                method_mode,
                round(float(erp_pct), 4),
                round(float(eq_vol_pct), 4),
                round(float(y10_anc_pct), 4),
                round(float(rho_ey), 4),
                round(float(init_corp_lcr), 4),
                round(float(contrib_mult), 4),
                round(float(wd_mult), 4),
                round(float(infl_pct), 4),
                reb_rule,
                bool(midyear_irr),
                bool(enable_eq_res),
            )
            has_pending = (
                "active_sim_signature" in st.session_state
                and st.session_state["active_sim_signature"] != staged_signature
            )

            btn_col1, btn_col2 = st.columns([1.4, 3.6], vertical_alignment="center")
            with btn_col1:
                run_clicked = st.button("RUN SIMULATION", key="run_allocation_sim_btn", type="primary", use_container_width=True)
            with btn_col2:
                if has_pending:
                    st.markdown(
                        f'<div style="font-size:0.82rem;color:{CRIMSON};font-weight:500;">'
                        f'Staged mix updated to <strong>{eq_pct}% Equity / {total_debt_pct}% Debt</strong> '
                        f'(G-Sec/SDL {goi_pct}% · Corporate {corp_pct}%). Click <strong>RUN SIMULATION</strong> to recompute.'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption(
                        f"Executes exact vectorized simulation ({n_paths:,} CRN paths) against the 11% Equity / 89% Debt benchmark. "
                        "Monte Carlo recomputes only when RUN SIMULATION is clicked."
                    )

        # Map model specification toggle
        start_mode = "aug26"
        shock_model = "ms_t"
        debt_basis = "accrual"
        eff_reb = reb_rule
        eff_init_cr = float(init_corp_lcr) * 1e5
        if "Full-MTM" in method_mode:
            debt_basis = "full_mtm"
        elif "Constant-Vol Student-t" in method_mode:
            shock_model = "student_t"
        elif "Legacy Pre-Revision" in method_mode:
            start_mode = "dec25"
            shock_model = "normal"
            eff_reb = "annual"
            if abs(float(init_corp_lcr) - round(inputs.opening_aug26_total / 1e5, 3)) < 1e-3:
                eff_init_cr = inputs.opening_total

        if run_clicked or "active_sim_result" not in st.session_state:
            cfg = SimulationConfig(
                n_paths=int(n_paths),
                seed=int(seed_val),
                horizon_years=int(horizon_yrs),
                initial_corpus_cr=eff_init_cr,
                erp=float(erp_pct) / 100.0,
                eq_vol=float(eq_vol_pct) / 100.0,
                dy_vol=inputs.dy_vol_base,
                y10_anchor=float(y10_anc_pct) / 100.0,
                kappa=inputs.kappa,
                rho_eq_y=float(rho_ey),
                contrib_multiplier=float(contrib_mult),
                withdrawal_multiplier=float(wd_mult),
                inflation_rate=float(infl_pct) / 100.0,
                start_date_mode=start_mode,
                shock_model=shock_model,
                debt_basis=debt_basis,
                midyear_irr=bool(midyear_irr),
                rebalance_rule=eff_reb,
                rebalance_threshold=0.015 if eff_reb == "dynamic_gradual" else 0.025,
                equalisation_config=EqualisationReserveConfig() if enable_eq_res else None,
            )
            with st.spinner(f"Simulating {cfg.n_paths:,} Common-Random-Number paths across {cfg.horizon_years} years..."):
                target_res, bench_res, sc_obj = run_single_allocation_suite(
                    inputs,
                    cfg,
                    equity_weight=eq_pct / 100.0,
                    corp_weight=corp_pct / 100.0,
                    label=f"{eq_pct}% Equity / {100-eq_pct}% Debt",
                )
            st.session_state["active_sim_result"] = target_res
            st.session_state["active_sim_bench"] = bench_res
            st.session_state["active_sim_config"] = cfg
            st.session_state["active_sim_signature"] = staged_signature
            if run_clicked:
                st.rerun()

        target: StrategySimResult = st.session_state["active_sim_result"]
        bench: StrategySimResult = st.session_state["active_sim_bench"]
        active_cfg: SimulationConfig = st.session_state["active_sim_config"]

        # Explicit extension / governance label if non-standard specification active
        if not active_cfg.is_baseline_methodology:
            tag = "Legacy Pre-Revision Workbook Baseline" if active_cfg.is_legacy_workbook_baseline else "Proposed Extension / Custom Specification Active"
            st.markdown(
                f'<div class="epfo-caveat"><b>{tag}:</b> Start = <b>{active_cfg.start_date_mode.upper()}</b>, '
                f'Shock model = <b>{active_cfg.shock_model}</b>, Debt accounting = <b>{active_cfg.debt_basis}</b>, '
                f'Rebalancing = <b>{active_cfg.rebalance_rule}</b>.</div>',
                unsafe_allow_html=True,
            )

        # Save scenario to session toolbar
        sc_col1, sc_col2 = st.columns([3.5, 1.3], vertical_alignment="center")
        with sc_col1:
            scen_name = st.text_input(
                "Scenario Name (optional, for session comparison)",
                value=f"{target.equity_weight*100:.0f}% Eq ({active_cfg.debt_basis}, {active_cfg.horizon_years}Y)",
                label_visibility="collapsed",
            )
        with sc_col2:
            if st.button("Save Scenario to Session", type="secondary", use_container_width=True):
                saved = st.session_state.setdefault("saved_scenarios", [])
                saved.append({
                    "name": scen_name.strip() or target.label,
                    "equity": target.equity_weight,
                    "corp": target.corp_weight,
                    "mean_irr": target.mean_irr,
                    "mdd_p95": target.mdd_p95,
                    "vol": target.annualised_vol,
                    "config": active_cfg,
                })
                st.success(f"Saved '{scen_name}' to session library.")

        # Comprehensive 14-metric institutional readout
        delta_bps = (target.mean_irr - bench.mean_irr) * 10000.0
        p_out = target.vs_benchmark.get("p_ahead", float("nan"))
        gain_if_ahead = target.vs_benchmark.get("gain_if_ahead", float("nan"))
        loss_if_behind = target.vs_benchmark.get("loss_if_behind", float("nan"))

        render_kpi_strip(
            [
                {
                    "label": "Expected Annual IRR",
                    "value": f"{target.mean_irr*100:.2f}%",
                    "sub": f"vs. 11% BM: <span class='{'epfo-delta-pos' if delta_bps>=0 else 'epfo-delta-neg'}'>{delta_bps:+.1f} bps</span> · Real* {target.real_mean_irr*100:.2f}%",
                    "emphasis": True,
                },
                {
                    "label": f"Median {target.years[-1]} Corpus",
                    "value": f"₹{target.terminal_corpus_median_lcr:.1f} L Cr",
                    "sub": f"25th–75th: ₹{target.terminal_corpus_p25_lcr:.1f}–₹{target.terminal_corpus_p75_lcr:.1f} L Cr",
                },
                {
                    "label": "Annualised Volatility",
                    "value": f"{target.annualised_vol*100:.2f}%",
                    "sub": f"Credited-rate vol: {target.credited_rate_vol*100:.2f}%",
                },
                {
                    "label": "95th-Pct Max Drawdown",
                    "value": f"{target.mdd_p95*100:.2f}%",
                    "sub": f"Median MDD: {target.mdd_median*100:.2f}% · 99th: {target.mdd_p99*100:.2f}%",
                    "emphasis": target.mdd_p95 > 0.10,
                },
            ],
            cols=4,
        )

        render_kpi_strip(
            [
                {
                    "label": "5th / 95th Terminal Corpus",
                    "value": f"₹{target.terminal_corpus_p05_lcr:.1f} / ₹{target.terminal_corpus_p95_lcr:.1f} L Cr",
                    "sub": f"IRR 5th / 95th: {target.p05_irr*100:.2f}% / {target.p95_irr*100:.2f}%",
                },
                {
                    "label": "Annual 5% VaR / CVaR",
                    "value": f"{target.var_05_annual*100:.2f}% / {target.cvar_05_annual*100:.2f}%",
                    "sub": f"P(Negative Annual Return): {target.prob_negative_annual*100:.2f}%",
                },
                {
                    "label": "P(Outperform 11% Benchmark)",
                    "value": "Benchmark" if abs(target.equity_weight - bench.equity_weight) < 1e-4 else f"{p_out*100:.1f}%",
                    "sub": "Identical to benchmark" if abs(target.equity_weight - bench.equity_weight) < 1e-4 else f"Gain +{gain_if_ahead*100:.2f} pp · Loss {loss_if_behind*100:.2f} pp",
                },
                {
                    "label": "Liquidity Shortfall Prob",
                    "value": f"{target.prob_coupon_shortfall_pre_2050*100:.1f}% (Pre-2050)",
                    "sub": f"Any-yr coupon gap: {target.prob_coupon_shortfall_any_year*100:.1f}% · Depletion: {target.prob_corpus_depletion*100:.2f}%",
                },
            ],
            cols=4,
        )

        # Individual Path Inspector & Fan Chart
        render_section_header("Monte Carlo Corpus Fan & Individual Path Inspection", f"Seed {active_cfg.seed} · {active_cfg.n_paths:,} trials · {target.non_convergent_irrs} non-convergent IRRs")
        if not presentation:
            insp = st.multiselect(
                "Inspect Individual Simulation Paths (Path IDs)",
                options=[1, 7, 42, 100, 500, 1000, 2500, 5000, 7500, 9999],
                default=[],
                max_selections=5,
                help="Overlay individual simulated wealth trajectories on top of the percentile fan.",
            )
            insp_idx = [p - 1 for p in insp if p <= active_cfg.n_paths]
        else:
            insp_idx = []

        st.plotly_chart(
            plot_corpus_fan_chart(
                target,
                benchmark=bench if abs(target.equity_weight - bench.equity_weight) > 1e-4 else None,
                title=f"Projected Corpus Trajectory — {target.label} vs. 11% Benchmark",
                inspect_path_ids=insp_idx,
                presentation=presentation,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )

        # Three diagnostic histograms
        h1, h2 = st.columns(2, gap="medium")
        with h1:
            st.plotly_chart(
                plot_histogram_distribution(
                    target.corpus_paths[:, -1] / 1e5,
                    title=f"Distribution of Terminal Corpus ({target.years[-1]}, ₹ Lakh Cr)",
                    xaxis_title="Terminal Corpus (₹ Lakh Crore)",
                    scale_pct=False,
                    benchmark_values=bench.corpus_paths[:, -1] / 1e5 if abs(target.equity_weight - bench.equity_weight) > 1e-4 else None,
                    bench_label="11% Benchmark",
                    target_label=target.label,
                    presentation=presentation,
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        with h2:
            st.plotly_chart(
                plot_histogram_distribution(
                    target.annual_returns.ravel(),
                    title="Distribution of Annual Portfolio Returns (%)",
                    xaxis_title="Annual Portfolio Return (%)",
                    scale_pct=True,
                    benchmark_values=bench.annual_returns.ravel() if abs(target.equity_weight - bench.equity_weight) > 1e-4 else None,
                    bench_label="11% Benchmark",
                    target_label=target.label,
                    presentation=presentation,
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )

        h3, h4 = st.columns(2, gap="medium")
        with h3:
            st.plotly_chart(
                plot_histogram_distribution(
                    target.mdd_index,
                    title="Distribution of Maximum Drawdowns (Chained Index, %)",
                    xaxis_title="Maximum Drawdown (%)",
                    scale_pct=True,
                    benchmark_values=bench.mdd_index if abs(target.equity_weight - bench.equity_weight) > 1e-4 else None,
                    bench_label="11% Benchmark",
                    target_label=target.label,
                    presentation=presentation,
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        with h4:
            # Threshold exceedance probabilities & percentile breakdown table
            pct_df = pd.DataFrame([
                {"Metric": "Money-Weighted IRR — 5th Percentile", "Selected": f"{target.p05_irr*100:.2f}%", "11% Benchmark": f"{bench.p05_irr*100:.2f}%"},
                {"Metric": "Money-Weighted IRR — 25th Percentile", "Selected": f"{target.p25_irr*100:.2f}%", "11% Benchmark": f"{bench.p25_irr*100:.2f}%"},
                {"Metric": "Money-Weighted IRR — Median (50th)", "Selected": f"{target.median_irr*100:.2f}%", "11% Benchmark": f"{bench.median_irr*100:.2f}%"},
                {"Metric": "Money-Weighted IRR — 75th Percentile", "Selected": f"{target.p75_irr*100:.2f}%", "11% Benchmark": f"{bench.p75_irr*100:.2f}%"},
                {"Metric": "Money-Weighted IRR — 95th Percentile", "Selected": f"{target.p95_irr*100:.2f}%", "11% Benchmark": f"{bench.p95_irr*100:.2f}%"},
                {"Metric": "P(IRR > 7.75%)", "Selected": f"{target.prob_irr_gt_775*100:.1f}%", "11% Benchmark": f"{bench.prob_irr_gt_775*100:.1f}%"},
                {"Metric": "P(IRR > 8.00%)", "Selected": f"{target.prob_irr_gt_800*100:.1f}%", "11% Benchmark": f"{bench.prob_irr_gt_800*100:.1f}%"},
                {"Metric": "P(IRR > 8.25%)", "Selected": f"{target.prob_irr_gt_825*100:.1f}%", "11% Benchmark": f"{bench.prob_irr_gt_825*100:.1f}%"},
            ])
            st.markdown('<div style="margin-top:0.75rem;"></div>', unsafe_allow_html=True)
            render_institutional_table(
                pct_df,
                caption="*Real IRR computed via Fisher equation using illustrative CPI assumption; nominal metrics are directly model-sourced.",
            )

        render_methodology_note(
            "Allocation Simulator",
            "Every simulation run uses paired Common Random Numbers (`numpy.random.default_rng(seed)`) so differences vs. the 11% benchmark "
            "reflect purely strategic allocation effects. IRR is solved via damped Newton–Raphson with a bracketed Brent (`brentq`) safeguard "
            "(Brent fallbacks triggered: "
            f"{target.brent_fallbacks}; non-convergent: {target.non_convergent_irrs}).",
        )

    # ==========================================================================
    # TAB 2: GRADUAL EQUITY TRANSITION SIMULATOR
    # ==========================================================================
    with tab_trans:
        st.markdown(
            '<div class="epfo-note-strip"><b>Phased Transition vs. Ongoing Rebalancing:</b> Phased transition defines the multi-year '
            'glidepath from today’s 11% equity share to a new strategic target (e.g., 11% → 13% → 15% → 17.5% → 20%). Ongoing rebalancing '
            'governs how portfolio drift is managed <i>after</i> the target allocation is reached.</div>',
            unsafe_allow_html=True,
        )
        with st.form("transition_form", border=True):
            t1, t2, t3, t4, t5 = st.columns(5)
            with t1:
                tr_target_eq = st.slider("Target Equity (%)", min_value=12, max_value=50, value=20, step=1)
            with t2:
                tr_custom_yrs = st.slider("Custom Transition (Yrs)", min_value=2, max_value=15, value=5, step=1)
            with t3:
                tr_step_cap = st.number_input("Max Annual Step (%)", min_value=0.0, max_value=15.0, value=0.0, step=0.5, help="0 = unrestricted linear ramp")
            with t4:
                tr_reb_rule = st.selectbox(
                    "Post-Transition Rebalancing",
                    options=["dynamic_gradual", "annual", "tolerance_band", "none"],
                    index=0,
                    format_func=lambda x: {
                        "dynamic_gradual": "Dynamic Active Corridor",
                        "annual": "Rigid Annual Reset",
                        "tolerance_band": "Tolerance Band",
                        "none": "None (Pure Drift)",
                    }[x],
                )
            with t5:
                tr_reb_thresh = st.slider("Rebalancing Band (±%)", min_value=1.0, max_value=7.5, value=1.5, step=0.5)

            run_tr = st.form_submit_button("RUN TRANSITION COMPARISON", type="primary")

        if run_tr or "transition_suite_df" not in st.session_state:
            tr_cfg = SimulationConfig(
                n_paths=5000,
                seed=inputs.seed_default,
                horizon_years=45,
                erp=inputs.erp_base,
                eq_vol=inputs.eq_vol_base,
                dy_vol=inputs.dy_vol_base,
                y10_anchor=inputs.y10_anchor_base,
                rho_eq_y=inputs.rho_eq_y,
                start_date_mode="aug26",
                shock_model="ms_t",
                rebalance_rule=tr_reb_rule,
                rebalance_threshold=tr_reb_thresh / 100.0,
            )
            with st.spinner("Comparing Immediate, 3-Year, 5-Year, and 10-Year equity transitions (5,000 CRN paths)..."):
                tr_results, tr_df = run_gradual_transition_suite(
                    inputs,
                    tr_cfg,
                    start_equity=0.11,
                    target_equity=tr_target_eq / 100.0,
                    target_corp=0.20,
                    custom_transition_years=int(tr_custom_yrs),
                    annual_step_cap=(tr_step_cap / 100.0) if tr_step_cap > 0 else None,
                    rebalance_rule=tr_reb_rule,
                    rebalance_threshold=tr_reb_thresh / 100.0,
                )
            st.session_state["transition_suite_res"] = tr_results
            st.session_state["transition_suite_df"] = tr_df

        tr_res = st.session_state["transition_suite_res"]
        tr_df = st.session_state["transition_suite_df"]

        render_section_header("Transition Glidepath Comparison", "Common Random Numbers vs. 11% Status Quo (2026–2070)")
        render_institutional_table(tr_df, highlight_substring="5-Year")

        # Glidepath step trajectory chart (First 15 years)
        fig_gp = go.Figure()
        colors_tr = [CRIMSON, SLATE, "#7D1425", TAUPE, "#4A6B5D"]
        idx_c = 0
        for lbl, r_obj in tr_res.items():
            if lbl == "Status Quo":
                continue
            yrs_15 = r_obj.years[:15]
            eq_15 = r_obj.schedule.eq_weights[:15] * 100.0
            fig_gp.add_trace(
                go.Scatter(
                    x=yrs_15,
                    y=eq_15,
                    mode="lines+markers",
                    name=lbl,
                    line=dict(color=colors_tr[idx_c % len(colors_tr)], width=2.2),
                    marker=dict(size=6),
                )
            )
            idx_c += 1
        lay_gp = _base_layout("Scheduled Equity Allocation Glidepath (2026–2040)", height=340, presentation=presentation)
        lay_gp["xaxis"]["title"] = "Year"
        lay_gp["yaxis"]["title"] = "Target Equity Weight (%)"
        fig_gp.update_layout(**lay_gp)
        st.plotly_chart(fig_gp, use_container_width=True, config={"displayModeBar": False})
