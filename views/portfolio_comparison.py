"""Page 3: Portfolio Comparison — Simultaneous CRN evaluation of up to 6 allocation strategies."""

from __future__ import annotations

import streamlit as st
import pandas as pd

from engine.data_loader import EPFModelInputs
from engine.monte_carlo import SimulationConfig
from engine.portfolio_engine import run_multi_strategy_comparison
from components.layout import render_page_header, render_section_header, render_methodology_note
from components.tables import render_institutional_table
from components.charts import (
    plot_risk_return_scatter,
    plot_strategy_bar_comparison,
    plot_return_percentile_whiskers,
)


DEFAULT_STRATEGIES = [
    ("Strategy A · 11% Equity", 11, 20),
    ("Strategy B · 15% Equity", 15, 20),
    ("Strategy C · 20% Equity", 20, 20),
    ("Strategy D · 25% Equity", 25, 20),
    ("Strategy E · 30% Equity", 30, 20),
    ("Strategy F · 40% Equity", 40, 20),
]


def render_portfolio_comparison(inputs: EPFModelInputs, presentation: bool = False) -> None:
    render_page_header(
        kicker="Section 03 · Multi-Strategy Trade-Off Analysis",
        title="Portfolio Comparison",
        description=(
            "Compare up to six portfolio strategies simultaneously under identical Common Random Numbers. "
            "Trade-offs between higher expected returns, volatility, drawdowns, and credited-rate stability are presented transparently."
        ),
    )

    with st.form("portfolio_comparison_form", border=True):
        c_top1, c_top2, c_top3, c_top4 = st.columns([1.2, 1.2, 1.2, 1.3])
        with c_top1:
            n_strats = st.slider("Strategies to Compare", min_value=2, max_value=6, value=6)
        with c_top2:
            horizon_yrs = st.selectbox("Horizon", options=[25, 45], index=1, format_func=lambda y: f"Aug 2026–{2025+y} ({y}Y)")
        with c_top3:
            n_paths = st.selectbox("Monte Carlo Paths", options=[5000, 10000], index=1)
        with c_top4:
            spec_mode = st.selectbox(
                "Engine Specification",
                options=[
                    "Revised Aug-2026 (MS-t · Dynamic)",
                    "Extension: MS-t + Full-MTM Debt",
                    "Legacy Baseline (Dec-2025 Gaussian)",
                ],
                index=0,
            )

        cols = st.columns(n_strats)
        strat_inputs = []
        for i in range(n_strats):
            def_lbl, def_eq, def_corp = DEFAULT_STRATEGIES[i]
            with cols[i]:
                st.markdown(f'<div style="font-size:0.72rem;font-weight:600;color:#777777;margin-bottom:0.2rem;">Strategy {chr(65+i)}</div>', unsafe_allow_html=True)
                eq_v = st.number_input("Equity %", min_value=0, max_value=80, value=def_eq, step=1, key=f"cmp_eq_{i}")
                corp_v = st.number_input("Corp %", min_value=0, max_value=max(0, 100 - eq_v), value=min(def_corp, 100 - eq_v), step=5, key=f"cmp_cp_{i}")
                strat_inputs.append((f"Strategy {chr(65+i)} ({eq_v}% Eq)", eq_v / 100.0, corp_v / 100.0))

        bm_col1, bm_col2 = st.columns([2.2, 1.3], vertical_alignment="bottom")
        with bm_col1:
            bm_choice = st.selectbox(
                "Designated Benchmark Strategy",
                options=list(range(n_strats)),
                index=0,
                format_func=lambda idx: strat_inputs[idx][0],
            )
        with bm_col2:
            run_cmp = st.form_submit_button("RUN STRATEGY COMPARISON", type="primary", use_container_width=True)

    # Optionally include saved session scenarios info
    saved = st.session_state.get("saved_scenarios", [])
    if saved and not presentation:
        st.markdown(
            f'<div class="epfo-note-strip"><b>Session Library:</b> {len(saved)} saved scenario(s) available in the left rail '
            f'({", ".join(s["name"] for s in saved[-3:])}). You may enter any saved equity/corporate split above to compare directly under Common Random Numbers.</div>',
            unsafe_allow_html=True,
        )

    if run_cmp or "cmp_results" not in st.session_state:
        is_legacy = "Legacy" in spec_mode
        debt_mode = "full_mtm" if "Full-MTM" in spec_mode else "accrual"
        cfg = SimulationConfig(
            n_paths=int(n_paths),
            seed=inputs.legacy_seed if is_legacy else inputs.seed_default,
            horizon_years=int(horizon_yrs),
            erp=inputs.erp_base,
            eq_vol=inputs.eq_vol_base,
            dy_vol=inputs.dy_vol_base,
            y10_anchor=inputs.y10_anchor_base,
            rho_eq_y=inputs.rho_eq_y,
            start_date_mode="dec25" if is_legacy else "aug26",
            shock_model="normal" if is_legacy else "ms_t",
            rebalance_rule="annual" if is_legacy else "dynamic_gradual",
            rebalance_threshold=0.015,
            debt_basis=debt_mode,
        )
        with st.spinner(f"Simulating {n_strats} strategies across {cfg.n_paths:,} shared Common-Random-Number paths..."):
            res_list, cmp_df, _ = run_multi_strategy_comparison(inputs, cfg, strat_inputs, benchmark_index=int(bm_choice))
        st.session_state["cmp_results"] = res_list
        st.session_state["cmp_df"] = cmp_df
        st.session_state["cmp_bm_idx"] = int(bm_choice)
        st.session_state["cmp_cfg"] = cfg

    results = st.session_state["cmp_results"]
    cmp_df = st.session_state["cmp_df"]
    bm_idx = st.session_state["cmp_bm_idx"]
    cmp_cfg = st.session_state["cmp_cfg"]

    render_section_header(
        "Side-by-Side Quantitative Comparison",
        f"Common Random Numbers · Seed {cmp_cfg.seed} · {cmp_cfg.n_paths:,} trials · {cmp_cfg.debt_basis.upper()} debt",
    )
    render_institutional_table(cmp_df, highlight_substring="[Benchmark]")

    # Visualisations 1 & 2
    v1, v2 = st.columns(2, gap="medium")
    with v1:
        st.plotly_chart(plot_risk_return_scatter(results, benchmark_idx=bm_idx, presentation=presentation), use_container_width=True, config={"displayModeBar": False})
    with v2:
        st.plotly_chart(
            plot_strategy_bar_comparison(
                results,
                metric_fn=lambda r: r.terminal_corpus_median_lcr,
                title=f"Median Terminal Corpus ({results[0].years[-1]}, ₹ Lakh Crore)",
                yaxis_title="Median Corpus (₹ Lakh Cr)",
                benchmark_idx=bm_idx,
                fmt="₹{:.1f}",
                presentation=presentation,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # Visualisations 3 & 4
    v3, v4 = st.columns(2, gap="medium")
    with v3:
        st.plotly_chart(
            plot_strategy_bar_comparison(
                results,
                metric_fn=lambda r: r.mdd_p95 * 100.0,
                title="Severe Maximum Drawdown Comparison (95th Percentile, %)",
                yaxis_title="95th-Pct Max Drawdown (%)",
                benchmark_idx=bm_idx,
                fmt="{:.1f}%",
                presentation=presentation,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with v4:
        st.plotly_chart(plot_return_percentile_whiskers(results, benchmark_idx=bm_idx, presentation=presentation), use_container_width=True, config={"displayModeBar": False})

    # Visualisation 5: Probability of outperforming benchmark
    non_bm = [r for i, r in enumerate(results) if i != bm_idx]
    if non_bm:
        st.plotly_chart(
            plot_strategy_bar_comparison(
                non_bm,
                metric_fn=lambda r: r.vs_benchmark.get("p_ahead", 0.0) * 100.0,
                title=f"Probability of Outperforming Benchmark ({results[bm_idx].label}) on Paired Paths",
                yaxis_title="Outperformance Probability (%)",
                benchmark_idx=-1,
                fmt="{:.1f}%",
                presentation=presentation,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    render_methodology_note(
        "Portfolio Comparison & Common Random Numbers",
        "All strategies share identical market return and yield-curve realizations path by path. Higher equity allocations improve expected "
        "long-run IRR only by accepting higher annual return volatility, deeper 95th-percentile drawdowns, and wider downside tail dispersion. "
        "Switching Debt Valuation Basis to Full-MTM reveals the duration risk embedded in high-debt benchmarks.",
    )
