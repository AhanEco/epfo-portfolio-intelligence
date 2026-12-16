"""EPFO | PORTFOLIO INTELLIGENCE — Institutional Investment Strategy & Risk Simulation Platform.

Main Streamlit application entrypoint. Coordinates cached authoritative data loading,
baseline validation, bespoke white-and-crimson institutional layout, all 8 modules,
and on-demand Board PDF export.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import streamlit as st

from engine.data_loader import load_epf_inputs, EPFModelInputs
from engine.cashflow_model import run_cohort_projection
from engine.monte_carlo import SimulationConfig
from engine.portfolio_engine import run_single_allocation_suite, run_multi_strategy_comparison
from engine.validation import audit_data_quality, run_econometric_diagnostics, reconcile_baseline_against_workbook
from components.layout import inject_custom_css, render_sidebar, render_topbar, NAV_ITEMS
from reports.report_generator import generate_board_pdf

from views.executive_overview import render_executive_overview
from views.allocation_simulator import render_allocation_simulator
from views.portfolio_comparison import render_portfolio_comparison
from views.projections import render_long_term_projections
from views.risk_analytics import render_risk_analytics
from views.member_sustainability import render_member_sustainability
from views.equalisation_reserve import render_equalisation_reserve
from views.methodology import render_methodology

st.set_page_config(
    page_title="EPFO | Portfolio Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_inputs() -> EPFModelInputs:
    return load_epf_inputs()


@st.cache_data(show_spinner=False)
def get_baseline_bundle(_inputs: EPFModelInputs):
    """Pre-compute revised Aug-2026 10,000-path MS-t & Dynamic Gradual suite (11% BM & 20% Ref)."""
    cfg = SimulationConfig(
        n_paths=10000,
        seed=_inputs.seed_default,
        horizon_years=45,
        erp=_inputs.erp_base,
        eq_vol=_inputs.eq_vol_base,
        dy_vol=_inputs.dy_vol_base,
        y10_anchor=_inputs.y10_anchor_base,
        kappa=_inputs.kappa,
        rho_eq_y=_inputs.rho_eq_y,
        start_date_mode="aug26",
        shock_model="ms_t",
        rebalance_rule="dynamic_gradual",
        rebalance_threshold=0.015,
    )
    alt_20, bench_11, _ = run_single_allocation_suite(
        _inputs, cfg, equity_weight=0.20, corp_weight=0.20, label="20% Equity / 80% Debt"
    )
    cohort_base = run_cohort_projection(_inputs)
    return bench_11, alt_20, cohort_base, cfg


@st.cache_data(show_spinner=False)
def get_validation_bundle(_inputs: EPFModelInputs):
    """Compute data-quality audit, Aug-2026 econometric tests (5-model MLE), and legacy workbook reconciliation."""
    audit = audit_data_quality(_inputs)
    econ = run_econometric_diagnostics(_inputs)
    rec = reconcile_baseline_against_workbook(_inputs, n_paths=10000, seed=_inputs.legacy_seed)
    return audit, econ, rec


def _build_board_pdf_bytes(inputs: EPFModelInputs, cohort_base, rec) -> bytes:
    """Compile the Board-ready PDF from active session comparison or default 6-strategy suite."""
    if "cmp_results" in st.session_state and "cmp_cfg" in st.session_state:
        strats = st.session_state["cmp_results"]
        cfg = st.session_state["cmp_cfg"]
        bm_idx = st.session_state.get("cmp_bm_idx", 0)
    else:
        cfg = st.session_state.get(
            "active_sim_config",
            SimulationConfig(
                n_paths=10000,
                seed=inputs.seed_default,
                horizon_years=45,
                erp=inputs.erp_base,
                eq_vol=inputs.eq_vol_base,
                dy_vol=inputs.dy_vol_base,
                y10_anchor=inputs.y10_anchor_base,
                rho_eq_y=inputs.rho_eq_y,
            ),
        )
        default_mix = [
            ("11% Equity (Current)", 0.11, 0.20),
            ("15% Equity", 0.15, 0.20),
            ("20% Equity", 0.20, 0.20),
            ("25% Equity", 0.25, 0.20),
            ("30% Equity", 0.30, 0.20),
            ("35% Equity", 0.35, 0.20),
        ]
        strats, _, _ = run_multi_strategy_comparison(inputs, cfg, default_mix, benchmark_index=0)
        bm_idx = 0

    return generate_board_pdf(
        inputs=inputs,
        config=cfg,
        strategies=strats,
        benchmark_idx=bm_idx,
        cohort=cohort_base,
        reconciliation_summary=rec,
    )


def main() -> None:
    inject_custom_css()
    inputs = get_inputs()
    active_page, presentation = render_sidebar()

    if presentation:
        st.markdown('<div class="epfo-presentation">', unsafe_allow_html=True)

    with st.spinner("Initialising revised Aug-2026 MS-t & Dynamic Rebalancing engine..."):
        bench_11, alt_20, cohort_base, base_cfg = get_baseline_bundle(inputs)

    # Determine topbar status context
    active_cfg: SimulationConfig = st.session_state.get("active_sim_config", base_cfg)
    active_res = st.session_state.get("active_sim_result", None)
    active_scen_label = (
        f"{active_res.equity_weight*100:.0f}% Eq / {(1-active_res.equity_weight)*100:.0f}% Debt ({active_cfg.horizon_years}Y)"
        if active_res is not None
        else "11% BM vs 20% Eq · Aug 2026–2070"
    )

    def _trigger_pdf():
        _, _, rec = get_validation_bundle(inputs)
        st.session_state["board_pdf_bytes"] = _build_board_pdf_bytes(inputs, cohort_base, rec)

    render_topbar(
        model_version=inputs.model_version,
        active_scenario=active_scen_label,
        is_baseline_method=active_cfg.is_baseline_methodology,
        sim_status="Aug-2026 MS-t Active",
        pdf_bytes=st.session_state.get("board_pdf_bytes"),
        on_generate_pdf=_trigger_pdf,
    )

    # Route cleanly across all 8 modules
    if active_page == NAV_ITEMS[0]:
        render_executive_overview(inputs, bench_11, alt_20, cohort_base, presentation=presentation)
    elif active_page == NAV_ITEMS[1]:
        render_allocation_simulator(inputs, presentation=presentation)
    elif active_page == NAV_ITEMS[2]:
        render_portfolio_comparison(inputs, presentation=presentation)
    elif active_page == NAV_ITEMS[3]:
        render_long_term_projections(inputs, presentation=presentation)
    elif active_page == NAV_ITEMS[4]:
        render_risk_analytics(inputs, presentation=presentation)
    elif active_page == NAV_ITEMS[5]:
        render_member_sustainability(inputs, presentation=presentation)
    elif active_page == NAV_ITEMS[6]:
        render_equalisation_reserve(inputs, presentation=presentation)
    elif active_page == NAV_ITEMS[7]:
        with st.spinner("Running econometric & data-validation audit..."):
            audit, econ, rec = get_validation_bundle(inputs)
        render_methodology(inputs, audit, econ, rec, presentation=presentation)

    if presentation:
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
