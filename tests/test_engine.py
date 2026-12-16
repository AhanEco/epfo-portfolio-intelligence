"""Automated verification tests for EPFO Portfolio Intelligence quantitative engine."""

from __future__ import annotations

import numpy as np
import pytest

from engine.data_loader import load_epf_inputs
from engine.cashflow_model import run_cohort_projection, build_fy26_reconciliation_table
from engine.monte_carlo import SimulationConfig, generate_market_scenarios, simulate_strategy
from engine.portfolio_engine import (
    run_single_allocation_suite,
    run_multi_strategy_comparison,
    run_gradual_transition_suite,
)
from engine.risk_metrics import EqualisationReserveConfig, simulate_equalisation_reserve
from engine.stress_testing import get_predefined_stress_scenarios, evaluate_stress_scenario, build_stress_heatmap
from engine.validation import audit_data_quality, run_econometric_diagnostics, reconcile_baseline_against_workbook


@pytest.fixture(scope="module")
def inputs():
    return load_epf_inputs()


def test_data_loader_authoritative_values(inputs):
    assert pytest.approx(inputs.opening_total, rel=1e-4) == 2060631.34
    assert pytest.approx(inputs.erp_base, abs=1e-6) == 0.04
    assert pytest.approx(inputs.eq_vol_base, rel=1e-4) == 0.183511
    assert pytest.approx(inputs.y10_anchor_base, rel=1e-4) == 0.0704425
    assert len(inputs.projection_years) == 45
    assert inputs.projection_years[0] == 2026 and inputs.projection_years[-1] == 2070
    assert len(inputs.sensitivity_wb) == 218


def test_cohort_exact_workbook_reconciliation(inputs):
    res = run_cohort_projection(inputs)
    wb = inputs.epf_summary_wb
    for col_wb, col_rep in [
        ("Inflow", "Inflow"),
        ("Outflow", "Outflow"),
        ("Net_Flow", "Net_Flow"),
        ("Income", "Income"),
        ("Corpus", "Closing_Corpus"),
    ]:
        max_err = float(np.max(np.abs(res.annual_df[col_rep].values - wb[col_wb].values)))
        assert max_err < 1e-6, f"Cohort mismatch on {col_wb}: {max_err}"

    assert res.first_negative_net_flow_year == 2040
    assert res.coupon_breach_year == 2054
    assert res.peak_corpus_year == 2057
    assert pytest.approx(res.peak_corpus_lakh_cr, abs=0.05) == 176.30
    assert res.max_accounting_residual < 1e-7
    assert not res.has_negative_balance

    fy26 = build_fy26_reconciliation_table(inputs)
    assert len(fy26) == 3


def test_monte_carlo_reconciles_baseline_workbook(inputs):
    rec = reconcile_baseline_against_workbook(inputs, n_paths=10000, seed=20260930)
    assert rec["mae_mean_bps"] < 3.0, f"Mean IRR MAE too large: {rec['mae_mean_bps']} bps"
    assert rec["max_mean_bps"] < 6.0, f"Max Mean IRR diff too large: {rec['max_mean_bps']} bps"
    assert rec["mae_sd_bps"] < 2.0, f"SD MAE too large: {rec['mae_sd_bps']} bps"
    assert rec["total_non_conv"] == 0


def test_crn_paired_identity_and_custom_allocations(inputs):
    cfg = SimulationConfig(n_paths=2000, seed=20260930, horizon_years=45)
    target, bench, _ = run_single_allocation_suite(inputs, cfg, equity_weight=0.20, corp_weight=0.20)
    assert target.non_convergent_irrs == 0
    assert bench.non_convergent_irrs == 0
    assert target.vs_benchmark["identity_error"] < 1e-14
    assert target.mean_irr > bench.mean_irr
    assert target.annualised_vol > bench.annualised_vol

    # Check 0% and 100% boundary allocations run cleanly without error
    for eq in [0.0, 1.0]:
        t_edge, _, _ = run_single_allocation_suite(inputs, cfg, equity_weight=eq, corp_weight=min(0.20, 1.0 - eq))
        assert np.isfinite(t_edge.mean_irr)
        assert abs(t_edge.equity_weight + t_edge.corp_weight + t_edge.goi_weight - 1.0) < 1e-12


def test_multi_strategy_and_gradual_transition(inputs):
    cfg = SimulationConfig(n_paths=1500, seed=20260930, horizon_years=45)
    strats = [
        ("11% Equity (Current)", 0.11, 0.20),
        ("20% Equity", 0.20, 0.20),
        ("30% Equity", 0.30, 0.20),
    ]
    results, df, _ = run_multi_strategy_comparison(inputs, cfg, strats, benchmark_index=0)
    assert len(results) == 3
    assert len(df) == 3

    tr_res, tr_df = run_gradual_transition_suite(inputs, cfg, start_equity=0.11, target_equity=0.20)
    assert len(tr_df) == 4
    assert tr_res["C. 5-Year Phased"].schedule.eq_weights[0] < 0.20
    assert pytest.approx(tr_res["C. 5-Year Phased"].schedule.eq_weights[4], abs=1e-6) == 0.20


def test_equalisation_reserve_reduces_volatility(inputs):
    cfg = SimulationConfig(n_paths=2000, seed=20260930, horizon_years=45)
    sc = generate_market_scenarios(inputs, cfg)
    res = simulate_strategy(inputs, sc, equity_weight=0.20, corp_weight=0.20)
    eq_out = simulate_equalisation_reserve(res.annual_returns, EqualisationReserveConfig())
    assert eq_out["smoothed_vol"] < eq_out["raw_vol"]
    assert eq_out["vol_reduction_pct"] > 0.15
    assert eq_out["smoothed_p_adverse"] < eq_out["raw_p_adverse"]


def test_stress_scenarios_and_heatmap(inputs):
    specs = get_predefined_stress_scenarios()
    assert len(specs) == 8
    out = evaluate_stress_scenario(inputs, specs[1], equity_weight=0.20)
    assert out["yr1_return"] < 0.0
    assert out["max_drawdown"] > 0.0
    hm = build_stress_heatmap(inputs, specs, equity_weights=[0.11, 0.20, 0.35])
    assert hm.shape == (8, 3)


def test_data_audit_and_econometrics(inputs):
    audit = audit_data_quality(inputs)
    assert audit["duplicate_dates"] == 0
    assert max(audit["max_cohort_diffs"].values()) < 1e-6
    econ = run_econometric_diagnostics(inputs)
    assert len(econ["stationarity"]) == 6
    assert len(econ["vasicek_ou"]) == 4
    assert len(econ["model_comparison"]) == 5
    # Verify 2-State MS-t achieves lowest AIC among all 5 models
    mc_df = econ["model_comparison"]
    assert mc_df.loc[mc_df["AIC"].idxmin(), "Model Specification"].startswith("5. 2-State Markov RS Student-t")
    assert econ["arch_lm_p"] < 0.01


def test_revised_aug2026_mst_and_dynamic_rebalancing(inputs):
    # 1. Setting 17 removed from clean sensitivity grid
    assert "17" not in set(inputs.sensitivity_wb_clean["Setting"].unique())
    # 2. Exact August 2026 curve & rolled opening corpus
    assert pytest.approx(inputs.igb_curve_aug26[1], abs=1e-5) == 0.06765
    assert inputs.opening_aug26_total > inputs.opening_total
    # 3. Dynamic Gradual Active Rebalancing slashes turnover vs annual & cuts MDD vs drift
    cfg_dyn = SimulationConfig(n_paths=2000, seed=20260831, start_date_mode="aug26", shock_model="ms_t", rebalance_rule="dynamic_gradual")
    cfg_ann = SimulationConfig(n_paths=2000, seed=20260831, start_date_mode="aug26", shock_model="ms_t", rebalance_rule="annual")
    cfg_none = SimulationConfig(n_paths=2000, seed=20260831, start_date_mode="aug26", shock_model="ms_t", rebalance_rule="none")
    sc = generate_market_scenarios(inputs, cfg_dyn)
    r_dyn = simulate_strategy(inputs, sc, equity_weight=0.20, corp_weight=0.20)
    sc_a = generate_market_scenarios(inputs, cfg_ann)
    r_ann = simulate_strategy(inputs, sc_a, equity_weight=0.20, corp_weight=0.20)
    sc_n = generate_market_scenarios(inputs, cfg_none)
    r_none = simulate_strategy(inputs, sc_n, equity_weight=0.20, corp_weight=0.20)
    assert r_dyn.non_convergent_irrs == 0
    assert r_dyn.mean_turnover < 0.25 * r_ann.mean_turnover  # >75% turnover reduction
    assert r_dyn.mdd_p95 < 0.60 * r_none.mdd_p95            # >40% drawdown reduction vs pure drift


def test_board_pdf_report_generation(inputs):
    from reports.report_generator import generate_board_pdf

    cfg = SimulationConfig(n_paths=1000, seed=20260831, horizon_years=45)
    strats, _, _ = run_multi_strategy_comparison(
        inputs,
        cfg,
        [("11% Equity (Current)", 0.11, 0.20), ("20% Equity", 0.20, 0.20), ("30% Equity", 0.30, 0.20)],
        benchmark_index=0,
    )
    cohort = run_cohort_projection(inputs)
    pdf_bytes = generate_board_pdf(
        inputs=inputs,
        config=cfg,
        strategies=strats,
        benchmark_idx=0,
        cohort=cohort,
        reconciliation_summary={"mae_mean_bps": 1.67},
    )
    assert pdf_bytes[:4] == b"%PDF"
    assert len(pdf_bytes) > 40000

