"""Unified institutional portfolio orchestrator for EPFO Portfolio Intelligence.

Bridges `data_loader`, `cashflow_model`, `monte_carlo`, `rebalancing`, `risk_metrics`,
`stress_testing`, and `validation` into clean, reproducible high-level workflows.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd

from engine.data_loader import EPFModelInputs, load_epf_inputs
from engine.monte_carlo import (
    SimulationConfig,
    CommonMarketScenarios,
    StrategySimResult,
    generate_market_scenarios,
    simulate_strategy,
)
from engine.rebalancing import build_transition_schedule, RebalanceRule
from engine.risk_metrics import EqualisationReserveConfig, simulate_equalisation_reserve
from engine.cashflow_model import run_cohort_projection, CohortRunResult


def run_single_allocation_suite(
    inputs: EPFModelInputs,
    config: SimulationConfig,
    equity_weight: float,
    corp_weight: float = 0.20,
    benchmark_equity: float = 0.11,
    benchmark_corp: float = 0.20,
    label: str = "",
) -> Tuple[StrategySimResult, StrategySimResult, CommonMarketScenarios]:
    """Run a target allocation alongside the current benchmark using Common Random Numbers."""
    scenarios = generate_market_scenarios(inputs, config)
    bench = simulate_strategy(
        inputs,
        scenarios,
        equity_weight=benchmark_equity,
        corp_weight=min(benchmark_corp, 1.0 - benchmark_equity),
        label=f"Benchmark ({benchmark_equity*100:.0f}% Eq)",
    )
    target = simulate_strategy(
        inputs,
        scenarios,
        equity_weight=equity_weight,
        corp_weight=min(corp_weight, 1.0 - equity_weight),
        label=label or f"{equity_weight*100:.0f}% Equity / {(1.0-equity_weight)*100:.0f}% Debt",
        benchmark_irr=bench.irr,
    )
    return target, bench, scenarios


def run_multi_strategy_comparison(
    inputs: EPFModelInputs,
    config: SimulationConfig,
    strategies: List[Tuple[str, float, float]],  # (label, eq_weight, corp_weight)
    benchmark_index: int = 0,
) -> Tuple[List[StrategySimResult], pd.DataFrame, CommonMarketScenarios]:
    """Simulate up to 6 strategies simultaneously with Common Random Numbers."""
    scenarios = generate_market_scenarios(inputs, config)
    raw_results = [
        simulate_strategy(inputs, scenarios, equity_weight=wE, corp_weight=min(wC, 1.0 - wE), label=lbl)
        for lbl, wE, wC in strategies
    ]
    bench_idx = max(0, min(benchmark_index, len(raw_results) - 1))
    bench_irr = raw_results[bench_idx].irr

    # Attach paired comparison vs. chosen benchmark (exact CRN)
    final_results = []
    rows = []
    for i, (lbl, wE, wC) in enumerate(strategies):
        r = simulate_strategy(
            inputs,
            scenarios,
            equity_weight=wE,
            corp_weight=min(wC, 1.0 - wE),
            label=lbl,
            benchmark_irr=None if i == bench_idx else bench_irr,
        )
        final_results.append(r)
        is_bm = i == bench_idx
        rows.append({
            "Strategy": f"{lbl} [Benchmark]" if is_bm else lbl,
            "Equity (%)": round(r.equity_weight * 100, 1),
            "Corp Bond (%)": round(r.corp_weight * 100, 1),
            "G-Sec / SDL (%)": round(r.goi_weight * 100, 1),
            "Expected IRR (%)": round(r.mean_irr * 100, 2),
            "Ann. Volatility (%)": round(r.annualised_vol * 100, 2),
            "Median Terminal (L Cr)": round(r.terminal_corpus_median_lcr, 2),
            "5th Pct IRR (%)": round(r.p05_irr * 100, 2),
            "95th Pct MDD (%)": round(r.mdd_p95 * 100, 2),
            "P(Beat Benchmark)": "Benchmark" if is_bm else f"{r.vs_benchmark['p_ahead']*100:.1f}%",
            "Mean Gain vs BM (bps)": "0.0" if is_bm else f"{r.vs_benchmark['mean_delta']*10000:+.1f}",
            "Liquidity Shortfall Prob": f"{r.prob_coupon_shortfall_pre_2050*100:.1f}%",
            "Credited-Rate Vol (%)": round(r.credited_rate_vol * 100, 2),
            "Avg Turnover (%/yr)": round(r.mean_turnover * 100, 2),
        })
    return final_results, pd.DataFrame(rows), scenarios


def run_gradual_transition_suite(
    inputs: EPFModelInputs,
    config: SimulationConfig,
    start_equity: float = 0.11,
    target_equity: float = 0.20,
    target_corp: float = 0.20,
    custom_transition_years: int = 5,
    annual_step_cap: Optional[float] = None,
    rebalance_rule: RebalanceRule = "dynamic_gradual",
    rebalance_threshold: float = 0.015,
) -> Tuple[Dict[str, StrategySimResult], pd.DataFrame]:
    """Compare Immediate, 3-Year, 5-Year, 10-Year, and Custom phased equity transitions vs. 11% status quo."""
    scenarios = generate_market_scenarios(inputs, config)
    T = scenarios.r_eq.shape[1]

    bench = simulate_strategy(inputs, scenarios, equity_weight=start_equity, corp_weight=target_corp, label=f"Status Quo ({start_equity*100:.0f}%)")

    specs = [
        ("A. Immediate (Year 1)", 1, None),
        ("B. 3-Year Phased", 3, None),
        ("C. 5-Year Phased", 5, None),
        ("D. 10-Year Phased", 10, None),
    ]
    if custom_transition_years not in (1, 3, 5, 10) or (annual_step_cap is not None and annual_step_cap > 0):
        specs.append((f"Custom ({custom_transition_years}Y Phased)", custom_transition_years, annual_step_cap))

    results: Dict[str, StrategySimResult] = {"Status Quo": bench}
    rows = []
    for lbl, ny, cap in specs:
        sched = build_transition_schedule(
            horizon_years=T,
            start_equity=start_equity,
            target_equity=target_equity,
            target_corp=target_corp,
            transition_years=ny,
            rebalance_rule=rebalance_rule,
            rebalance_threshold=rebalance_threshold,
            annual_step_cap=cap,
            label=lbl,
        )
        res = simulate_strategy(
            inputs,
            scenarios,
            equity_weight=target_equity,
            corp_weight=target_corp,
            label=lbl,
            schedule=sched,
            benchmark_irr=bench.irr,
        )
        results[lbl] = res
        # Early-transition 5-year drawdown metric (years 1..5)
        early_mdd = float(np.percentile(np.max(1.0 - np.cumprod(1.0 + res.annual_returns[:, : min(5, T)], axis=1) / np.maximum.accumulate(np.cumprod(1.0 + res.annual_returns[:, : min(5, T)], axis=1), axis=1), axis=1), 95))
        rows.append({
            "Transition Path": lbl,
            "Year 1 Eq (%)": round(sched.eq_weights[0] * 100, 1),
            "Year 3 Eq (%)": round(sched.eq_weights[min(2, T - 1)] * 100, 1),
            "Year 5 Eq (%)": round(sched.eq_weights[min(4, T - 1)] * 100, 1),
            "Target Eq (%)": round(target_equity * 100, 1),
            "Mean IRR (%)": round(res.mean_irr * 100, 2),
            "Ann. Vol (%)": round(res.annualised_vol * 100, 2),
            "5-Yr Early MDD95 (%)": round(early_mdd * 100, 2),
            "Full-Horizon MDD95 (%)": round(res.mdd_p95 * 100, 2),
            "P(Beat Status Quo)": f"{res.vs_benchmark['p_ahead']*100:.1f}%",
            "Mean Gain vs SQ (bps)": f"{res.vs_benchmark['mean_delta']*10000:+.1f}",
            "Avg Annual Turnover (%)": round(res.mean_turnover * 100, 2),
        })
    return results, pd.DataFrame(rows)
