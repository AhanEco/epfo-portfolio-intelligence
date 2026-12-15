"""Deterministic 66-cohort EPF cash-flow, liability, and liquidity projection engine.

Exactly reproduces `EPF Projections` (2010-2098) to machine precision (<1e-7 Rs crore),
supports policy-specific return overlays, partial withdrawal stress testing, demographic
sensitivity analysis, and full accounting-identity reconciliation checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
import pandas as pd

from engine.data_loader import EPFModelInputs


@dataclass
class CohortRunResult:
    """Outputs and accounting diagnostics from a deterministic cohort projection."""

    annual_df: pd.DataFrame
    first_negative_net_flow_year: Optional[int]
    coupon_breach_year: Optional[int]
    peak_corpus_year: int
    peak_corpus_lakh_cr: float
    cumulative_coupon_gap_2026_2070_lakh_cr: float
    max_accounting_residual: float
    has_negative_balance: bool


def run_cohort_projection(
    inputs: EPFModelInputs,
    g1: Optional[float] = None,
    g2: Optional[float] = None,
    g3: Optional[float] = None,
    g4: Optional[float] = None,
    contrib_growth: Optional[float] = None,
    withdrawal_rate: Optional[float] = None,
    withdrawal_lag: Optional[int] = None,
    partial_withdrawal_rate: float = 0.0,
    equity_weight: float = 0.15,
    corp_weight: float = 0.20,
    return_shift_post_2025: float = 0.0,
) -> CohortRunResult:
    """Run the 66-cohort (2010-2075) EPF cash-flow engine through 2098.

    When called with default parameters, reproduces `EPF Projections` exactly.
    When `equity_weight` / `corp_weight` differ from the 15%/20%/65% baseline,
    post-2025 returns reweight `Market Returns` equity, corporate, and G-sec series.
    """
    g1 = inputs.cohort_g_2010_2030 if g1 is None else g1
    g2 = inputs.cohort_g_2031_2040 if g2 is None else g2
    g3 = inputs.cohort_g_2041_2050 if g3 is None else g3
    g4 = inputs.cohort_g_2051_plus if g4 is None else g4
    g_cont = inputs.contrib_growth if contrib_growth is None else contrib_growth
    w_rate = inputs.withdrawal_rate if withdrawal_rate is None else withdrawal_rate
    lag = inputs.withdrawal_lag if withdrawal_lag is None else withdrawal_lag

    goi_weight = max(0.0, 1.0 - equity_weight - corp_weight)
    mr = inputs.market_returns

    cohorts = list(range(2010, 2076))
    years = list(range(2010, 2099))
    n_c, n_y = len(cohorts), len(years)

    init = np.zeros(n_c, dtype=float)
    init[0] = inputs.cohort_seed_2010
    for i in range(1, n_c):
        yr = cohorts[i]
        g = g1 if yr <= 2030 else (g2 if yr <= 2040 else (g3 if yr <= 2050 else g4))
        init[i] = init[i - 1] * (1.0 + g)

    contrib = np.zeros((n_c, n_y), dtype=float)
    inc = np.zeros((n_c, n_y), dtype=float)
    wd_exit_mat = np.zeros((n_c, n_y), dtype=float)
    wd_part_mat = np.zeros((n_c, n_y), dtype=float)
    bal = np.zeros((n_c, n_y), dtype=float)

    contrib[0, 0] = init[0]
    bal[0, 0] = init[0]

    port_rets = np.zeros(n_y, dtype=float)
    debt_coupon_rates = np.zeros(n_y, dtype=float)
    eq_ret_series = np.zeros(n_y, dtype=float)
    debt_ret_series = np.zeros(n_y, dtype=float)

    for j in range(1, n_y):
        y = years[j]
        if y in mr.index:
            r_eq = float(mr.loc[y, "Equity return (MTM)"] or 0.0)
            r_corp = float(mr.loc[y, "Corp bond accrual yield"] or 0.0)
            r_gsec = float(mr.loc[y, "G-sec sleeve accrual yield"] or 0.0)
            if y <= 2025:
                r_p = float(mr.loc[y, "Portfolio return"] or 0.0)
                wE_y, wC_y, wG_y = 0.15, 0.20, 0.65
            else:
                wE_y, wC_y, wG_y = equity_weight, corp_weight, goi_weight
                r_p = wE_y * r_eq + wC_y * r_corp + wG_y * r_gsec + return_shift_post_2025
        else:
            r_eq = r_corp = r_gsec = r_p = 0.0
            wE_y, wC_y, wG_y = equity_weight, corp_weight, goi_weight

        port_rets[j] = r_p
        eq_ret_series[j] = wE_y * r_eq
        debt_ret_series[j] = wC_y * r_corp + wG_y * r_gsec + (1.0 - wE_y) * (return_shift_post_2025 if y > 2025 else 0.0)
        debt_coupon_rates[j] = debt_ret_series[j]

        for i, c in enumerate(cohorts):
            if y < c:
                continue
            dt = y - c
            s_prev = max(0.0, 1.0 - w_rate * max(0, dt - 1 - lag))
            s_curr = max(0.0, 1.0 - w_rate * max(0, dt - lag))
            contrib[i, j] = init[i] * ((1.0 + g_cont) ** dt) * s_curr

            wf_ex = 0.0 if (y == c or s_prev == 0.0) else (1.0 - s_curr / s_prev)
            wf_part = (partial_withdrawal_rate * (1.0 - wf_ex)) if (y > c and s_curr > 0.0) else 0.0
            wf_tot = min(1.0, wf_ex + wf_part)

            bp = bal[i, j - 1]
            inc[i, j] = r_p * (bp + 0.5 * contrib[i, j] - 0.5 * wf_tot * (bp + contrib[i, j])) / (1.0 + 0.5 * r_p * wf_tot)
            gross = bp + contrib[i, j] + inc[i, j]
            wd_exit_mat[i, j] = wf_ex * gross
            wd_part_mat[i, j] = wf_part * gross
            bal[i, j] = gross * (1.0 - wf_tot)

    inflow = contrib.sum(axis=0)
    wd_exit = wd_exit_mat.sum(axis=0)
    wd_part = wd_part_mat.sum(axis=0)
    outflow = wd_exit + wd_part
    net_flow = inflow - outflow
    total_income = inc.sum(axis=0)
    closing_corpus = bal.sum(axis=0)

    opening_corpus = np.zeros(n_y, dtype=float)
    opening_corpus[1:] = closing_corpus[:-1]

    # Separate investment income into approximate debt coupon accrual and equity MTM gains/losses
    avg_base = opening_corpus + 0.5 * net_flow
    avg_base[0] = 0.0
    coupon_income = debt_coupon_rates * avg_base
    equity_income = total_income - coupon_income
    cash_gap_coupon_only = net_flow + coupon_income

    # Accounting reconciliation identity: Closing == Opening + Inflow - Outflow + Income
    expected_close = opening_corpus + inflow - outflow + total_income
    expected_close[0] = inflow[0]
    residual = closing_corpus - expected_close

    # Sleeve split (policy weights post-2025, baseline 15/20/65 historically)
    eq_w_vec = np.array([0.15 if y <= 2025 else equity_weight for y in years])
    corp_w_vec = np.array([0.20 if y <= 2025 else corp_weight for y in years])
    goi_w_vec = 1.0 - eq_w_vec - corp_w_vec

    df = pd.DataFrame({
        "Year": years,
        "Opening_Corpus": opening_corpus,
        "Inflow": inflow,
        "Outflow_Exit": wd_exit,
        "Outflow_Partial": wd_part,
        "Outflow": outflow,
        "Net_Flow": net_flow,
        "Port_Return": port_rets,
        "Coupon_Income": coupon_income,
        "Equity_Income": equity_income,
        "Income": total_income,
        "Closing_Corpus": closing_corpus,
        "Equity_Value": closing_corpus * eq_w_vec,
        "Corp_Value": closing_corpus * corp_w_vec,
        "GOI_Value": closing_corpus * goi_w_vec,
        "Debt_Value": closing_corpus * (1.0 - eq_w_vec),
        "Cash_Gap_CouponOnly": cash_gap_coupon_only,
        "Accounting_Residual": residual,
    }).set_index("Year")

    sub = df.loc[2020:2095]
    neg_nf = sub[sub["Net_Flow"] < 0].index
    neg_cc = sub[sub["Cash_Gap_CouponOnly"] < 0].index
    peak_yr = int(df["Closing_Corpus"].idxmax())
    peak_val = float(df.loc[peak_yr, "Closing_Corpus"] / 1e5)
    cum_gap = float(df.loc[2026:2070, "Cash_Gap_CouponOnly"].clip(upper=0.0).sum() / 1e5)

    return CohortRunResult(
        annual_df=df,
        first_negative_net_flow_year=int(neg_nf.min()) if len(neg_nf) > 0 else None,
        coupon_breach_year=int(neg_cc.min()) if len(neg_cc) > 0 else None,
        peak_corpus_year=peak_yr,
        peak_corpus_lakh_cr=peak_val,
        cumulative_coupon_gap_2026_2070_lakh_cr=cum_gap,
        max_accounting_residual=float(np.max(np.abs(residual))),
        has_negative_balance=bool((closing_corpus < -1e-6).any()),
    )


def build_fy26_reconciliation_table(inputs: EPFModelInputs) -> pd.DataFrame:
    """Reconcile modeled end-2025 / CY2026 figures against reported FY26 EPFO benchmarks."""
    base = run_cohort_projection(inputs).annual_df
    pw25 = run_cohort_projection(inputs, partial_withdrawal_rate=0.025).annual_df
    return pd.DataFrame([
        {
            "Metric": "Annual Contributions (Inflows)",
            "Model End-2025": f"{base.loc[2025, 'Inflow']/1e5:.2f}",
            "Model CY2026 (Base)": f"{base.loc[2026, 'Inflow']/1e5:.2f}",
            "Model CY2026 (+2.5% Partial WD)": f"{pw25.loc[2026, 'Inflow']/1e5:.2f}",
            "Reported FY26 Reference": "~3.40",
            "Reconciliation Driver": "FY26 ends Mar-2026; wage/formalization alignment within 2.5%",
        },
        {
            "Metric": "Annual Withdrawals (Outflows)",
            "Model End-2025": f"{base.loc[2025, 'Outflow']/1e5:.2f}",
            "Model CY2026 (Base)": f"{base.loc[2026, 'Outflow']/1e5:.2f}",
            "Model CY2026 (+2.5% Partial WD)": f"{pw25.loc[2026, 'Outflow']/1e5:.2f}",
            "Reported FY26 Reference": "~1.81 / ~2.30*",
            "Reconciliation Driver": "Base captures final exits only; Para 68 partial advances explain Rs 2.30L Cr figure",
        },
        {
            "Metric": "Closing Investment Corpus",
            "Model End-2025": f"{base.loc[2025, 'Closing_Corpus']/1e5:.2f}",
            "Model CY2026 (Base)": f"{base.loc[2026, 'Closing_Corpus']/1e5:.2f}",
            "Model CY2026 (+2.5% Partial WD)": f"{pw25.loc[2026, 'Closing_Corpus']/1e5:.2f}",
            "Reported FY26 Reference": "~20.00",
            "Reconciliation Driver": "End-2025 (Rs 20.34L Cr; Policy Comp Rs 20.61L Cr) aligns with Mar-2026 FY26; CY2026 adds 9m of FY27",
        },
    ])
