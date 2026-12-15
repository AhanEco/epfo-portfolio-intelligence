"""Deterministic & stochastic stress-testing engine for EPFO allocations.

Provides 8 predefined institutional stress scenarios (explicitly tagged as
Historical-Calibrated vs. Hypothetical) with fully editable shock parameters,
impact decomposition (portfolio loss, corpus change, max drawdown, recovery
period, credited-rate impact, liquidity impact), and a multi-allocation heatmap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any
import numpy as np
import pandas as pd

from engine.data_loader import EPFModelInputs


@dataclass
class StressScenarioSpec:
    """Definition of a single adverse stress scenario."""

    key: str
    name: str
    category: str             # "Historical-Calibrated" or "Hypothetical"
    description: str
    assumptions_note: str
    eq_shock_yr1: float       # Year-1 equity return shock (e.g., -0.25 = -25% return)
    eq_shock_yr2: float       # Year-2 equity return shock (for multi-year crashes)
    yield_shock_bps: float    # Sudden parallel shift in 10Y/G-sec yields (bps)
    corp_spread_bps: float    # Additional AAA corporate spread widening / impairment (bps)
    erp_shift: float          # Ongoing ERP reduction over stress window (e.g., -0.02)
    erp_shift_years: int      # Duration of reduced ERP regime
    withdrawal_surge: float   # Multiplier on Year 1-3 withdrawals (e.g., 1.35 = +35%)
    inflation_shock: float    # CPI inflation during stress window (for real impact)
    mtm_bonds: bool = True    # Mark debt to market for economic loss calculation


def get_predefined_stress_scenarios() -> List[StressScenarioSpec]:
    """Return the 8 core institutional stress scenarios."""
    return [
        StressScenarioSpec(
            key="eq_correction",
            name="1. Equity Market Correction",
            category="Historical-Calibrated",
            description="Sharp single-year domestic equity drawdown comparable to CY2011 (−23.8% NIFTY50 TRI).",
            assumptions_note="Year-1 equity return −25%; normal recovery thereafter; sovereign yields unchanged; debt accrual basis.",
            eq_shock_yr1=-0.25,
            eq_shock_yr2=0.08,
            yield_shock_bps=0.0,
            corp_spread_bps=25.0,
            erp_shift=0.0,
            erp_shift_years=0,
            withdrawal_surge=1.0,
            inflation_shock=0.05,
            mtm_bonds=False,
        ),
        StressScenarioSpec(
            key="eq_crash",
            name="2. Severe Equity Market Crash",
            category="Historical-Calibrated",
            description="Systemic global/domestic equity crisis comparable to GFC 2008 (−51% peak-to-trough) with weak Year-2 follow-through.",
            assumptions_note="Year-1 equity return −45%, Year-2 −10%; AAA spreads widen +150 bps; evaluated under Full-MTM economic loss.",
            eq_shock_yr1=-0.45,
            eq_shock_yr2=-0.10,
            yield_shock_bps=-25.0,
            corp_spread_bps=150.0,
            erp_shift=0.0,
            erp_shift_years=0,
            withdrawal_surge=1.10,
            inflation_shock=0.045,
            mtm_bonds=True,
        ),
        StressScenarioSpec(
            key="rate_spike",
            name="3. Sudden Government Bond Yield Spike",
            category="Historical-Calibrated",
            description="Abrupt sovereign rate repricing (+150 bps) comparable to 2013 taper tantrum / 2022 global tightening.",
            assumptions_note="10Y IGB & SDL yields jump +150 bps in Year 1; Full-MTM duration loss D_mod = 7.975 on debt; mild −8% equity pullback.",
            eq_shock_yr1=-0.08,
            eq_shock_yr2=0.09,
            yield_shock_bps=150.0,
            corp_spread_bps=40.0,
            erp_shift=0.0,
            erp_shift_years=0,
            withdrawal_surge=1.0,
            inflation_shock=0.065,
            mtm_bonds=True,
        ),
        StressScenarioSpec(
            key="credit_widening",
            name="4. Corporate Credit Spread Widening",
            category="Historical-Calibrated",
            description="Domestic NBFC/corporate credit freeze comparable to 2018–2019 IL&FS/DHFL episode (AAA spread >175 bps + credit impairment).",
            assumptions_note="Corporate AAA spreads widen +175 bps (Full-MTM impact on 20% corp sleeve) plus −60 bps credit impairment over 2 years; −12% equity.",
            eq_shock_yr1=-0.12,
            eq_shock_yr2=0.07,
            yield_shock_bps=15.0,
            corp_spread_bps=175.0,
            erp_shift=0.0,
            erp_shift_years=0,
            withdrawal_surge=1.05,
            inflation_shock=0.05,
            mtm_bonds=True,
        ),
        StressScenarioSpec(
            key="high_inflation",
            name="5. High Inflation & Real Erosion",
            category="Hypothetical",
            description="Persistent 8.5% CPI inflation forcing higher policy rates (+125 bps) and compressing real purchasing power of member balances.",
            assumptions_note="CPI rises to 8.5% for 3 years; yields rise +125 bps; equities dip −10% in Year 1; evaluated on economic MTM & real basis.",
            eq_shock_yr1=-0.10,
            eq_shock_yr2=0.06,
            yield_shock_bps=125.0,
            corp_spread_bps=60.0,
            erp_shift=-0.01,
            erp_shift_years=3,
            withdrawal_surge=1.15,
            inflation_shock=0.085,
            mtm_bonds=True,
        ),
        StressScenarioSpec(
            key="prolonged_low_return",
            name="6. Prolonged Low-Return Regime (Lost Decade)",
            category="Hypothetical",
            description="Ten-year stagnation with zero equity risk premium (0% ERP) and lower sovereign reinvestment yields (−100 bps).",
            assumptions_note="Equity return equals 10Y yield (0% ERP) for 10 consecutive years (2026–2035); 10Y yield drifts down −100 bps; accrual debt.",
            eq_shock_yr1=0.02,
            eq_shock_yr2=0.04,
            yield_shock_bps=-100.0,
            corp_spread_bps=0.0,
            erp_shift=-0.04,
            erp_shift_years=10,
            withdrawal_surge=1.0,
            inflation_shock=0.04,
            mtm_bonds=False,
        ),
        StressScenarioSpec(
            key="stagflation_dual",
            name="7. Simultaneous Equity & Bond Losses (Stagflation)",
            category="Hypothetical",
            description="Severe emerging-market risk-off shock where equities crash (−30%) simultaneously with a sovereign bond sell-off (+125 bps).",
            assumptions_note="Year-1 equity −30%, Year-2 −5%, simultaneous +125 bps IGB yield spike and +100 bps AAA spread widening under Full-MTM.",
            eq_shock_yr1=-0.30,
            eq_shock_yr2=-0.05,
            yield_shock_bps=125.0,
            corp_spread_bps=100.0,
            erp_shift=-0.01,
            erp_shift_years=3,
            withdrawal_surge=1.15,
            inflation_shock=0.075,
            mtm_bonds=True,
        ),
        StressScenarioSpec(
            key="liquidity_stress",
            name="8. Acute Member Liquidity & Withdrawal Surge",
            category="Hypothetical",
            description="Labor-market shock triggering a 45% surge in member withdrawals & Para 68 advances during an equity downturn (−20%).",
            assumptions_note="Withdrawals surge +45% for 3 years while equity falls −20% in Year 1 and yields rise +50 bps; tests cash-coverage buffer.",
            eq_shock_yr1=-0.20,
            eq_shock_yr2=0.05,
            yield_shock_bps=50.0,
            corp_spread_bps=50.0,
            erp_shift=0.0,
            erp_shift_years=0,
            withdrawal_surge=1.45,
            inflation_shock=0.055,
            mtm_bonds=True,
        ),
    ]


def evaluate_stress_scenario(
    inputs: EPFModelInputs,
    spec: StressScenarioSpec,
    equity_weight: float,
    corp_weight: float = 0.20,
    horizon_years: int = 15,
    base_erp: float = 0.04,
) -> Dict[str, Any]:
    """Run a deterministic 15-year stressed trajectory vs. an unstressed baseline path.

    Returns Year-1 portfolio return/loss, cumulative corpus change vs. baseline at Year 3
    and end of stress horizon, max index drawdown, recovery period (years), credited-rate
    impact (bps vs. baseline), liquidity coverage ratio, and full annual series for plotting.
    """
    T = int(min(horizon_years, len(inputs.projection_years)))
    wE = float(np.clip(equity_weight, 0.0, 1.0))
    wC = float(np.clip(corp_weight, 0.0, 1.0 - wE))
    wG = max(0.0, 1.0 - wE - wC)
    d_mod = inputs.blended_duration

    def _run_path(stressed: bool) -> Dict[str, np.ndarray]:
        R = inputs.opening_total
        ar = inputs.opening_corp_carry
        as_ = inputs.opening_goi_carry
        y10 = inputs.igb_curve_0[1]
        corpus = np.zeros(T + 1)
        corpus[0] = R
        idx = np.ones(T + 1)
        rets = np.zeros(T)
        liq_cov = np.zeros(T)
        net_cash_gap = np.zeros(T)

        for t in range(T):
            B = float(inputs.annual_contribs[t])
            c = float(inputs.annual_wfracs[t])
            if stressed and t < 3:
                c = min(0.95, c * spec.withdrawal_surge)

            # Yield evolution
            y_prev = y10
            y10_next = max(inputs.yield_floor, y10 + inputs.kappa * (inputs.y10_anchor_base - y10))
            dy_g = 0.0
            dy_c = 0.0
            if stressed and t == 0:
                dy_g = spec.yield_shock_bps / 10000.0
                dy_c = (spec.yield_shock_bps + spec.corp_spread_bps) / 10000.0
                y10_next = max(inputs.yield_floor, y10 + dy_g)
            elif stressed and spec.key == "prolonged_low_return" and t < 5:
                y10_next = max(inputs.yield_floor, y10 - 0.002)

            # Equity return
            if not stressed:
                rE = y_prev + base_erp
            else:
                if t == 0:
                    rE = spec.eq_shock_yr1
                elif t == 1:
                    rE = spec.eq_shock_yr2
                else:
                    erp_t = max(0.0, base_erp + (spec.erp_shift if t < spec.erp_shift_years else 0.0))
                    rE = y_prev + erp_t

            # Reinvestment yield & blended carry update
            y_g_new = y_prev + inputs.avg_tenor_offset + inputs.sdl_share * inputs.sdl_spread_lr
            y_c_new = y_prev + inputs.avg_tenor_offset + inputs.corp_spread_lr + (spec.corp_spread_bps / 10000.0 if (stressed and t < 2) else 0.0)
            AK = R * wC
            AL = R * wG
            AJ = R * wE
            kc = AK * (1.0 - inputs.redemption_rate)
            ar = (kc * ar + (AK - kc + B * wC) * y_c_new) / max(1.0, AK + B * wC)
            kg = AL * (1.0 - inputs.redemption_rate)
            as_ = (kg * as_ + (AL - kg + B * wG) * y_g_new) / max(1.0, AL + B * wG)

            # Debt return (accrual vs Full-MTM for Year-1 shock)
            credit_hit = (0.0060 if (stressed and spec.key == "credit_widening" and t < 2) else 0.0)
            if stressed and spec.mtm_bonds and t == 0:
                rG = max(-0.40, as_ - d_mod * dy_g)
                rC = max(-0.40, ar - d_mod * dy_c - credit_hit)
            else:
                rG = as_
                rC = ar - credit_hit

            I = wE * rE + wC * rC + wG * rG
            H = I * (R + 0.5 * B)
            J = c * (R + B + H) / max(0.1, 1.0 + 0.5 * c * I)
            N_inc = I * (R + 0.5 * (B - J))
            R_next = max(1.0, R + B - J + N_inc)

            # Cash liquidity coverage: (Contributions + Cash Coupons) / Withdrawals
            cash_coup = (wC * (ar - credit_hit) + wG * as_) * (R + 0.5 * (B - J))
            liq_cov[t] = (B + cash_coup) / max(1.0, J)
            net_cash_gap[t] = (B + cash_coup - J) / 1e5  # Rs lakh crore

            rets[t] = I
            idx[t + 1] = idx[t] * (1.0 + I)
            corpus[t + 1] = R_next
            R = R_next
            y10 = y10_next

        return {"corpus": corpus, "index": idx, "returns": rets, "liq_cov": liq_cov, "net_cash_gap": net_cash_gap}

    base = _run_path(stressed=False)
    st = _run_path(stressed=True)

    # Max drawdown of stressed chained index
    rm = np.maximum.accumulate(st["index"])
    dd = (rm - st["index"]) / np.maximum(rm, 1e-12)
    max_dd = float(dd.max())

    # Recovery period: years from Year-1 dip until stressed index regains Year-0 (=1.0) or prior peak
    peak_before = 1.0
    trough_idx = int(np.argmax(dd))
    if max_dd <= 1e-6:
        recovery_yrs = 0.0
    else:
        peak_val = float(rm[trough_idx])
        rec_years = None
        for k in range(trough_idx + 1, len(st["index"])):
            if st["index"][k] >= peak_val:
                # Linear interpolation within recovery year
                prev_v = st["index"][k - 1]
                curr_v = st["index"][k]
                frac = (peak_val - prev_v) / max(1e-9, curr_v - prev_v)
                rec_years = (k - 1 - 0) + frac
                break
        recovery_yrs = float(rec_years) if rec_years is not None else float(T)

    yr1_ret = float(st["returns"][0])
    yr1_base_ret = float(base["returns"][0])
    yr1_loss_vs_base = yr1_ret - yr1_base_ret
    corpus_diff_yr3_lcr = float((st["corpus"][min(3, T)] - base["corpus"][min(3, T)]) / 1e5)
    corpus_diff_yr3_pct = float(st["corpus"][min(3, T)] / base["corpus"][min(3, T)] - 1.0)
    corpus_diff_end_lcr = float((st["corpus"][-1] - base["corpus"][-1]) / 1e5)
    min_liq_cov = float(np.min(st["liq_cov"]))
    real_yr1_ret = (1.0 + yr1_ret) / (1.0 + spec.inflation_shock) - 1.0

    # Credited-rate impact: drop in Year-1 available return vs 7.75% floor (and vs baseline)
    credited_impact_bps = (yr1_ret - yr1_base_ret) * 10000.0

    return {
        "spec": spec,
        "equity_weight": wE,
        "years": inputs.projection_years[:T],
        "corpus_years": np.concatenate([[inputs.projection_years[0] - 1], inputs.projection_years[:T]]),
        "yr1_return": yr1_ret,
        "yr1_real_return": real_yr1_ret,
        "yr1_loss_vs_base": yr1_loss_vs_base,
        "corpus_diff_yr3_lcr": corpus_diff_yr3_lcr,
        "corpus_diff_yr3_pct": corpus_diff_yr3_pct,
        "corpus_diff_end_lcr": corpus_diff_end_lcr,
        "max_drawdown": max_dd,
        "recovery_years": recovery_yrs,
        "credited_impact_bps": credited_impact_bps,
        "min_liquidity_coverage": min_liq_cov,
        "base_corpus": base["corpus"],
        "stressed_corpus": st["corpus"],
        "base_index": base["index"],
        "stressed_index": st["index"],
        "base_returns": base["returns"],
        "stressed_returns": st["returns"],
        "stressed_liq_cov": st["liq_cov"],
    }


def build_stress_heatmap(
    inputs: EPFModelInputs,
    scenarios: List[StressScenarioSpec],
    equity_weights: List[float] = (0.11, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40),
    corp_weight: float = 0.20,
    metric: str = "yr1_return",
) -> pd.DataFrame:
    """Evaluate every stress scenario across a ladder of equity allocations for heatmap display."""
    rows = []
    for sp in scenarios:
        row = {"Scenario": sp.name, "Type": sp.category}
        for wE in equity_weights:
            res = evaluate_stress_scenario(inputs, sp, equity_weight=wE, corp_weight=min(corp_weight, 1.0 - wE))
            row[f"{int(round(wE*100))}% Eq"] = res[metric] * 100.0
        rows.append(row)
    return pd.DataFrame(rows).set_index(["Scenario", "Type"])
