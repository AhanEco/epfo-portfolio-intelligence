"""Vectorized 10,000+ path Monte Carlo portfolio simulation engine with Common Random Numbers.

Preserves the authoritative EPFO baseline methodology:
  - 4-factor correlated Ornstein-Uhlenbeck (Vasicek) yields (10Y IGB, Equity, SDL, AAA Corp)
  - Exact Policy Comparison blended-carry debt accrual (3% annual redemption rate)
  - Simultaneous mid-year cash-flow and withdrawal algebra
  - Equity return floored at -95%; yields floored at 2.0%
  - Discrete end-of-year money-weighted IRR (reconciles to 1.67 bps MAE across 218 cells)

Explicitly labels and supports methodological extensions:
  - Fat-tailed Student-t and GARCH(1,1)-t volatility-clustered innovations
  - Full Mark-to-Market (MTM) debt pricing using blended modified duration (D_mod = 7.975)
  - Mid-year XIRR discounting convention
  - Gradual equity transition schedules and tolerance-band (+/- threshold) rebalancing
  - Extra partial withdrawals, credit impairment haircuts, and real (inflation-adjusted) metrics
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Any
import numpy as np

from engine.data_loader import EPFModelInputs
from engine.rebalancing import TransitionSchedule, build_transition_schedule, apply_rebalancing_step, RebalanceRule
from engine.risk_metrics import (
    solve_irr_robust,
    compute_chained_mdd,
    compute_corpus_mdd,
    compute_var_cvar,
    compute_paired_comparison,
    EqualisationReserveConfig,
    simulate_equalisation_reserve,
)

ShockModel = Literal["normal", "student_t", "garch_t"]
DebtBasis = Literal["accrual", "full_mtm"]


@dataclass
class SimulationConfig:
    """Complete reproducible configuration for a Monte Carlo run."""

    n_paths: int = 10000
    seed: int = 20260930
    horizon_years: int = 45              # 25 => 2026-2050; 45 => 2026-2070
    initial_corpus_cr: Optional[float] = None  # Defaults to workbook Rs 20.606L Cr

    # Market model assumptions (defaults match validated workbook Base setting)
    erp: float = 0.04
    eq_vol: float = 0.183511
    dy_vol: float = 0.00742528
    y10_anchor: float = 0.0704425
    kappa: float = 0.15
    rho_eq_y: float = 0.306963
    sdl_spread: float = 0.005
    corp_spread: float = 0.006
    credit_loss_bps: float = 0.0
    inflation_rate: float = 0.045        # Illustrative CPI assumption for real-return reporting

    # Cash-flow adjustments
    contrib_multiplier: float = 1.0
    withdrawal_multiplier: float = 1.0
    extra_partial_wd: float = 0.0        # Added annual partial withdrawal fraction of corpus
    lost_decade_years: int = 0           # Optional initial years with 0% ERP

    # Methodology toggles (Baseline vs Proposed Extensions)
    shock_model: ShockModel = "normal"   # "normal" = Validated Baseline
    t_df: float = 5.0
    debt_basis: DebtBasis = "accrual"    # "accrual" = Validated Baseline
    midyear_irr: bool = False            # False = Validated Baseline (matches workbook EOY IRR)
    rebalance_rule: RebalanceRule = "annual"
    rebalance_threshold: float = 0.025
    equalisation_config: Optional[EqualisationReserveConfig] = None

    @property
    def is_baseline_methodology(self) -> bool:
        return (
            self.shock_model == "normal"
            and self.debt_basis == "accrual"
            and not self.midyear_irr
            and self.rebalance_rule == "annual"
            and self.credit_loss_bps == 0.0
            and self.extra_partial_wd == 0.0
            and self.lost_decade_years == 0
        )


@dataclass
class CommonMarketScenarios:
    """Pre-generated common-random-number market paths shared across allocations."""

    config: SimulationConfig
    years: np.ndarray            # (T,) e.g. 2026..2070
    y_igb: np.ndarray            # (N, T+1)
    y_sdl: np.ndarray            # (N, T+1)
    y_aaa: np.ndarray            # (N, T+1)
    r_eq: np.ndarray             # (N, T)
    y_gsec_new: np.ndarray       # (N, T)
    y_corp_new: np.ndarray       # (N, T)
    dy_gsec: np.ndarray          # (N, T)
    dy_corp: np.ndarray          # (N, T)


@dataclass
class StrategySimResult:
    """Comprehensive simulation output for a single portfolio allocation or transition strategy."""

    label: str
    equity_weight: float
    corp_weight: float
    goi_weight: float
    schedule: TransitionSchedule
    years: np.ndarray                # (T,)
    corpus_years: np.ndarray         # (T+1,) starting at 2025

    # Path-level arrays
    irr: np.ndarray                  # (N,)
    annual_returns: np.ndarray       # (N, T)
    corpus_paths: np.ndarray         # (N, T+1) Rs crore
    net_flows: np.ndarray            # (N, T) Contributions - Withdrawals
    withdrawals: np.ndarray          # (N, T)
    coupon_income: np.ndarray        # (N, T)
    equity_income: np.ndarray        # (N, T)
    mdd_index: np.ndarray            # (N,) Chained annual index MDD
    mdd_corpus: np.ndarray           # (N,) Raw corpus MDD
    turnover: np.ndarray             # (N, T)

    # Scalar summary metrics
    mean_irr: float
    median_irr: float
    sd_irr: float
    p05_irr: float
    p25_irr: float
    p75_irr: float
    p95_irr: float
    mean_annual_return: float
    real_mean_irr: float             # Fisher real IRR using config.inflation_rate (labeled illustrative)
    annualised_vol: float
    var_05_annual: float
    cvar_05_annual: float
    prob_negative_annual: float
    prob_irr_gt_775: float
    prob_irr_gt_800: float
    prob_irr_gt_825: float
    mdd_median: float
    mdd_p95: float
    mdd_p99: float
    mdd_worst: float
    mdd_corpus_p95: float
    terminal_corpus_median_lcr: float
    terminal_corpus_p05_lcr: float
    terminal_corpus_p25_lcr: float
    terminal_corpus_p75_lcr: float
    terminal_corpus_p95_lcr: float
    prob_coupon_shortfall_any_year: float
    prob_coupon_shortfall_pre_2050: float
    prob_corpus_depletion: float
    credited_rate_vol: float
    mean_turnover: float

    # Convergence / data integrity tracking
    brent_fallbacks: int
    non_convergent_irrs: int
    depleted_paths: int

    # Optional benchmark paired comparison & Equalisation Reserve results
    vs_benchmark: Dict[str, float] = field(default_factory=dict)
    equalisation: Optional[Dict[str, Any]] = None


def generate_market_scenarios(inputs: EPFModelInputs, config: SimulationConfig) -> CommonMarketScenarios:
    """Generate correlated market paths once so all compared portfolios share Common Random Numbers."""
    N = int(config.n_paths)
    T = int(min(config.horizon_years, len(inputs.projection_years)))
    rng = np.random.default_rng(int(config.seed))

    if config.shock_model == "normal":
        Z = rng.standard_normal((N, T, 4))
    else:
        df = max(2.5, float(config.t_df))
        Z = rng.standard_t(df, size=(N, T, 4)) * np.sqrt((df - 2.0) / df)

    z_y = Z[:, :, 0]
    rho_ey = float(np.clip(config.rho_eq_y, -0.99, 0.99))
    z_eq = rho_ey * z_y + np.sqrt(max(0.0, 1.0 - rho_ey ** 2)) * Z[:, :, 1]
    z_sdl = inputs.rho_sdl * z_y + np.sqrt(max(0.0, 1.0 - inputs.rho_sdl ** 2)) * Z[:, :, 2]
    z_corp = inputs.rho_corp * z_y + np.sqrt(max(0.0, 1.0 - inputs.rho_corp ** 2)) * Z[:, :, 3]

    if config.shock_model == "garch_t":
        # Annualized GARCH(1,1) volatility persistence calibrated from monthly NIFTY50 GARCH(1,1)-t
        h = np.ones((N, T), dtype=float)
        z_g = np.zeros((N, T), dtype=float)
        for t in range(T):
            if t > 0:
                h[:, t] = 0.14 + 0.14 * (z_g[:, t - 1] ** 2) + 0.72 * h[:, t - 1]
            z_g[:, t] = np.sqrt(h[:, t]) * z_eq[:, t]
        std_g = float(np.std(z_g))
        if std_g > 1e-9:
            z_eq = z_g / std_g

    igb10_0 = inputs.igb_curve_0[1]
    sdl10_0 = inputs.sdl_curve_0[1]
    aaa10_0 = inputs.aaa_curve_0[1]

    y_igb = np.zeros((N, T + 1), dtype=float)
    y_sdl = np.zeros((N, T + 1), dtype=float)
    y_aaa = np.zeros((N, T + 1), dtype=float)
    y_igb[:, 0] = igb10_0
    y_sdl[:, 0] = sdl10_0
    y_aaa[:, 0] = aaa10_0

    for t in range(1, T + 1):
        y_igb[:, t] = np.maximum(
            inputs.yield_floor,
            y_igb[:, t - 1] + config.kappa * (config.y10_anchor - y_igb[:, t - 1]) + config.dy_vol * z_y[:, t - 1],
        )
        y_sdl[:, t] = np.maximum(
            inputs.yield_floor,
            y_sdl[:, t - 1]
            + config.kappa * ((config.y10_anchor + config.sdl_spread) - y_sdl[:, t - 1])
            + config.dy_vol * z_sdl[:, t - 1],
        )
        y_aaa[:, t] = np.maximum(
            inputs.yield_floor,
            y_aaa[:, t - 1]
            + config.kappa * ((config.y10_anchor + config.corp_spread) - y_aaa[:, t - 1])
            + config.dy_vol * z_corp[:, t - 1],
        )

    erp_vec = np.full(T, config.erp, dtype=float)
    if config.lost_decade_years > 0:
        erp_vec[: min(T, config.lost_decade_years)] = 0.0

    r_eq = np.maximum(-0.95, y_igb[:, :-1] + erp_vec[None, :] + config.eq_vol * z_eq)

    off = inputs.avg_tenor_offset
    y_gsec_new = (1.0 - inputs.sdl_share) * (y_igb[:, :-1] + off) + inputs.sdl_share * (y_sdl[:, :-1] + off)
    y_corp_new = y_aaa[:, :-1] + off
    y_corp_new[:, 0] = inputs.dec2025_blended_aaa

    dy_gsec = (1.0 - inputs.sdl_share) * np.diff(y_igb, axis=1) + inputs.sdl_share * np.diff(y_sdl, axis=1)
    dy_corp = np.diff(y_aaa, axis=1)

    return CommonMarketScenarios(
        config=config,
        years=inputs.projection_years[:T].copy(),
        y_igb=y_igb,
        y_sdl=y_sdl,
        y_aaa=y_aaa,
        r_eq=r_eq,
        y_gsec_new=y_gsec_new,
        y_corp_new=y_corp_new,
        dy_gsec=dy_gsec,
        dy_corp=dy_corp,
    )


def simulate_strategy(
    inputs: EPFModelInputs,
    scenarios: CommonMarketScenarios,
    equity_weight: float,
    corp_weight: float = 0.20,
    label: str = "",
    schedule: Optional[TransitionSchedule] = None,
    benchmark_irr: Optional[np.ndarray] = None,
) -> StrategySimResult:
    """Run one allocation or phased-transition strategy across the shared market scenarios."""
    cfg = scenarios.config
    N, T = scenarios.r_eq.shape

    wE_target = float(np.clip(equity_weight, 0.0, 1.0))
    wC_target = float(np.clip(corp_weight, 0.0, 1.0 - wE_target))
    wG_target = max(0.0, 1.0 - wE_target - wC_target)

    if schedule is None:
        schedule = build_transition_schedule(
            horizon_years=T,
            start_equity=wE_target,
            target_equity=wE_target,
            target_corp=wC_target,
            transition_years=1,
            rebalance_rule=cfg.rebalance_rule,
            rebalance_threshold=cfg.rebalance_threshold,
            label=label or f"{wE_target*100:.0f}% Equity / {(1-wE_target)*100:.0f}% Debt",
        )

    # Opening corpus scaling (supports custom initial corpus while preserving sleeve shares)
    scale = 1.0 if cfg.initial_corpus_cr is None else (cfg.initial_corpus_cr / inputs.opening_total)
    tot0 = inputs.opening_total * scale
    O = np.full(N, inputs.opening_equity * scale, dtype=float)
    P = np.full(N, inputs.opening_corp * scale, dtype=float)
    Q = np.full(N, inputs.opening_goi * scale, dtype=float)
    R_prev = np.full(N, tot0, dtype=float)

    ar = np.full(N, inputs.opening_corp_carry, dtype=float)
    as_ = np.full(N, inputs.opening_goi_carry, dtype=float)

    contribs = inputs.annual_contribs[:T] * cfg.contrib_multiplier
    wfracs = np.clip(inputs.annual_wfracs[:T] * cfg.withdrawal_multiplier + cfg.extra_partial_wd, 0.0, 0.99)

    net_flows = np.zeros((N, T), dtype=float)
    withdrawals = np.zeros((N, T), dtype=float)
    annual_rets = np.zeros((N, T), dtype=float)
    coupon_inc = np.zeros((N, T), dtype=float)
    equity_inc = np.zeros((N, T), dtype=float)
    corpus_paths = np.zeros((N, T + 1), dtype=float)
    corpus_paths[:, 0] = tot0
    turnover = np.zeros((N, T), dtype=float)
    depleted = np.zeros(N, dtype=bool)
    coupon_shortfall = np.zeros((N, T), dtype=bool)

    redemp = inputs.redemption_rate
    d_mod = inputs.blended_duration
    mtm = cfg.debt_basis == "full_mtm"
    cred_drag = cfg.credit_loss_bps / 10000.0

    for t in range(T):
        wE = float(schedule.eq_weights[t])
        wC = float(schedule.corp_weights[t])
        wG = float(schedule.goi_weights[t])
        B = float(contribs[t])
        c = float(wfracs[t])

        # Rebalancing / transition step at start of year
        rule_t = "annual" if (schedule.transition_years > 1 and t < schedule.transition_years) else schedule.rebalance_rule
        AJ, AK, AL, turn_t = apply_rebalancing_step(O, P, Q, wE, wC, wG, rule=rule_t, threshold=schedule.rebalance_threshold)
        turnover[:, t] = turn_t

        # Blended carry yield update (exact Policy Comparison AR / AS rule)
        Et = scenarios.y_corp_new[:, t]
        Ft = scenarios.y_gsec_new[:, t]
        kc = np.minimum(AK, P) * (1.0 - redemp)
        dc = AK + B * wC
        ar = np.where(dc <= 1e-9, Et, (kc * ar + (AK - kc + B * wC) * Et) / np.where(dc <= 1e-9, 1.0, dc))

        kg = np.minimum(AL, Q) * (1.0 - redemp)
        dg = AL + B * wG
        as_ = np.where(dg <= 1e-9, Ft, (kg * as_ + (AL - kg + B * wG) * Ft) / np.where(dg <= 1e-9, 1.0, dg))

        rE = scenarios.r_eq[:, t]
        if mtm:
            rC = np.maximum(-0.50, ar - d_mod * scenarios.dy_corp[:, t] - cred_drag)
            rG = np.maximum(-0.50, as_ - d_mod * scenarios.dy_gsec[:, t])
        else:
            rC = ar - cred_drag
            rG = as_

        R_safe = np.maximum(R_prev, 1.0)
        wE_eff = AJ / R_safe
        wC_eff = AK / R_safe
        wG_eff = AL / R_safe

        H = rE * AJ + rC * AK + rG * AL + 0.5 * B * (rE * wE + rC * wC + rG * wG)
        I = rE * wE_eff + rC * wC_eff + rG * wG_eff
        J = c * (R_prev + B + H) / np.maximum(0.1, 1.0 + 0.5 * c * I)

        K = rE * (AJ + 0.5 * B * wE - 0.5 * J * wE_eff)
        L = rC * (AK + 0.5 * B * wC - 0.5 * J * wC_eff)
        M = rG * (AL + 0.5 * B * wG - 0.5 * J * wG_eff)
        N_inc = K + L + M

        # Cash-coupon approximation (accrual carry income regardless of MTM bond price swings)
        cash_coup = (ar - cred_drag) * (AK + 0.5 * B * wC - 0.5 * J * wC_eff) + as_ * (AL + 0.5 * B * wG - 0.5 * J * wG_eff)
        coupon_inc[:, t] = cash_coup
        equity_inc[:, t] = K
        coupon_shortfall[:, t] = (B + cash_coup) < J

        O = AJ + B * wE + K - J * wE_eff
        P = AK + B * wC + L - J * wC_eff
        Q = AL + B * wG + M - J * wG_eff
        R_curr = O + P + Q
        depleted |= R_curr <= 0.0
        R_curr = np.maximum(R_curr, 1.0)
        # Keep sleeves non-negative on hypothetical depleted paths
        O = np.maximum(O, 0.0)
        P = np.maximum(P, 0.0)
        Q = np.maximum(Q, 0.0)

        net_flows[:, t] = B - J
        withdrawals[:, t] = J
        denom = R_prev + 0.5 * (B - J)
        annual_rets[:, t] = np.where(denom > 1.0, N_inc / denom, I)
        corpus_paths[:, t + 1] = R_curr
        R_prev = R_curr

    irr, fb_cnt, bad_cnt = solve_irr_robust(tot0, net_flows, corpus_paths[:, -1], midyear=cfg.midyear_irr)
    mdd_idx = compute_chained_mdd(annual_rets)
    mdd_corp = compute_corpus_mdd(corpus_paths)

    valid_irr = irr[np.isfinite(irr)]
    mean_irr = float(np.mean(valid_irr)) if len(valid_irr) else float("nan")
    var05, cvar05 = compute_var_cvar(annual_rets.ravel(), alpha=0.05)

    # Pre-2050 liquidity shortfall check
    pre_2050_mask = scenarios.years <= 2050
    p_short_any = float(coupon_shortfall.any(axis=1).mean())
    p_short_pre50 = float(coupon_shortfall[:, pre_2050_mask].any(axis=1).mean()) if pre_2050_mask.any() else 0.0

    eq_res = None
    cred_vol = float(np.mean(np.std(annual_rets, axis=1, ddof=1)))
    if cfg.equalisation_config is not None:
        eq_res = simulate_equalisation_reserve(annual_rets, cfg.equalisation_config)
        cred_vol = eq_res["smoothed_vol"]

    vs_bench = compute_paired_comparison(irr, benchmark_irr) if benchmark_irr is not None else {}

    term_lcr = corpus_paths[:, -1] / 1e5
    real_mean_irr = ((1.0 + mean_irr) / (1.0 + cfg.inflation_rate) - 1.0) if np.isfinite(mean_irr) else float("nan")

    return StrategySimResult(
        label=label or schedule.label,
        equity_weight=wE_target,
        corp_weight=wC_target,
        goi_weight=wG_target,
        schedule=schedule,
        years=scenarios.years,
        corpus_years=np.concatenate([[scenarios.years[0] - 1], scenarios.years]),
        irr=irr,
        annual_returns=annual_rets,
        corpus_paths=corpus_paths,
        net_flows=net_flows,
        withdrawals=withdrawals,
        coupon_income=coupon_inc,
        equity_income=equity_inc,
        mdd_index=mdd_idx,
        mdd_corpus=mdd_corp,
        turnover=turnover,
        mean_irr=mean_irr,
        median_irr=float(np.median(valid_irr)) if len(valid_irr) else float("nan"),
        sd_irr=float(np.std(valid_irr, ddof=1)) if len(valid_irr) > 1 else float("nan"),
        p05_irr=float(np.percentile(valid_irr, 5)) if len(valid_irr) else float("nan"),
        p25_irr=float(np.percentile(valid_irr, 25)) if len(valid_irr) else float("nan"),
        p75_irr=float(np.percentile(valid_irr, 75)) if len(valid_irr) else float("nan"),
        p95_irr=float(np.percentile(valid_irr, 95)) if len(valid_irr) else float("nan"),
        mean_annual_return=float(np.mean(annual_rets)),
        real_mean_irr=real_mean_irr,
        annualised_vol=float(np.mean(np.std(annual_rets, axis=1, ddof=1))),
        var_05_annual=var05,
        cvar_05_annual=cvar05,
        prob_negative_annual=float((annual_rets < 0.0).mean()),
        prob_irr_gt_775=float((valid_irr > 0.0775).mean()) if len(valid_irr) else float("nan"),
        prob_irr_gt_800=float((valid_irr > 0.0800).mean()) if len(valid_irr) else float("nan"),
        prob_irr_gt_825=float((valid_irr > 0.0825).mean()) if len(valid_irr) else float("nan"),
        mdd_median=float(np.median(mdd_idx)),
        mdd_p95=float(np.percentile(mdd_idx, 95)),
        mdd_p99=float(np.percentile(mdd_idx, 99)),
        mdd_worst=float(np.max(mdd_idx)),
        mdd_corpus_p95=float(np.percentile(mdd_corp, 95)),
        terminal_corpus_median_lcr=float(np.median(term_lcr)),
        terminal_corpus_p05_lcr=float(np.percentile(term_lcr, 5)),
        terminal_corpus_p25_lcr=float(np.percentile(term_lcr, 25)),
        terminal_corpus_p75_lcr=float(np.percentile(term_lcr, 75)),
        terminal_corpus_p95_lcr=float(np.percentile(term_lcr, 95)),
        prob_coupon_shortfall_any_year=p_short_any,
        prob_coupon_shortfall_pre_2050=p_short_pre50,
        prob_corpus_depletion=float(depleted.mean()),
        credited_rate_vol=cred_vol,
        mean_turnover=float(np.mean(turnover)),
        brent_fallbacks=fb_cnt,
        non_convergent_irrs=bad_cnt,
        depleted_paths=int(depleted.sum()),
        vs_benchmark=vs_bench,
        equalisation=eq_res,
    )
