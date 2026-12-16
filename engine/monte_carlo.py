"""Vectorized 10,000+ path Monte Carlo portfolio simulation engine with Common Random Numbers.

Default Revised Model (EPF-PI v3.0 — August 31, 2026 Unified Cut-Off):
  1. Zero Look-Ahead Bias: opening corpus rolled forward through realized Jan–Aug 2026
     history (NIFTY50 TRI -5.12%, 8m bond carry -> Rs 22.361L Cr) and initialized on the
     observed August 31, 2026 IGB curve (5Y 6.352%, 10Y 6.765%, 15Y 6.978%); forward
     paths span a 4-month stub (Sep–Dec 2026) + full calendar years to 2070 via exact
     fractional-time XIRR.
  2. 2-State Hamilton Markov Regime-Switching Student-t (MS-t) equity shocks simulated at
     monthly resolution (Calm 13.98% / Stress 26.55%, nu = 9.291, Aug-2026 filtered 95.0%
     Calm / 5.0% Stress), scaled to preserve exact setting long-run volatility while
     avoiding near-unit-root GARCH(1,1)-t persistence (alpha + beta = 0.9825).
  3. Dynamic & Gradual Active Rebalancing: 5-year phased equity glidepath (Slide 36:
     13% -> 15% -> 17% -> 18.5% -> 20%) + cash-flow-first routing toward underweight
     sleeves + +/-1.5% active corridor closing 50% of breach per step (3%/yr turnover cap).
  4. Clean Settings S1–S16 factorial grid (duplicate Setting 17 removed).

Also preserves the legacy pre-revision Dec-2025 Gaussian / Annual baseline mode so
Board members and auditors can reconcile cell-by-cell against the untouched source workbook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Any
import numpy as np

from engine.data_loader import EPFModelInputs
from engine.rebalancing import (
    TransitionSchedule,
    build_transition_schedule,
    build_dynamic_glidepath,
    apply_rebalancing_step,
    apply_dynamic_gradual_step,
    RebalanceRule,
)
from engine.risk_metrics import (
    solve_irr_robust,
    compute_chained_mdd,
    compute_corpus_mdd,
    compute_var_cvar,
    compute_paired_comparison,
    EqualisationReserveConfig,
    simulate_equalisation_reserve,
)

ShockModel = Literal["ms_t", "student_t", "garch_t", "normal"]
DebtBasis = Literal["accrual", "full_mtm"]
StartDateMode = Literal["aug26", "dec25"]


@dataclass
class SimulationConfig:
    """Complete reproducible configuration for a Monte Carlo run."""

    n_paths: int = 10000
    seed: int = 20260831
    horizon_years: int = 45                     # 25 => to 2050; 45 => to 2070
    initial_corpus_cr: Optional[float] = None   # Defaults to Aug-26 Rs 22.361L Cr (or Dec-25 Rs 20.606L Cr in dec25 mode)

    # Market model assumptions (defaults match calibrated Aug-2026 Base setting)
    erp: float = 0.04
    eq_vol: float = 0.183511
    dy_vol: float = 0.00742528
    y10_anchor: float = 0.0704425
    kappa: float = 0.15
    rho_eq_y: float = 0.306963
    sdl_spread: float = 0.005
    corp_spread: float = 0.006
    credit_loss_bps: float = 0.0
    inflation_rate: float = 0.045               # Illustrative CPI assumption for real-return reporting

    # Cash-flow adjustments
    contrib_multiplier: float = 1.0
    withdrawal_multiplier: float = 1.0
    extra_partial_wd: float = 0.0               # Added annual partial withdrawal fraction of corpus
    lost_decade_years: int = 0                  # Optional initial years with 0% ERP

    # Methodology toggles (Revised Aug-2026 Standard vs Extensions / Legacy Baseline)
    start_date_mode: StartDateMode = "aug26"    # "aug26" = Revised zero look-ahead; "dec25" = Legacy workbook
    shock_model: ShockModel = "ms_t"            # "ms_t" = 2-State Markov RS Student-t (Revised Standard)
    t_df: float = 9.291                         # MS-t conditional df (4.903 used if shock_model == "student_t")
    debt_basis: DebtBasis = "accrual"           # "accrual" = Book-value carry; "full_mtm" = Full duration MTM
    midyear_irr: bool = False
    rebalance_rule: RebalanceRule = "dynamic_gradual"
    rebalance_threshold: float = 0.015          # +/-1.5% active corridor
    equalisation_config: Optional[EqualisationReserveConfig] = None

    @property
    def is_baseline_methodology(self) -> bool:
        """True when running the standard Revised Aug-2026 MS-t + Dynamic Gradual specification."""
        return (
            self.start_date_mode == "aug26"
            and self.shock_model == "ms_t"
            and self.debt_basis == "accrual"
            and not self.midyear_irr
            and self.rebalance_rule == "dynamic_gradual"
            and self.credit_loss_bps == 0.0
            and self.extra_partial_wd == 0.0
            and self.lost_decade_years == 0
        )

    @property
    def is_legacy_workbook_baseline(self) -> bool:
        return (
            self.start_date_mode == "dec25"
            and self.shock_model == "normal"
            and self.debt_basis == "accrual"
            and not self.midyear_irr
            and self.rebalance_rule == "annual"
        )


@dataclass
class CommonMarketScenarios:
    """Pre-generated common-random-number market paths shared across allocations."""

    config: SimulationConfig
    years: np.ndarray            # (T,) e.g. 2026..2070
    dts: np.ndarray              # (T,) period durations in years ([1/3, 1, 1, ...] for aug26; [1, ...] for dec25)
    times: np.ndarray            # (T,) cumulative time from start date in years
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
    corpus_years: np.ndarray         # (T+1,) starting at 2025/2026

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

    is_aug = config.start_date_mode == "aug26"
    months = ([4] + [12] * (T - 1)) if is_aug else ([12] * T)
    dts = np.array([m / 12.0 for m in months], dtype=float)
    times = np.cumsum(dts)

    y_igb = np.zeros((N, T + 1), dtype=float)
    y_sdl = np.zeros((N, T + 1), dtype=float)
    y_aaa = np.zeros((N, T + 1), dtype=float)

    if is_aug:
        y_igb[:, 0] = inputs.igb_curve_aug26[1]
        y_sdl[:, 0] = inputs.igb_curve_aug26[1] + config.sdl_spread
        y_aaa[:, 0] = inputs.igb_curve_aug26[1] + config.corp_spread
        off = inputs.avg_tenor_offset_aug26
    else:
        y_igb[:, 0] = inputs.igb_curve_0[1]
        y_sdl[:, 0] = inputs.sdl_curve_0[1]
        y_aaa[:, 0] = inputs.aaa_curve_0[1]
        off = inputs.avg_tenor_offset

    erp_vec = np.full(T, config.erp, dtype=float)
    if config.lost_decade_years > 0:
        erp_vec[: min(T, config.lost_decade_years)] = 0.0

    rho_ey = float(np.clip(config.rho_eq_y, -0.99, 0.99))
    rho_sdl = inputs.rho_sdl
    rho_corp = inputs.rho_corp
    kappa = config.kappa
    dy_vol = config.dy_vol

    r_eq = np.zeros((N, T), dtype=float)

    if config.shock_model in ("ms_t", "student_t") and is_aug:
        # Monthly compounded Markov Regime-Switching Student-t (or Constant-Vol Student-t)
        mst = inputs.mst_params
        sig_reg = np.array([mst["k0"] * config.eq_vol, mst["k1"] * config.eq_vol], dtype=float)
        nu_use = max(2.5, float(mst["nu"] if config.shock_model == "ms_t" else mst.get("const_t_nu", 4.903)))
        t_scale = np.sqrt((nu_use - 2.0) / nu_use)
        state = (rng.random(N) < mst["aug26_p_stress"]).astype(np.int8)
        p00, p11 = mst["p00"], mst["p11"]

        for t in range(T):
            M = months[t]
            dt = float(dts[t])
            mu_ann = y_igb[:, t] + erp_vec[t]
            mu_m = np.power(np.maximum(1.0 + mu_ann, 0.05), 1.0 / 12.0) - 1.0
            g_sum = np.zeros(N, dtype=float)
            cum_g = np.ones(N, dtype=float)
            for _m in range(M):
                if config.shock_model == "ms_t":
                    stay = np.where(state == 0, p00, p11)
                    state = np.where(rng.random(N) > stay, 1 - state, state)
                    vol_m = sig_reg[state] / np.sqrt(12.0)
                else:
                    vol_m = config.eq_vol / np.sqrt(12.0)
                g = rng.standard_normal(N)
                chi2 = rng.chisquare(nu_use, size=N)
                eps = t_scale * g / np.sqrt(chi2 / nu_use)
                g_sum += g
                cum_g *= 1.0 + np.maximum(-0.45, mu_m + vol_m * eps)
            r_eq[:, t] = cum_g - 1.0

            g_bar = g_sum / np.sqrt(M)
            z_y = rho_ey * g_bar + np.sqrt(max(0.0, 1.0 - rho_ey ** 2)) * rng.standard_normal(N)
            z_s = rho_sdl * z_y + np.sqrt(max(0.0, 1.0 - rho_sdl ** 2)) * rng.standard_normal(N)
            z_c = rho_corp * z_y + np.sqrt(max(0.0, 1.0 - rho_corp ** 2)) * rng.standard_normal(N)

            y_igb[:, t + 1] = np.maximum(inputs.yield_floor, y_igb[:, t] + kappa * dt * (config.y10_anchor - y_igb[:, t]) + dy_vol * np.sqrt(dt) * z_y)
            y_sdl[:, t + 1] = np.maximum(inputs.yield_floor, y_sdl[:, t] + kappa * dt * ((config.y10_anchor + config.sdl_spread) - y_sdl[:, t]) + dy_vol * np.sqrt(dt) * z_s)
            y_aaa[:, t + 1] = np.maximum(inputs.yield_floor, y_aaa[:, t] + kappa * dt * ((config.y10_anchor + config.corp_spread) - y_aaa[:, t]) + dy_vol * np.sqrt(dt) * z_c)
    else:
        # Legacy annual Gaussian / Student-t / GARCH-t engine (exact workbook reconciliation path)
        if config.shock_model == "normal":
            Z = rng.standard_normal((N, T, 4))
        else:
            df = max(2.5, float(config.t_df))
            Z = rng.standard_t(df, size=(N, T, 4)) * np.sqrt((df - 2.0) / df)

        z_y = Z[:, :, 0]
        z_eq = rho_ey * z_y + np.sqrt(max(0.0, 1.0 - rho_ey ** 2)) * Z[:, :, 1]
        z_sdl = rho_sdl * z_y + np.sqrt(max(0.0, 1.0 - rho_sdl ** 2)) * Z[:, :, 2]
        z_corp = rho_corp * z_y + np.sqrt(max(0.0, 1.0 - rho_corp ** 2)) * Z[:, :, 3]

        if config.shock_model == "garch_t":
            h = np.ones((N, T), dtype=float)
            z_g = np.zeros((N, T), dtype=float)
            for t in range(T):
                if t > 0:
                    h[:, t] = 0.14 + 0.14 * (z_g[:, t - 1] ** 2) + 0.72 * h[:, t - 1]
                z_g[:, t] = np.sqrt(h[:, t]) * z_eq[:, t]
            std_g = float(np.std(z_g))
            if std_g > 1e-9:
                z_eq = z_g / std_g

        for t in range(T):
            dt = float(dts[t])
            y_igb[:, t + 1] = np.maximum(inputs.yield_floor, y_igb[:, t] + kappa * dt * (config.y10_anchor - y_igb[:, t]) + dy_vol * np.sqrt(dt) * z_y[:, t])
            y_sdl[:, t + 1] = np.maximum(inputs.yield_floor, y_sdl[:, t] + kappa * dt * ((config.y10_anchor + config.sdl_spread) - y_sdl[:, t]) + dy_vol * np.sqrt(dt) * z_sdl[:, t])
            y_aaa[:, t + 1] = np.maximum(inputs.yield_floor, y_aaa[:, t] + kappa * dt * ((config.y10_anchor + config.corp_spread) - y_aaa[:, t]) + dy_vol * np.sqrt(dt) * z_corp[:, t])

        r_eq = np.maximum(-0.95, y_igb[:, :-1] * dts[None, :] + erp_vec[None, :] * dts[None, :] + config.eq_vol * np.sqrt(dts[None, :]) * z_eq)

    y_gsec_new = (1.0 - inputs.sdl_share) * (y_igb[:, :-1] + off) + inputs.sdl_share * (y_sdl[:, :-1] + off)
    y_corp_new = y_aaa[:, :-1] + off
    if not is_aug:
        y_corp_new[:, 0] = inputs.dec2025_blended_aaa

    dy_gsec = (1.0 - inputs.sdl_share) * np.diff(y_igb, axis=1) + inputs.sdl_share * np.diff(y_sdl, axis=1)
    dy_corp = np.diff(y_aaa, axis=1)

    return CommonMarketScenarios(
        config=config,
        years=inputs.projection_years[:T].copy(),
        dts=dts,
        times=times,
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
    is_aug = cfg.start_date_mode == "aug26"

    wE_target = float(np.clip(equity_weight, 0.0, 1.0))
    wC_target = float(np.clip(corp_weight, 0.0, 1.0 - wE_target))
    wG_target = max(0.0, 1.0 - wE_target - wC_target)

    if schedule is None:
        if cfg.rebalance_rule == "dynamic_gradual":
            schedule = build_dynamic_glidepath(
                horizon_years=T,
                target_equity=wE_target,
                target_corp=wC_target,
                start_equity=0.11,
                rebalance_threshold=cfg.rebalance_threshold,
                include_stub=is_aug,
                label=label or f"{wE_target*100:.0f}% Equity / {(1-wE_target)*100:.0f}% Debt",
            )
        else:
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

    # Opening corpus initialization (Aug-2026 rolled book vs Dec-2025 legacy book)
    base_tot = inputs.opening_aug26_total if is_aug else inputs.opening_total
    scale = 1.0 if cfg.initial_corpus_cr is None else (cfg.initial_corpus_cr / base_tot)
    tot0 = base_tot * scale

    if is_aug:
        wE0 = wE_target if (wE_target < 0.11 - 1e-9 or schedule.rebalance_rule != "dynamic_gradual") else 0.11
        wC0 = min(wC_target, 1.0 - wE0)
        O = np.full(N, tot0 * wE0, dtype=float)
        P = np.full(N, tot0 * wC0, dtype=float)
        Q = np.full(N, tot0 * (1.0 - wE0 - wC0), dtype=float)
    else:
        O = np.full(N, inputs.opening_equity * scale, dtype=float)
        P = np.full(N, inputs.opening_corp * scale, dtype=float)
        Q = np.full(N, inputs.opening_goi * scale, dtype=float)

    R_prev = np.full(N, tot0, dtype=float)
    ar = np.full(N, inputs.opening_corp_carry, dtype=float)
    as_ = np.full(N, inputs.opening_goi_carry, dtype=float)

    # Prorate 2026 stub (4 months Sep-Dec 2026) when starting from August 31, 2026
    raw_c = inputs.annual_contribs[:T].copy()
    raw_wf = inputs.annual_wfracs[:T].copy()
    if is_aug:
        raw_c[0] *= (4.0 / 12.0)
        raw_wf[0] *= (4.0 / 12.0)

    contribs = raw_c * cfg.contrib_multiplier
    wfracs = np.clip(raw_wf * cfg.withdrawal_multiplier + cfg.extra_partial_wd * scenarios.dts, 0.0, 0.99)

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
        dt = float(scenarios.dts[t])
        wE = float(schedule.eq_weights[t])
        wC = float(schedule.corp_weights[t])
        wG = float(schedule.goi_weights[t])
        B = float(contribs[t])
        c = float(wfracs[t])

        if schedule.rebalance_rule == "dynamic_gradual":
            AJ, AK, AL, uE, uC, uG, turn_t = apply_dynamic_gradual_step(
                O, P, Q, B, wE, wC, wG, dt=dt, corridor=schedule.rebalance_threshold
            )
        else:
            rule_t = "annual" if (schedule.transition_years > 1 and t < schedule.transition_years) else schedule.rebalance_rule
            AJ, AK, AL, turn_t = apply_rebalancing_step(O, P, Q, wE, wC, wG, rule=rule_t, threshold=schedule.rebalance_threshold)
            uE = np.full(N, wE, dtype=float)
            uC = np.full(N, wC, dtype=float)
            uG = np.full(N, wG, dtype=float)
        turnover[:, t] = turn_t

        # Blended carry yield update (exact Policy Comparison AR / AS rule)
        Et = scenarios.y_corp_new[:, t]
        Ft = scenarios.y_gsec_new[:, t]
        kc = np.minimum(AK, P) * (1.0 - redemp * dt)
        dc = AK + B * uC
        ar = np.where(dc <= 1e-9, Et, (kc * ar + (AK - kc + B * uC) * Et) / np.where(dc <= 1e-9, 1.0, dc))

        kg = np.minimum(AL, Q) * (1.0 - redemp * dt)
        dg = AL + B * uG
        as_ = np.where(dg <= 1e-9, Ft, (kg * as_ + (AL - kg + B * uG) * Ft) / np.where(dg <= 1e-9, 1.0, dg))

        rE = scenarios.r_eq[:, t]
        if mtm:
            rC = np.maximum(-0.50, (ar - cred_drag) * dt - d_mod * scenarios.dy_corp[:, t])
            rG = np.maximum(-0.50, as_ * dt - d_mod * scenarios.dy_gsec[:, t])
        else:
            rC = (ar - cred_drag) * dt
            rG = as_ * dt

        R_safe = np.maximum(R_prev, 1.0)
        wE_eff = AJ / R_safe
        wC_eff = AK / R_safe
        wG_eff = AL / R_safe

        H = rE * AJ + rC * AK + rG * AL + 0.5 * B * (rE * uE + rC * uC + rG * uG)
        I = rE * wE_eff + rC * wC_eff + rG * wG_eff
        J = c * (R_prev + B + H) / np.maximum(0.1, 1.0 + 0.5 * c * I)

        K = rE * (AJ + 0.5 * B * uE - 0.5 * J * wE_eff)
        L = rC * (AK + 0.5 * B * uC - 0.5 * J * wC_eff)
        M = rG * (AL + 0.5 * B * uG - 0.5 * J * wG_eff)
        N_inc = K + L + M

        cash_coup = ((ar - cred_drag) * dt) * (AK + 0.5 * B * uC - 0.5 * J * wC_eff) + (as_ * dt) * (AL + 0.5 * B * uG - 0.5 * J * wG_eff)
        coupon_inc[:, t] = cash_coup
        equity_inc[:, t] = K
        coupon_shortfall[:, t] = (B + cash_coup) < J

        O = np.maximum(0.0, AJ + B * uE + K - J * wE_eff)
        P = np.maximum(0.0, AK + B * uC + L - J * wC_eff)
        Q = np.maximum(0.0, AL + B * uG + M - J * wG_eff)
        R_curr = O + P + Q
        depleted |= R_curr <= 0.0
        R_curr = np.maximum(R_curr, 1.0)

        net_flows[:, t] = B - J
        withdrawals[:, t] = J
        denom = R_prev + 0.5 * (B - J)
        annual_rets[:, t] = np.where(denom > 1.0, N_inc / denom, I)
        corpus_paths[:, t + 1] = R_curr
        R_prev = R_curr

    irr, fb_cnt, bad_cnt = solve_irr_robust(
        tot0,
        net_flows,
        corpus_paths[:, -1],
        midyear=cfg.midyear_irr,
        times=scenarios.times if is_aug else None,
    )
    mdd_idx = compute_chained_mdd(annual_rets)
    mdd_corp = compute_corpus_mdd(corpus_paths)

    # Full-year annual return slice (exclude 4-month stub when computing annualised return vol / VaR)
    full_yr_rets = annual_rets[:, 1:] if (is_aug and T > 2) else annual_rets
    full_yr_turn = turnover[:, 1:] if (is_aug and T > 2) else turnover

    valid_irr = irr[np.isfinite(irr)]
    mean_irr = float(np.mean(valid_irr)) if len(valid_irr) else float("nan")
    var05, cvar05 = compute_var_cvar(full_yr_rets.ravel(), alpha=0.05)

    pre_2050_mask = scenarios.years <= 2050
    p_short_any = float(coupon_shortfall.any(axis=1).mean())
    p_short_pre50 = float(coupon_shortfall[:, pre_2050_mask].any(axis=1).mean()) if pre_2050_mask.any() else 0.0

    eq_res = None
    cred_vol = float(np.mean(np.std(full_yr_rets, axis=1, ddof=1)))
    if cfg.equalisation_config is not None:
        eq_res = simulate_equalisation_reserve(full_yr_rets, cfg.equalisation_config)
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
        mean_annual_return=float(np.mean(full_yr_rets)),
        real_mean_irr=real_mean_irr,
        annualised_vol=float(np.mean(np.std(full_yr_rets, axis=1, ddof=1))),
        var_05_annual=var05,
        cvar_05_annual=cvar05,
        prob_negative_annual=float((full_yr_rets < 0.0).mean()),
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
        mean_turnover=float(np.mean(full_yr_turn)),
        brent_fallbacks=fb_cnt,
        non_convergent_irrs=bad_cnt,
        depleted_paths=int(depleted.sum()),
        vs_benchmark=vs_bench,
        equalisation=eq_res,
    )
