"""Portfolio rebalancing and gradual equity transition schedules.

Cleanly separates:
  1. Phased strategic transition (moving from opening 11% equity to target over N years),
  2. Ongoing portfolio rebalancing rules (annual to target, tolerance-band +/- threshold,
     or buy-and-hold / contributions-only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

RebalanceRule = Literal["dynamic_gradual", "annual", "tolerance_band", "none"]


@dataclass(frozen=True)
class TransitionSchedule:
    """Year-by-year target weight schedule across horizon T."""

    label: str
    target_equity: float
    target_corp: float
    transition_years: int
    rebalance_rule: RebalanceRule
    rebalance_threshold: float
    eq_weights: np.ndarray   # shape (T,)
    corp_weights: np.ndarray # shape (T,)
    goi_weights: np.ndarray  # shape (T,)


def build_transition_schedule(
    horizon_years: int,
    start_equity: float,
    target_equity: float,
    target_corp: float,
    transition_years: int = 1,
    rebalance_rule: RebalanceRule = "annual",
    rebalance_threshold: float = 0.025,
    annual_step_cap: float | None = None,
    label: str = "",
) -> TransitionSchedule:
    """Construct a phased equity glidepath schedule.

    - `transition_years <= 1` produces an immediate transition to `target_equity` in Year 1.
    - `transition_years > 1` ramps linearly from `start_equity` to `target_equity` over
      `transition_years` (optionally capped by `annual_step_cap` per year).
    - Corporate bond weight is capped at `min(target_corp, 1 - eq_t)` so weights always
      sum identically to 1.0 with non-negative GOI share.
    """
    T = int(horizon_years)
    eq_path = np.zeros(T, dtype=float)
    if transition_years <= 1:
        eq_path[:] = target_equity
    else:
        for t in range(T):
            step_idx = t + 1  # Year 1..T
            frac = min(1.0, step_idx / float(transition_years))
            w_lin = start_equity + frac * (target_equity - start_equity)
            if annual_step_cap is not None and annual_step_cap > 0:
                delta = target_equity - start_equity
                max_move = np.sign(delta) * min(abs(delta), annual_step_cap * step_idx)
                w_lin = start_equity + max_move
            eq_path[t] = float(np.clip(w_lin, 0.0, 1.0))

    corp_path = np.minimum(target_corp, 1.0 - eq_path)
    goi_path = np.maximum(0.0, 1.0 - eq_path - corp_path)
    lbl = label or (
        "Immediate Transition" if transition_years <= 1 else f"{transition_years}-Year Phased Transition"
    )
    return TransitionSchedule(
        label=lbl,
        target_equity=target_equity,
        target_corp=target_corp,
        transition_years=transition_years,
        rebalance_rule=rebalance_rule,
        rebalance_threshold=rebalance_threshold,
        eq_weights=eq_path,
        corp_weights=corp_path,
        goi_weights=goi_path,
    )


def build_dynamic_glidepath(
    horizon_years: int,
    target_equity: float,
    target_corp: float,
    start_equity: float = 0.11,
    rebalance_threshold: float = 0.015,
    include_stub: bool = True,
    label: str = "",
) -> TransitionSchedule:
    """Construct the revised HPC phased equity glidepath with dynamic gradual corridor rebalancing.

    - For 20% equity: matches Slide 36 indicative targets (13% -> 15% -> 17% -> 18.5% -> 20%).
    - For 15% equity: 2-year ramp (13% -> 15%).
    - For other targets > 11%: smooth 5-year phased ramp from 11% status quo.
    - For targets <= 11%: immediate policy baseline (no artificial ramp).
    """
    T = int(horizon_years)
    eq_path = np.full(T, target_equity, dtype=float)
    if target_equity > start_equity + 1e-9:
        if abs(target_equity - 0.20) < 1e-6 and abs(start_equity - 0.11) < 1e-6:
            ramp = [0.117, 0.130, 0.150, 0.170, 0.185, 0.200] if include_stub else [0.130, 0.150, 0.170, 0.185, 0.200]
        elif abs(target_equity - 0.15) < 1e-6 and abs(start_equity - 0.11) < 1e-6:
            ramp = [0.117, 0.130, 0.150] if include_stub else [0.130, 0.150]
        else:
            fracs = [0.07, 0.20, 0.40, 0.60, 0.80, 1.00] if include_stub else [0.20, 0.40, 0.60, 0.80, 1.00]
            ramp = [start_equity + (target_equity - start_equity) * f for f in fracs]
        for i, val in enumerate(ramp):
            if i < T:
                eq_path[i] = float(np.clip(val, 0.0, 1.0))

    corp_path = np.minimum(target_corp, 1.0 - eq_path)
    goi_path = np.maximum(0.0, 1.0 - eq_path - corp_path)
    lbl = label or f"{target_equity*100:.0f}% Equity (Dynamic Gradual)"
    return TransitionSchedule(
        label=lbl,
        target_equity=target_equity,
        target_corp=target_corp,
        transition_years=5 if target_equity > start_equity + 1e-9 else 1,
        rebalance_rule="dynamic_gradual",
        rebalance_threshold=rebalance_threshold,
        eq_weights=eq_path,
        corp_weights=corp_path,
        goi_weights=goi_path,
    )


def apply_dynamic_gradual_step(
    O: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    B: float,
    wE: float,
    wC: float,
    wG: float,
    dt: float = 1.0,
    corridor: float = 0.015,
    partial_close: float = 0.50,
    max_turn: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two-layer Dynamic & Gradual Active Rebalancing:
    1. Cash-flow-first routing: directs new contributions B toward underweight sleeves first.
    2. Active corridor trigger (+/- corridor): if post-inflow drift still breaches corridor,
       executes a gradual partial rebalance closing `partial_close` (50%) of the breach,
       capped at `max_turn * dt` (3%/yr) of corpus to prevent disruptive market impact.

    Returns `(AJ, AK, AL, uE, uC, uG, turnover)`.
    """
    R_prev = O + P + Q
    R_safe = np.maximum(R_prev, 1.0)
    V_tot_in = R_prev + B

    # Layer 1: Dynamic cash-flow-first steering weights (uE, uC, uG)
    dE = np.maximum(0.0, wE * V_tot_in - O)
    dC = np.maximum(0.0, wC * V_tot_in - P)
    dG = np.maximum(0.0, wG * V_tot_in - Q)
    d_sum = dE + dC + dG
    if B > 1e-9:
        sc_b = np.where(d_sum > 1e-9, np.minimum(1.0, B / np.maximum(d_sum, 1e-9)), 0.0)
        bE, bC, bG = dE * sc_b, dC * sc_b, dG * sc_b
        rem = np.maximum(0.0, B - (bE + bC + bG))
        uE = (bE + rem * wE) / B
        uC = (bC + rem * wC) / B
        uG = (bG + rem * wG) / B
    else:
        uE = np.full_like(R_prev, wE)
        uC = np.full_like(R_prev, wC)
        uG = np.full_like(R_prev, wG)

    # Layer 2: Active corridor partial rebalance on remaining drift
    wE_post = (O + B * uE) / np.maximum(V_tot_in, 1.0)
    drift_E = wE_post - wE
    tr_E = np.where(
        np.abs(drift_E) > corridor,
        -np.sign(drift_E) * np.minimum(np.abs(drift_E) * partial_close, max_turn * dt) * R_prev,
        0.0,
    )
    tr_E = np.clip(tr_E, -O, P + Q)
    AJ = O + tr_E

    wC_post = (P + B * uC) / np.maximum(V_tot_in, 1.0)
    drift_C = wC_post - wC
    tr_C_des = np.where(
        np.abs(drift_C) > corridor,
        -np.sign(drift_C) * np.minimum(np.abs(drift_C) * partial_close, max_turn * dt) * R_prev,
        0.0,
    )
    tr_C = np.clip(tr_C_des, -P, np.maximum(0.0, Q - tr_E))
    AK = np.maximum(0.0, P + tr_C)
    AL = np.maximum(0.0, R_prev - AJ - AK)
    turnover = 0.5 * (np.abs(AJ - O) + np.abs(AK - P) + np.abs(AL - Q)) / R_safe
    return AJ, AK, AL, uE, uC, uG, turnover


def apply_rebalancing_step(
    O: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    wE: float,
    wC: float,
    wG: float,
    rule: RebalanceRule = "annual",
    threshold: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute post-rebalancing start-of-year sleeve balances (AJ, AK, AL) and turnover.

    Returns `(AJ, AK, AL, turnover_fraction)` where `turnover_fraction` is half the L1
    weight shift traded at the start of the year.
    """
    R_prev = O + P + Q
    R_safe = np.maximum(R_prev, 1e-9)
    if rule == "annual":
        AJ, AK, AL = R_prev * wE, R_prev * wC, R_prev * wG
        turnover = 0.5 * (np.abs(AJ - O) + np.abs(AK - P) + np.abs(AL - Q)) / R_safe
        return AJ, AK, AL, turnover
    if rule == "none":
        return O.copy(), P.copy(), Q.copy(), np.zeros_like(R_prev)

    # Tolerance-band rebalancing: trade back to target only for paths where |w_eq - wE| > threshold
    curr_wE = O / R_safe
    breach = np.abs(curr_wE - wE) > threshold
    AJ = np.where(breach, R_prev * wE, O)
    AK = np.where(breach, R_prev * wC, P)
    AL = np.where(breach, R_prev * wG, Q)
    turnover = np.where(breach, 0.5 * (np.abs(AJ - O) + np.abs(AK - P) + np.abs(AL - Q)) / R_safe, 0.0)
    return AJ, AK, AL, turnover
