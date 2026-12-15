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

RebalanceRule = Literal["annual", "tolerance_band", "none"]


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
