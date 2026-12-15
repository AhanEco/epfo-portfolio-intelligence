"""Authoritative data loader for EPFO Portfolio Intelligence.

Reads the preserved copy of `EPF_Quantitative_Validation.xlsx` without ever
modifying the source file. Extracts market history, cohort inputs, Monte Carlo
calibration parameters, opening positions, annual flows, and original static
benchmark results for continuous reconciliation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import openpyxl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKBOOK = PROJECT_ROOT / "data" / "input" / "EPF_Quantitative_Validation.xlsx"


@dataclass(frozen=True)
class EPFModelInputs:
    """Immutable container for all validated parameters loaded from the source workbook."""

    workbook_path: str
    model_version: str = "EPF-PI v2.4 (Validated Baseline)"

    # Opening portfolio (end-2025, Rs crore, Policy Comparison Policy A)
    opening_equity: float = 0.0
    opening_corp: float = 0.0
    opening_goi: float = 0.0
    opening_total: float = 0.0
    opening_corp_carry: float = 0.0
    opening_goi_carry: float = 0.0

    # Baseline calibration parameters (Scenario Inputs 10K / EPF Projections)
    erp_base: float = 0.04
    eq_vol_base: float = 0.183511
    dy_vol_base: float = 0.00742528
    y10_anchor_base: float = 0.0704425
    kappa: float = 0.15
    rho_eq_y: float = 0.306963
    sdl_spread_lr: float = 0.005
    corp_spread_lr: float = 0.006
    rho_sdl: float = 0.90
    rho_corp: float = 0.65
    sdl_share: float = 0.75
    redemption_rate: float = 0.03
    tenor_weights: tuple = (0.15, 0.40, 0.45)  # 5Y, 10Y, 15Y
    yield_floor: float = 0.02
    blended_duration: float = 7.975
    current_10y_epf_sheet: float = 0.06765  # Aug-2026 figure in EPF Projections!B236
    seed_default: int = 20260930
    trials_default: int = 10000

    # Dec-2025 opening yield curves
    igb_curve_0: tuple = (0.06308, 0.06588, 0.06990)  # 5Y, 10Y, 15Y
    sdl_curve_0: tuple = (0.06808, 0.07088, 0.07490)
    aaa_curve_0: tuple = (0.070977, 0.073012, 0.074468)

    # Cohort model parameters (EPF Projections D1:D4, J1:J3)
    cohort_seed_2010: float = 7000.0
    cohort_g_2010_2030: float = 0.11
    cohort_g_2031_2040: float = 0.05
    cohort_g_2041_2050: float = 0.00
    cohort_g_2051_plus: float = -0.05
    contrib_growth: float = 0.055
    withdrawal_rate: float = 0.055
    withdrawal_lag: int = 3

    # Time series and tables
    projection_years: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    annual_contribs: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    annual_wfracs: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    consolidated_markets: pd.DataFrame = field(default_factory=pd.DataFrame)
    market_returns: pd.DataFrame = field(default_factory=pd.DataFrame)
    epf_summary_wb: pd.DataFrame = field(default_factory=pd.DataFrame)
    sensitivity_wb: pd.DataFrame = field(default_factory=pd.DataFrame)
    frontier_7_wb: pd.DataFrame = field(default_factory=pd.DataFrame)
    frontier_6_wb: pd.DataFrame = field(default_factory=pd.DataFrame)
    policy_comparison_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def avg_tenor_offset(self) -> float:
        w5, _, w15 = self.tenor_weights
        igb5, igb10, igb15 = self.igb_curve_0
        return w5 * (igb5 - igb10) + w15 * (igb15 - igb10)

    @property
    def dec2025_blended_aaa(self) -> float:
        w5, w10, w15 = self.tenor_weights
        a5, a10, a15 = self.aaa_curve_0
        return w5 * a5 + w10 * a10 + w15 * a15


def load_epf_inputs(workbook_path: str | Path | None = None) -> EPFModelInputs:
    """Load and parse all sheets from the authoritative EPF workbook."""
    wb_path = Path(workbook_path) if workbook_path else DEFAULT_WORKBOOK
    if not wb_path.exists():
        raise FileNotFoundError(f"Authoritative EPF workbook not found at {wb_path}")

    wb = openpyxl.load_workbook(wb_path, data_only=True)
    ws_epf = wb["EPF Projections"]
    ws_in = wb["Scenario Inputs 10K"]
    ws_sr = wb["Sensitivity Results 10K"]
    ws_cm = wb["Consolidated Markets"]
    ws_mr = wb["Market Returns"]
    ws_pc = wb["Policy Comparison"]

    # 1. Consolidated Markets
    cm_headers = [
        ws_cm.cell(1, c).value.strip() if isinstance(ws_cm.cell(1, c).value, str) else ws_cm.cell(1, c).value
        for c in range(1, ws_cm.max_column + 1)
    ]
    cm_rows = []
    for r in range(2, ws_cm.max_row + 1):
        vals = [ws_cm.cell(r, c).value for c in range(1, ws_cm.max_column + 1)]
        if vals[0] is not None:
            cm_rows.append([np.nan if v == "" else v for v in vals])
    cm = pd.DataFrame(cm_rows, columns=cm_headers)
    cm["Month End"] = pd.to_datetime(cm["Month End"], errors="coerce")
    cm = cm.dropna(subset=["Month End"]).sort_values("Month End").set_index("Month End")
    cm = cm.apply(pd.to_numeric, errors="coerce")

    # 2. Market Returns (2010..2098)
    mr_headers = [ws_mr.cell(1, c).value for c in range(1, 16)]
    mr_rows = []
    for r in range(2, ws_mr.max_row + 1):
        yr = ws_mr.cell(r, 1).value
        if yr is not None:
            mr_rows.append([ws_mr.cell(r, c).value for c in range(1, 16)])
    mr = pd.DataFrame(mr_rows, columns=mr_headers)
    mr["Year"] = mr["Year"].astype(int)
    mr = mr.set_index("Year")

    # 3. EPF Projections Summary (rows 75..82)
    epf_rows = []
    for c in range(2, ws_epf.max_column + 1):
        yr = ws_epf.cell(75, c).value
        if yr is not None:
            epf_rows.append({
                "Year": int(yr),
                "Inflow": float(ws_epf.cell(76, c).value or 0.0),
                "Outflow": float(ws_epf.cell(77, c).value or 0.0),
                "Net_Flow": float(ws_epf.cell(78, c).value or 0.0),
                "Port_Return": float(ws_epf.cell(79, c).value or 0.0),
                "Income": float(ws_epf.cell(80, c).value or 0.0),
                "Corpus": float(ws_epf.cell(81, c).value or 0.0),
                "Eff_Return": float(ws_epf.cell(82, c).value or 0.0),
            })
    epf_summary = pd.DataFrame(epf_rows).set_index("Year")

    # 4. Projection flows from Scenario Inputs 10K (rows 57..101: 2026..2070)
    proj_years, contribs, wfracs = [], [], []
    for r in range(57, 102):
        proj_years.append(int(ws_in.cell(r, 1).value))
        contribs.append(float(ws_in.cell(r, 2).value))
        wfracs.append(float(ws_in.cell(r, 3).value))

    # 5. Sensitivity Results 10K static detail table (rows 75..292)
    sr_rows = []
    for r in range(75, 293):
        sr_rows.append({
            "Setting": str(ws_sr.cell(r, 1).value),
            "ERP": float(ws_sr.cell(r, 2).value),
            "EqVol": float(ws_sr.cell(r, 3).value),
            "Anchor": float(ws_sr.cell(r, 4).value),
            "Horizon": int(ws_sr.cell(r, 5).value),
            "Scenario": str(ws_sr.cell(r, 6).value),
            "EqShare": float(ws_sr.cell(r, 7).value),
            "Orig_Mean": float(ws_sr.cell(r, 8).value),
            "Orig_Med": float(ws_sr.cell(r, 9).value),
            "Orig_SD": float(ws_sr.cell(r, 10).value),
            "Orig_P05": float(ws_sr.cell(r, 11).value),
            "Orig_P95": float(ws_sr.cell(r, 12).value),
            "Orig_P825": float(ws_sr.cell(r, 13).value),
            "Orig_P800": float(ws_sr.cell(r, 14).value),
            "Orig_P775": float(ws_sr.cell(r, 15).value),
            "Orig_PbeatA": ws_sr.cell(r, 16).value,
            "Orig_DiffA": ws_sr.cell(r, 17).value,
        })
    sens_df = pd.DataFrame(sr_rows)

    # 6. Frontier tables (Section G rows 325..340, Section H rows 382..397)
    def _read_frontier(start_r: int, end_r: int) -> pd.DataFrame:
        rows = []
        for r in range(start_r, end_r + 1):
            rows.append({
                "EqShare": float(ws_sr.cell(r, 1).value),
                "GOIShare": float(ws_sr.cell(r, 2).value),
                "CorpShare": float(ws_sr.cell(r, 3).value),
                "Mean_IRR": float(ws_sr.cell(r, 5).value),
                "Ann_Vol": float(ws_sr.cell(r, 6).value),
                "Avg_Ret": float(ws_sr.cell(r, 7).value),
                "SD_IRR": float(ws_sr.cell(r, 8).value),
                "P05_IRR": float(ws_sr.cell(r, 9).value),
                "P95_IRR": float(ws_sr.cell(r, 10).value),
                "MDD_Med": float(ws_sr.cell(r, 11).value),
                "MDD_P95": float(ws_sr.cell(r, 12).value),
            })
        return pd.DataFrame(rows)

    fr7 = _read_frontier(325, 340)
    fr6 = _read_frontier(382, 397)

    # 7. Policy Comparison audit metadata
    pc_meta = {
        "title_a1": str(ws_pc["A1"].value or ""),
        "note_a5": str(ws_pc["A5"].value or ""),
        "switch_b7": str(ws_pc["B7"].value or ""),
        "eq_weight_2075_policy_a": float(ws_pc["T73"].value or 0.0),
        "runoff_2097_equity": float(ws_pc["O96"].value or 0.0),
        "runoff_2097_corp": float(ws_pc["P96"].value or 0.0),
        "runoff_2097_goi": float(ws_pc["Q96"].value or 0.0),
        "runoff_2097_total": float(ws_pc["R96"].value or 0.0),
    }

    return EPFModelInputs(
        workbook_path=str(wb_path),
        opening_equity=float(ws_in["B42"].value),
        opening_corp=float(ws_in["B43"].value),
        opening_goi=float(ws_in["B44"].value),
        opening_total=float(ws_in["B45"].value),
        opening_corp_carry=float(ws_in["B46"].value),
        opening_goi_carry=float(ws_in["B47"].value),
        erp_base=float(ws_in["B26"].value),
        eq_vol_base=float(ws_in["B27"].value),
        dy_vol_base=float(ws_in["B28"].value),
        y10_anchor_base=float(ws_in["B29"].value),
        kappa=float(ws_in["B30"].value),
        rho_eq_y=float(ws_in["B31"].value),
        sdl_spread_lr=float(ws_in["B32"].value),
        corp_spread_lr=float(ws_in["B33"].value),
        rho_sdl=float(ws_in["B34"].value),
        rho_corp=float(ws_in["B35"].value),
        sdl_share=float(ws_in["B15"].value),
        redemption_rate=float(ws_in["B14"].value),
        tenor_weights=(float(ws_in["B36"].value), float(ws_in["B37"].value), float(ws_in["B38"].value)),
        yield_floor=float(ws_in["B39"].value),
        blended_duration=float(ws_epf["B235"].value),
        current_10y_epf_sheet=float(ws_epf["B236"].value),
        seed_default=int(ws_in["B17"].value),
        trials_default=int(ws_in["B16"].value),
        igb_curve_0=(float(ws_in["B51"].value), float(ws_in["B52"].value), float(ws_in["B53"].value)),
        sdl_curve_0=(float(ws_in["C51"].value), float(ws_in["C52"].value), float(ws_in["C53"].value)),
        aaa_curve_0=(float(ws_in["D51"].value), float(ws_in["D52"].value), float(ws_in["D53"].value)),
        cohort_seed_2010=float(ws_epf["B7"].value),
        cohort_g_2010_2030=float(ws_epf["D1"].value),
        cohort_g_2031_2040=float(ws_epf["D2"].value),
        cohort_g_2041_2050=float(ws_epf["D3"].value),
        cohort_g_2051_plus=float(ws_epf["D4"].value),
        contrib_growth=float(ws_epf["J1"].value),
        withdrawal_rate=float(ws_epf["J2"].value),
        withdrawal_lag=int(ws_epf["J3"].value),
        projection_years=np.array(proj_years, dtype=int),
        annual_contribs=np.array(contribs, dtype=float),
        annual_wfracs=np.array(wfracs, dtype=float),
        consolidated_markets=cm,
        market_returns=mr,
        epf_summary_wb=epf_summary,
        sensitivity_wb=sens_df,
        frontier_7_wb=fr7,
        frontier_6_wb=fr6,
        policy_comparison_meta=pc_meta,
    )
