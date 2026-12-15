"""Bespoke institutional Plotly chart library for EPFO Portfolio Intelligence.

Enforces consistent editorial typography, restrained white & crimson palette,
consistent asset-class colours across every screen, and clean conference-room legibility.
"""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from engine.monte_carlo import StrategySimResult

# Institutional colour tokens (strictly consistent across all modules)
CRIMSON = "#A6192E"
BURGUNDY = "#7D1425"
CRIMSON_SOFT = "rgba(166, 25, 46, 0.14)"
CRIMSON_PALE = "rgba(166, 25, 46, 0.06)"
SLATE = "#2E3A46"         # Government Securities / Benchmark
SLATE_MID = "#5B6B7A"
SLATE_LIGHT = "#9AA5B1"
TAUPE = "#8C7A6B"         # Corporate Bonds
CHARCOAL = "#242424"
MUTED = "#777777"
GRID = "#ECE9E6"
SURFACE = "#FFFFFF"

STRATEGY_PALETTE = [
    "#2E3A46",  # Benchmark / Slate
    "#6B7B8C",  # Cool Slate
    "#A6192E",  # Institutional Crimson (Focal)
    "#8C7A6B",  # Warm Taupe
    "#4A6B5D",  # Muted Forest Slate
    "#7D1425",  # Deep Burgundy
]


def _base_layout(title: str = "", height: int = 380, presentation: bool = False) -> dict:
    h = int(height * 1.18) if presentation else height
    fs_base = 13 if presentation else 11.5
    return dict(
        title=dict(
            text=title,
            font=dict(family="Newsreader, Georgia, serif", size=17 if presentation else 15, color=CHARCOAL),
            x=0.0,
            xanchor="left",
            pad=dict(b=10),
        ) if title else None,
        height=h,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Inter, sans-serif", size=fs_base, color=CHARCOAL),
        margin=dict(l=54, r=24, t=46 if title else 22, b=46),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#D5D0CC", font=dict(family="Inter", size=11.5, color=CHARCOAL)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.8)",
            font=dict(size=11 if not presentation else 12, color="#444444"),
        ),
        xaxis=dict(showgrid=False, linecolor="#D5D0CC", tickfont=dict(color=MUTED)),
        yaxis=dict(showgrid=True, gridcolor=GRID, gridwidth=1, zerolinecolor="#D5D0CC", tickfont=dict(color=MUTED)),
    )


def plot_allocation_donut(
    equity: float,
    gsec_sdl: float,
    corp: float,
    sdl_share_of_gsec: float = 0.75,
    presentation: bool = False,
) -> go.Figure:
    """Refined institutional donut chart distinguishing Equity, SDL, Central G-Sec, and Corporate Bonds."""
    sdl = gsec_sdl * sdl_share_of_gsec
    cgs = gsec_sdl * (1.0 - sdl_share_of_gsec)
    labels = ["Equity (ETF)", "State Dev. Loans (SDL)", "Central G-Secs (IGB)", "Corporate Bonds (AAA)"]
    values = [equity * 100.0, sdl * 100.0, cgs * 100.0, corp * 100.0]
    colors = [CRIMSON, SLATE, SLATE_MID, TAUPE]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.66,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                textposition="outside",
                textfont=dict(size=11.5, color=CHARCOAL, family="Inter"),
                hovertemplate="<b>%{label}</b><br>Weight: %{value:.1f}%<extra></extra>",
            )
        ]
    )
    layout = _base_layout("Strategic Asset Mix", height=350, presentation=presentation)
    layout.update(
        hovermode="closest",
        margin=dict(l=20, r=20, t=44, b=52),
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5, font=dict(size=10.5)),
        annotations=[
            dict(
                text=f"<b>{equity*100:.0f}%</b><br><span style='font-size:11px;color:#777'>Equity</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(family="Newsreader, Georgia, serif", size=24, color=CRIMSON),
            )
        ],
    )
    fig.update_layout(**layout)
    return fig


def plot_corpus_fan_chart(
    result: StrategySimResult,
    benchmark: Optional[StrategySimResult] = None,
    title: str = "Projected EPF Corpus Trajectory (₹ Lakh Crore)",
    inspect_path_ids: Optional[List[int]] = None,
    presentation: bool = False,
) -> go.Figure:
    """Simulation fan chart showing 5th-95th, 25th-75th bands, median, optional benchmark & individual paths."""
    yrs = result.corpus_years
    c_lcr = result.corpus_paths / 1e5
    p05, p25, p50, p75, p95 = np.percentile(c_lcr, [5, 25, 50, 75, 95], axis=0)

    fig = go.Figure()
    # 5th-95th outer confidence band
    fig.add_trace(go.Scatter(x=yrs, y=p95, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=yrs, y=p05, mode="lines", fill="tonexty", fillcolor=CRIMSON_PALE,
            line=dict(width=0), name="5th–95th Percentile Band",
            hovertemplate="5th Pct: ₹%{y:.1f} L Cr<extra></extra>",
        )
    )
    # 25th-75th interquartile band
    fig.add_trace(go.Scatter(x=yrs, y=p75, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=yrs, y=p25, mode="lines", fill="tonexty", fillcolor=CRIMSON_SOFT,
            line=dict(width=0), name="25th–75th Interquartile",
            hovertemplate="25th Pct: ₹%{y:.1f} L Cr<extra></extra>",
        )
    )
    # Optimistic & Adverse guide lines
    fig.add_trace(go.Scatter(x=yrs, y=p95, mode="lines", line=dict(color=CRIMSON, width=1, dash="dot"), name="Optimistic (95th)", hovertemplate="95th Pct: ₹%{y:.1f} L Cr<extra></extra>"))
    fig.add_trace(go.Scatter(x=yrs, y=p05, mode="lines", line=dict(color=SLATE_LIGHT, width=1.1, dash="dot"), name="Adverse (5th)", hovertemplate="5th Pct: ₹%{y:.1f} L Cr<extra></extra>"))

    # Individual inspected sample paths
    if inspect_path_ids:
        for idx_p in inspect_path_ids:
            if 0 <= idx_p < c_lcr.shape[0]:
                fig.add_trace(
                    go.Scatter(
                        x=yrs, y=c_lcr[idx_p], mode="lines",
                        line=dict(width=1.2, color="#8C7A6B"),
                        opacity=0.65,
                        name=f"Sample Path #{idx_p + 1}",
                        hovertemplate=f"Path #{idx_p+1}: ₹%{{y:.1f}} L Cr<extra></extra>",
                    )
                )

    # Benchmark median overlay
    if benchmark is not None and abs(benchmark.equity_weight - result.equity_weight) > 1e-4:
        bm_med = np.median(benchmark.corpus_paths / 1e5, axis=0)
        fig.add_trace(
            go.Scatter(
                x=benchmark.corpus_years, y=bm_med, mode="lines",
                line=dict(color=SLATE, width=2.0, dash="dash"),
                name=f"Benchmark Median ({benchmark.equity_weight*100:.0f}% Eq)",
                hovertemplate="Benchmark Median: ₹%{y:.1f} L Cr<extra></extra>",
            )
        )

    # Primary median line
    fig.add_trace(
        go.Scatter(
            x=yrs, y=p50, mode="lines",
            line=dict(color=CRIMSON, width=2.6),
            name=f"Median ({result.equity_weight*100:.0f}% Eq)",
            hovertemplate="Median: ₹%{y:.1f} L Cr<extra></extra>",
        )
    )

    layout = _base_layout(title, height=390, presentation=presentation)
    layout["xaxis"]["title"] = "Year"
    layout["yaxis"]["title"] = "Corpus (₹ Lakh Crore)"
    fig.update_layout(**layout)
    return fig


def plot_histogram_distribution(
    values: np.ndarray,
    title: str,
    xaxis_title: str,
    scale_pct: bool = True,
    benchmark_values: Optional[np.ndarray] = None,
    bench_label: str = "Benchmark",
    target_label: str = "Selected Strategy",
    presentation: bool = False,
) -> go.Figure:
    """Clean institutional distribution histogram with median markers."""
    v = values[np.isfinite(values)] * (100.0 if scale_pct else 1.0)
    fig = go.Figure()
    if benchmark_values is not None:
        vb = benchmark_values[np.isfinite(benchmark_values)] * (100.0 if scale_pct else 1.0)
        fig.add_trace(
            go.Histogram(
                x=vb, histnorm="probability density", nbinsx=45,
                marker_color="rgba(46, 58, 70, 0.32)",
                marker_line=dict(color=SLATE, width=0.5),
                name=bench_label,
            )
        )
    fig.add_trace(
        go.Histogram(
            x=v, histnorm="probability density", nbinsx=45,
            marker_color="rgba(166, 25, 46, 0.45)",
            marker_line=dict(color=CRIMSON, width=0.6),
            name=target_label,
        )
    )
    med = float(np.median(v))
    fig.add_vline(x=med, line_color=CRIMSON, line_width=1.6, line_dash="dash")
    layout = _base_layout(title, height=320, presentation=presentation)
    layout["barmode"] = "overlay"
    layout["hovermode"] = "closest"
    layout["xaxis"]["title"] = xaxis_title
    layout["yaxis"]["title"] = "Density"
    fig.update_layout(**layout)
    return fig


def plot_risk_return_scatter(
    results: List[StrategySimResult],
    benchmark_idx: int = 0,
    presentation: bool = False,
) -> go.Figure:
    """Editorial risk-return trade-off plot across selected strategies."""
    fig = go.Figure()
    vols = [r.annualised_vol * 100.0 for r in results]
    irrs = [r.mean_irr * 100.0 for r in results]

    # Frontier connector line
    order = np.argsort(vols)
    fig.add_trace(
        go.Scatter(
            x=[vols[i] for i in order],
            y=[irrs[i] for i in order],
            mode="lines",
            line=dict(color="#C8C2BC", width=1.4, dash="dot"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    for i, r in enumerate(results):
        is_bm = i == benchmark_idx
        color = SLATE if is_bm else (CRIMSON if r.equity_weight in (0.20, 0.25) else STRATEGY_PALETTE[i % len(STRATEGY_PALETTE)])
        fig.add_trace(
            go.Scatter(
                x=[r.annualised_vol * 100.0],
                y=[r.mean_irr * 100.0],
                mode="markers+text",
                marker=dict(size=13 if is_bm else 11, color=color, symbol="diamond" if is_bm else "circle", line=dict(color="#FFFFFF", width=1.5)),
                text=[f" {r.equity_weight*100:.0f}% Eq" + (" (BM)" if is_bm else "")],
                textposition="top center",
                textfont=dict(size=10.5, color=color),
                name=r.label,
                hovertemplate=(
                    f"<b>{r.label}</b><br>"
                    f"Expected IRR: {r.mean_irr*100:.2f}%<br>"
                    f"Annual Volatility: {r.annualised_vol*100:.2f}%<br>"
                    f"95th Pct MDD: {r.mdd_p95*100:.2f}%<br>"
                    f"5th Pct IRR: {r.p05_irr*100:.2f}%<extra></extra>"
                ),
            )
        )

    layout = _base_layout("Risk–Return Trade-Off Frontier (Money-Weighted IRR vs. Volatility)", height=380, presentation=presentation)
    layout["hovermode"] = "closest"
    layout["xaxis"]["title"] = "Annualised Portfolio Return Volatility (%)"
    layout["yaxis"]["title"] = "Expected Money-Weighted IRR (%)"
    fig.update_layout(**layout)
    return fig


def plot_strategy_bar_comparison(
    results: List[StrategySimResult],
    metric_fn,
    title: str,
    yaxis_title: str,
    benchmark_idx: int = 0,
    fmt: str = "{:.2f}",
    presentation: bool = False,
) -> go.Figure:
    """Clean horizontal/vertical bar comparison highlighting the benchmark vs. alternatives."""
    labels = [f"{r.equity_weight*100:.0f}% Eq" + (" (BM)" if i == benchmark_idx else "") for i, r in enumerate(results)]
    vals = [metric_fn(r) for r in results]
    colors = [SLATE if i == benchmark_idx else CRIMSON for i in range(len(results))]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=vals,
                marker_color=colors,
                width=0.52,
                text=[fmt.format(v) for v in vals],
                textposition="outside",
                textfont=dict(size=10.5, color=CHARCOAL),
                hovertemplate="<b>%{x}</b><br>" + yaxis_title + ": %{y:.2f}<extra></extra>",
            )
        ]
    )
    layout = _base_layout(title, height=340, presentation=presentation)
    layout["hovermode"] = "closest"
    layout["yaxis"]["title"] = yaxis_title
    if vals:
        ymax = max(vals)
        ymin = min(0.0, min(vals))
        layout["yaxis"]["range"] = [ymin * 1.15 if ymin < 0 else 0, ymax * 1.22 if ymax > 0 else 1]
    fig.update_layout(**layout)
    return fig


def plot_return_percentile_whiskers(
    results: List[StrategySimResult],
    benchmark_idx: int = 0,
    presentation: bool = False,
) -> go.Figure:
    """Range comparison of 5th, 25th, Median, 75th, and 95th percentile IRRs across strategies."""
    fig = go.Figure()
    for i, r in enumerate(results):
        lbl = f"{r.equity_weight*100:.0f}% Eq" + (" (BM)" if i == benchmark_idx else "")
        color = SLATE if i == benchmark_idx else CRIMSON
        fig.add_trace(
            go.Box(
                name=lbl,
                q1=[r.p25_irr * 100.0],
                median=[r.median_irr * 100.0],
                q3=[r.p75_irr * 100.0],
                lowerfence=[r.p05_irr * 100.0],
                upperfence=[r.p95_irr * 100.0],
                marker_color=color,
                fillcolor="rgba(46,58,70,0.16)" if i == benchmark_idx else CRIMSON_SOFT,
                line=dict(color=color, width=1.6),
                boxmean=False,
            )
        )
    layout = _base_layout("Return Distribution Comparison (5th / 25th / Median / 75th / 95th IRR)", height=360, presentation=presentation)
    layout["hovermode"] = "closest"
    layout["showlegend"] = False
    layout["yaxis"]["title"] = "Money-Weighted IRR (%)"
    fig.update_layout(**layout)
    return fig


def plot_stress_heatmap(hm_df: pd.DataFrame, title: str, unit: str = "%", presentation: bool = False) -> go.Figure:
    """Editorial crimson-to-neutral stress-test heatmap across asset allocations."""
    y_labels = [f"{idx[0]} [{idx[1][:4]}]" for idx in hm_df.index]
    x_labels = list(hm_df.columns)
    z = hm_df.values

    # Colorscale: deep crimson for severe losses -> warm white around 0 -> muted slate for positive
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            colorscale=[
                [0.0, "#7D1425"],
                [0.35, "#C85A68"],
                [0.55, "#F8EDEF"],
                [0.75, "#FAFAF8"],
                [1.0, "#DDE5E0"],
            ],
            zmid=0.0,
            text=[[f"{val:+.1f}{unit}" if unit == "%" else f"{val:.1f}{unit}" for val in row] for row in z],
            texttemplate="%{text}",
            textfont=dict(size=10.5, family="Inter", color=CHARCOAL),
            hovertemplate="<b>%{y}</b><br>Allocation: %{x}<br>Value: %{z:.2f}" + unit + "<extra></extra>",
            colorbar=dict(title=dict(text=unit, font=dict(size=10)), thickness=12),
        )
    )
    layout = _base_layout(title, height=400, presentation=presentation)
    layout["hovermode"] = "closest"
    layout["margin"] = dict(l=265, r=24, t=46, b=40)
    layout["yaxis"]["autorange"] = "reversed"
    fig.update_layout(**layout)
    return fig


def plot_cashflow_dual(df: pd.DataFrame, crossover_yr: Optional[int], breach_yr: Optional[int], presentation: bool = False) -> go.Figure:
    """Contributions vs. Withdrawals and approximate Debt Coupon coverage trajectory."""
    sub = df.loc[2025:2075]
    yrs = sub.index
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yrs, y=sub["Inflow"] / 1e5, name="Contributions (Inflows)", line=dict(color=SLATE, width=2.2)))
    fig.add_trace(go.Scatter(x=yrs, y=sub["Outflow"] / 1e5, name="Withdrawals (Outflows)", line=dict(color=CRIMSON, width=2.2)))
    fig.add_trace(
        go.Scatter(
            x=yrs, y=(sub["Inflow"] + sub["Coupon_Income"]) / 1e5,
            name="Inflows + Approx. Debt Coupons",
            line=dict(color=TAUPE, width=1.8, dash="dash"),
        )
    )
    if crossover_yr and 2025 <= crossover_yr <= 2075:
        fig.add_vline(x=crossover_yr, line_color=MUTED, line_dash="dot", line_width=1.2,
                      annotation_text=f"Net Flow < 0 ({crossover_yr})", annotation_position="top left",
                      annotation_font=dict(size=10, color=MUTED))
    if breach_yr and 2025 <= breach_yr <= 2075:
        fig.add_vline(x=breach_yr, line_color=CRIMSON, line_dash="dot", line_width=1.2,
                      annotation_text=f"Coupon Limit ({breach_yr})", annotation_position="bottom right",
                      annotation_font=dict(size=10, color=CRIMSON))

    layout = _base_layout("Annual Contributions, Withdrawals & Coupon Coverage (2025–2075)", height=360, presentation=presentation)
    layout["xaxis"]["title"] = "Year"
    layout["yaxis"]["title"] = "₹ Lakh Crore"
    fig.update_layout(**layout)
    return fig


def plot_equalisation_comparison(
    years: np.ndarray,
    raw_returns: np.ndarray,
    eq_out: Dict,
    sample_path_idx: int = 0,
    presentation: bool = False,
) -> go.Figure:
    """Side-by-side single-path or median credited interest rate with vs. without Equalisation Reserve."""
    idx = int(np.clip(sample_path_idx, 0, raw_returns.shape[0] - 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=years, y=raw_returns[idx] * 100.0,
            mode="lines", name="Raw Portfolio Return (Unbuffered)",
            line=dict(color=SLATE_LIGHT, width=1.6, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years, y=eq_out["credited_returns"][idx] * 100.0,
            mode="lines", name="Credited Interest Rate (With Reserve)",
            line=dict(color=CRIMSON, width=2.4),
        )
    )
    layout = _base_layout(f"Annual Return vs. Smoothed Credited Rate (Sample Path #{idx + 1})", height=350, presentation=presentation)
    layout["xaxis"]["title"] = "Year"
    layout["yaxis"]["title"] = "Annual Rate (%)"
    fig.update_layout(**layout)
    return fig
