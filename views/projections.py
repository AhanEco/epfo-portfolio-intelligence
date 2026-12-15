"""Page 4: Long-Term Projections — Deterministic 66-cohort cash flows, allocation overlays, and accounting checks."""

from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from engine.data_loader import EPFModelInputs
from engine.cashflow_model import run_cohort_projection
from components.layout import render_page_header, render_section_header, render_kpi_strip, render_methodology_note
from components.charts import plot_cashflow_dual, CRIMSON, SLATE, SLATE_MID, TAUPE, _base_layout
from components.tables import render_institutional_table


def render_long_term_projections(inputs: EPFModelInputs, presentation: bool = False) -> None:
    render_page_header(
        kicker="Section 04 · Actuarial Cash-Flow Engine",
        title="Long-Term Projections & Accounting Reconciliation",
        description=(
            "Full 66-cohort deterministic projection (2010–2098) reconciled against EPF Projections. "
            "Inspect inflows, outflows, debt coupons, equity MTM income, sleeve balances, and exact accounting closure."
        ),
    )

    with st.form("projections_form", border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            focal_eq = st.slider("Focal Equity Allocation (%)", min_value=0, max_value=50, value=15, step=5)
        with c2:
            g_cont = st.number_input("Continuing Contrib. Growth (%)", min_value=2.0, max_value=10.0, value=5.5, step=0.25)
        with c3:
            w_rate = st.number_input("Annual Cohort Exit Rate (%)", min_value=3.0, max_value=10.0, value=5.5, step=0.25)
        with c4:
            ret_shift = st.number_input("Post-2025 Return Shift (bps)", min_value=-200, max_value=200, value=0, step=25)
        run_p = st.form_submit_button("UPDATE PROJECTIONS", type="primary")

    res = run_cohort_projection(
        inputs,
        contrib_growth=g_cont / 100.0,
        withdrawal_rate=w_rate / 100.0,
        equity_weight=focal_eq / 100.0,
        corp_weight=0.20,
        return_shift_post_2025=ret_shift / 10000.0,
    )
    df = res.annual_df

    # Comparison runs across key equity allocations
    cmp_allocs = {
        "11% Equity": run_cohort_projection(inputs, contrib_growth=g_cont/100.0, withdrawal_rate=w_rate/100.0, equity_weight=0.11, return_shift_post_2025=ret_shift/10000.0).annual_df,
        "15% Equity (Baseline)": run_cohort_projection(inputs, contrib_growth=g_cont/100.0, withdrawal_rate=w_rate/100.0, equity_weight=0.15, return_shift_post_2025=ret_shift/10000.0).annual_df,
        "20% Equity": run_cohort_projection(inputs, contrib_growth=g_cont/100.0, withdrawal_rate=w_rate/100.0, equity_weight=0.20, return_shift_post_2025=ret_shift/10000.0).annual_df,
        "30% Equity": run_cohort_projection(inputs, contrib_growth=g_cont/100.0, withdrawal_rate=w_rate/100.0, equity_weight=0.30, return_shift_post_2025=ret_shift/10000.0).annual_df,
    }

    render_kpi_strip(
        [
            {
                "label": "End-2025 Opening Corpus",
                "value": f"₹{df.loc[2025, 'Closing_Corpus']/1e5:.2f} L Cr",
                "sub": f"CY2026 closing: ₹{df.loc[2026, 'Closing_Corpus']/1e5:.2f} L Cr",
            },
            {
                "label": "Projected Peak Corpus",
                "value": f"₹{res.peak_corpus_lakh_cr:.1f} L Cr",
                "sub": f"Peak year: {res.peak_corpus_year}",
                "emphasis": True,
            },
            {
                "label": "Withdrawals > Contributions",
                "value": str(res.first_negative_net_flow_year or "Beyond 2095"),
                "sub": f"Coupon coverage breached: {res.coupon_breach_year or 'None'}",
            },
            {
                "label": "Accounting Reconciliation",
                "value": "RECONCILED" if res.max_accounting_residual < 1e-5 and not res.has_negative_balance else "CHECK FLAG",
                "sub": f"Max residual: {res.max_accounting_residual:.2e} ₹ Cr · Neg bal: {'No' if not res.has_negative_balance else 'Yes'}",
            },
        ],
        cols=4,
    )

    if res.has_negative_balance or res.max_accounting_residual > 1e-4:
        st.markdown('<div class="epfo-caveat"><b>Accounting Flag:</b> Non-zero residual or negative asset balance detected. Inspect annual ledger below.</div>', unsafe_allow_html=True)

    # 1. Contributions vs Withdrawals & 2. Annual Investment Income
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.plotly_chart(
            plot_cashflow_dual(df, res.first_negative_net_flow_year, res.coupon_breach_year, presentation=presentation),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with col2:
        sub = df.loc[2025:2075]
        fig_inc = go.Figure()
        fig_inc.add_trace(go.Bar(x=sub.index, y=sub["Coupon_Income"] / 1e5, name="Approx. Debt Coupon Accrual", marker_color=SLATE))
        fig_inc.add_trace(go.Bar(x=sub.index, y=sub["Equity_Income"] / 1e5, name="Equity MTM Gains / Losses", marker_color=CRIMSON))
        lay_inc = _base_layout("Annual Investment Income Decomposition (2025–2075)", height=360, presentation=presentation)
        lay_inc["barmode"] = "stack"
        lay_inc["xaxis"]["title"] = "Year"
        lay_inc["yaxis"]["title"] = "₹ Lakh Crore"
        fig_inc.update_layout(**lay_inc)
        st.plotly_chart(fig_inc, use_container_width=True, config={"displayModeBar": False})

    # 3. Debt vs Equity Portfolio Value & 4. Total Corpus across allocations
    col3, col4 = st.columns(2, gap="medium")
    with col3:
        sub = df.loc[2025:2075]
        fig_sl = go.Figure()
        fig_sl.add_trace(go.Scatter(x=sub.index, y=sub["GOI_Value"] / 1e5, stackgroup="one", name="G-Sec / SDL", line=dict(width=0.5, color=SLATE), fillcolor="rgba(46,58,70,0.78)"))
        fig_sl.add_trace(go.Scatter(x=sub.index, y=sub["Corp_Value"] / 1e5, stackgroup="one", name="Corporate AAA", line=dict(width=0.5, color=TAUPE), fillcolor="rgba(140,122,107,0.72)"))
        fig_sl.add_trace(go.Scatter(x=sub.index, y=sub["Equity_Value"] / 1e5, stackgroup="one", name=f"Equity ({focal_eq}%)", line=dict(width=0.5, color=CRIMSON), fillcolor="rgba(166,25,46,0.78)"))
        lay_sl = _base_layout("Debt & Equity Sleeve Trajectory (₹ Lakh Crore)", height=350, presentation=presentation)
        lay_sl["xaxis"]["title"] = "Year"
        lay_sl["yaxis"]["title"] = "₹ Lakh Crore"
        fig_sl.update_layout(**lay_sl)
        st.plotly_chart(fig_sl, use_container_width=True, config={"displayModeBar": False})
    with col4:
        fig_tot = go.Figure()
        styles = [
            ("11% Equity", SLATE, "dot"),
            ("15% Equity (Baseline)", SLATE_MID, "dash"),
            ("20% Equity", CRIMSON, "solid"),
            ("30% Equity", "#7D1425", "dashdot"),
        ]
        for lbl, col_hex, dash in styles:
            s_df = cmp_allocs[lbl].loc[2025:2075]
            fig_tot.add_trace(go.Scatter(x=s_df.index, y=s_df["Closing_Corpus"] / 1e5, name=lbl, line=dict(color=col_hex, width=2.1, dash=dash)))
        lay_tot = _base_layout("Total Corpus Comparison Across Equity Allocations", height=350, presentation=presentation)
        lay_tot["xaxis"]["title"] = "Year"
        lay_tot["yaxis"]["title"] = "Closing Corpus (₹ Lakh Crore)"
        fig_tot.update_layout(**lay_tot)
        st.plotly_chart(fig_tot, use_container_width=True, config={"displayModeBar": False})

    # 5. Net Annual Cash Flow
    sub = df.loc[2025:2075]
    nf_vals = sub["Net_Flow"] / 1e5
    fig_nf = go.Figure(
        data=[
            go.Bar(
                x=sub.index,
                y=nf_vals,
                marker_color=[SLATE if v >= 0 else CRIMSON for v in nf_vals],
                name="Net Annual Cash Flow (Contributions − Withdrawals)",
                hovertemplate="Year %{x}<br>Net Flow: ₹%{y:+.2f} L Cr<extra></extra>",
            )
        ]
    )
    lay_nf = _base_layout("Net Annual Cash Flow Trajectory (2025–2075, ₹ Lakh Crore)", height=310, presentation=presentation)
    lay_nf["xaxis"]["title"] = "Year"
    lay_nf["yaxis"]["title"] = "Net Flow (₹ Lakh Crore)"
    lay_nf["showlegend"] = False
    fig_nf.update_layout(**lay_nf)
    st.plotly_chart(fig_nf, use_container_width=True, config={"displayModeBar": False})

    # Key milestone accounting ledger table
    render_section_header("Accounting Reconciliation Ledger (Selected Years, ₹ Lakh Crore)", "Closing = Opening + Inflows − Outflows + Investment Income")
    key_yrs = [y for y in [2025, 2026, 2030, 2035, 2039, 2040, 2045, 2050, 2053, 2054, 2057, 2065, 2070] if y in df.index]
    ledger = pd.DataFrame([
        {
            "Year": y,
            "Opening": f"{df.loc[y,'Opening_Corpus']/1e5:.2f}",
            "Inflows": f"{df.loc[y,'Inflow']/1e5:.2f}",
            "Withdrawals": f"{df.loc[y,'Outflow']/1e5:.2f}",
            "Net Flow": f"{df.loc[y,'Net_Flow']/1e5:+.2f}",
            "Coupon Inc.": f"{df.loc[y,'Coupon_Income']/1e5:.2f}",
            "Equity Inc.": f"{df.loc[y,'Equity_Income']/1e5:.2f}",
            "Closing Corpus": f"{df.loc[y,'Closing_Corpus']/1e5:.2f}",
            "Coupon Cash Gap": f"{df.loc[y,'Cash_Gap_CouponOnly']/1e5:+.2f}",
            "Residual": f"{df.loc[y,'Accounting_Residual']:.1e}",
        }
        for y in key_yrs
    ])
    render_institutional_table(ledger, highlight_substring="2040")

    csv_bytes = df.reset_index().to_csv(index=False).encode("utf-8")
    st.download_button("Download Full Annual Cash-Flow Ledger (CSV)", data=csv_bytes, file_name="EPF_LongTerm_Projections_2010_2098.csv", mime="text/csv")

    render_methodology_note(
        "Long-Term Cohort Projections",
        "Cohort inflows begin in 2010 at ₹7,000 crore and grow 11%/yr through 2030, 5% through 2040, 0% through 2050, and −5% thereafter. "
        "Coupon-only liquidity coverage is an aggregate pool approximation (85% weighted accrual yield on average corpus); it is not a "
        "security-level maturity schedule, and unrealized equity MTM gains are not distributable cash.",
    )
