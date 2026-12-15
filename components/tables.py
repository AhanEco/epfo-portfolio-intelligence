"""Institutional tabular rendering utilities with right-aligned tabular numerals."""

from __future__ import annotations

from typing import Optional, List
import html
import pandas as pd
import streamlit as st


def render_institutional_table(
    df: pd.DataFrame,
    highlight_substring: Optional[str] = None,
    left_align_cols: Optional[List[int]] = None,
    caption: Optional[str] = None,
) -> None:
    """Render a DataFrame as a clean, bespoke institutional HTML table."""
    left_cols = set(left_align_cols if left_align_cols is not None else [0])
    cols = list(df.columns)

    head_cells = []
    for idx, c in enumerate(cols):
        align = "left" if idx in left_cols else "right"
        head_cells.append(f'<th style="text-align:{align};">{html.escape(str(c))}</th>')

    body_rows = []
    for _, row in df.iterrows():
        first_val = str(row.iloc[0])
        is_hl = bool(highlight_substring and highlight_substring.lower() in first_val.lower())
        tr_cls = ' class="row-highlight"' if is_hl else ""
        tds = []
        for idx, c in enumerate(cols):
            val = row[c]
            val_str = "Unavailable" if pd.isna(val) else str(val)
            align = "left" if idx in left_cols else "right"
            if c.lower() == "status":
                if val_str.upper() == "VERIFIED":
                    cell_html = '<span class="badge-verified">VERIFIED</span>'
                else:
                    cell_html = f'<span class="badge-disclosed">{html.escape(val_str.upper())}</span>'
            else:
                cell_html = html.escape(val_str)
            tds.append(f'<td style="text-align:{align};">{cell_html}</td>')
        body_rows.append(f"<tr{tr_cls}>{''.join(tds)}</tr>")

    table_html = (
        '<div class="epfo-table-wrap">'
        '<table class="epfo-table">'
        f"<thead><tr>{''.join(head_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div style="font-size:0.73rem;color:#777777;margin-top:-0.5rem;margin-bottom:0.85rem;">{html.escape(caption)}</div>', unsafe_allow_html=True)
