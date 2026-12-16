"""Shared institutional layout components: left navigation rail, compact top status bar,
KPI strips, section headers, and presentation-mode controls.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import html
import streamlit as st

NAV_ITEMS = [
    "1. Executive Overview",
    "2. Allocation Simulator",
    "3. Portfolio Comparison",
    "4. Long-Term Projections",
    "5. Risk & Stress Testing",
    "6. Member Sustainability",
    "7. Equalisation Reserve",
    "8. Research & Methodology",
]


def inject_custom_css() -> None:
    css_path = Path(__file__).resolve().parent.parent / "styles" / "custom.css"
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar() -> Tuple[str, bool]:
    """Render permanent left institutional navigation panel and return `(active_page, presentation_mode)`."""
    with st.sidebar:
        st.markdown(
            """
            <div class="epfo-brand">
                <div class="epfo-brand-kicker">EPFO</div>
                <div class="epfo-brand-title">PORTFOLIO INTELLIGENCE</div>
                <div class="epfo-brand-sub">Investment Strategy &amp; Risk Analytics</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active_page = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            index=NAV_ITEMS.index(st.session_state.get("active_page", NAV_ITEMS[0])),
            key="nav_radio",
        )
        st.session_state["active_page"] = active_page

        st.markdown('<div style="border-top:1px solid #EAE7E5;margin:0.9rem 0 0.75rem 0;"></div>', unsafe_allow_html=True)

        # Presentation mode switch for conference-room displays
        pres = st.toggle(
            "Board Presentation Mode",
            value=st.session_state.get("presentation_mode", False),
            help="Enlarges charts, hides secondary parameter drawers, and optimises layout for conference-room projection.",
            key="pres_toggle",
        )
        st.session_state["presentation_mode"] = pres

        # Saved session scenarios tray
        saved = st.session_state.get("saved_scenarios", [])
        st.markdown(
            f'<div style="margin-top:0.85rem;font-size:0.68rem;font-weight:600;text-transform:uppercase;letter-spacing:0.09em;color:#777777;">Saved Session Scenarios ({len(saved)})</div>',
            unsafe_allow_html=True,
        )
        if not saved:
            st.markdown(
                '<div style="font-size:0.74rem;color:#777777;margin-top:0.25rem;line-height:1.4;">Save custom runs from Allocation Simulator to compare side by side.</div>',
                unsafe_allow_html=True,
            )
        else:
            for item in saved[-5:]:
                st.markdown(
                    f'<div style="font-size:0.75rem;padding:0.32rem 0.5rem;margin-top:0.25rem;background:#FAFAF8;border:1px solid #EAE7E5;border-left:2px solid #A6192E;border-radius:2px;">'
                    f'<b>{html.escape(item["name"])}</b><br>'
                    f'<span style="color:#777777;">IRR {item["mean_irr"]*100:.2f}% · MDD95 {item["mdd_p95"]*100:.1f}%</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown(
            """
            <div style="margin-top:1.3rem;padding-top:0.75rem;border-top:1px solid #EAE7E5;font-size:0.69rem;color:#777777;line-height:1.45;">
                <b>Cut-Off:</b> 31 Aug 2026 (Zero Look-Ahead)<br>
                <b>Equity Model:</b> 2-State MS-t (ν = 9.29)<br>
                <b>Rebalancing:</b> Dynamic Gradual (±1.5%)<br>
                <b>Grid:</b> Settings S1–S16 (S17 Removed)
            </div>
            """,
            unsafe_allow_html=True,
        )

    return active_page, pres


def render_topbar(
    model_version: str,
    active_scenario: str,
    is_baseline_method: bool,
    sim_status: str = "Validated",
    pdf_bytes: Optional[bytes] = None,
    on_generate_pdf=None,
) -> None:
    """Compact institutional top bar displaying metadata, model status, and quick PDF export."""
    pill_cls = "epfo-status-pill" if is_baseline_method else "epfo-status-pill extension"
    pill_lbl = sim_status if is_baseline_method else f"{sim_status} · Extension Active"

    col_meta, col_btn = st.columns([5.2, 1.3], vertical_alignment="center")
    with col_meta:
        st.markdown(
            f"""
            <div class="epfo-topbar" style="margin-bottom:0.4rem;">
                <div class="epfo-topbar-group">
                    <div class="epfo-topbar-item">
                        <span class="epfo-topbar-label">Simulation Date</span>
                        <span class="epfo-topbar-val">{date.today().strftime('%d %b %Y')}</span>
                    </div>
                    <div class="epfo-topbar-item">
                        <span class="epfo-topbar-label">Model Version</span>
                        <span class="epfo-topbar-val">{html.escape(model_version)}</span>
                    </div>
                    <div class="epfo-topbar-item">
                        <span class="epfo-topbar-label">Active Scenario</span>
                        <span class="epfo-topbar-val">{html.escape(active_scenario)}</span>
                    </div>
                </div>
                <div class="{pill_cls}"><span class="epfo-status-dot"></span>{html.escape(pill_lbl)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_btn:
        if pdf_bytes is not None:
            st.download_button(
                "Export Board PDF",
                data=pdf_bytes,
                file_name=f"EPFO_Board_Investment_Report_{date.today().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
                use_container_width=True,
                key=f"dl_pdf_top_{st.session_state.get('active_page','x')}",
            )
        elif on_generate_pdf is not None:
            if st.button("Prepare Board PDF", use_container_width=True, type="secondary", key=f"prep_pdf_{st.session_state.get('active_page','x')}"):
                on_generate_pdf()
                st.rerun()


def render_page_header(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="epfo-page-header">
            <div class="epfo-page-kicker">{html.escape(kicker)}</div>
            <h1 class="epfo-page-title">{html.escape(title)}</h1>
            <div class="epfo-page-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, note: str = "") -> None:
    note_html = f'<span class="epfo-sec-note">{html.escape(note)}</span>' if note else ""
    st.markdown(
        f'<div class="epfo-sec-head"><span class="epfo-sec-title">{html.escape(title)}</span>{note_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: List[Dict], cols: int = 4) -> None:
    """Render minimalist institutional KPI cards.

    Each item dict accepts: `label`, `value`, `sub` (optional), `emphasis` (bool, optional).
    """
    cls = f"epfo-kpi-grid cols-{cols}" if cols in (3, 5) else "epfo-kpi-grid"
    cards = []
    for it in items:
        e_cls = " emphasis" if it.get("emphasis") else ""
        sub_html = f'<div class="epfo-kpi-sub">{it["sub"]}</div>' if it.get("sub") else ""
        cards.append(
            f'<div class="epfo-kpi-card{e_cls}">'
            f'<div class="epfo-kpi-label">{html.escape(str(it["label"]))}</div>'
            f'<div class="epfo-kpi-value">{html.escape(str(it["value"]))}</div>'
            f"{sub_html}</div>"
        )
    st.markdown(f'<div class="{cls}">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_methodology_note(title: str, body: str) -> None:
    with st.expander(f"Methodology & Assumptions — {title}", expanded=False):
        st.markdown(f'<div style="font-size:0.82rem;color:#3D3D3D;line-height:1.55;">{body}</div>', unsafe_allow_html=True)
