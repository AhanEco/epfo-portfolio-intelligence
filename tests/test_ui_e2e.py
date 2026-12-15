"""End-to-end Streamlit AppTest verification covering all 8 pages, live forms, and PDF export."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")


def test_all_eight_pages_render_and_interact_cleanly():
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    at.run()
    assert not at.exception, f"Executive Overview exception: {at.exception}"

    # 1. Executive Overview rendered
    assert any("Executive Overview" in m.value for m in at.markdown)

    # 2. Navigate to Allocation Simulator, verify live auto-balanced debt split & edge bounds
    at.sidebar.radio[0].set_value("2. Allocation Simulator").run()
    assert not at.exception, f"Allocation Simulator initial load exception: {at.exception}"

    # Click 11% / 89% benchmark preset -> Equity 11%, Total Debt 89% (G-Sec/SDL 69%, Corporate AAA 20%)
    btn_11 = [b for b in at.button if "11% / 89%" in b.label][0]
    btn_11.click().run()
    assert not at.exception, f"Preset 11% click exception: {at.exception}"
    assert any("G-Sec / SDL (Auto):</strong> 69%" in m.value and "Corporate AAA:</strong> 20%" in m.value for m in at.markdown)

    # Test high-equity clamping (90% Equity -> Corporate clamps to 10%, 100% Equity -> disabled Corporate slider cleanly)
    at.slider(key="sim_eq_pct").set_value(90).run()
    assert not at.exception, f"90% Equity clamping exception: {at.exception}"
    assert at.session_state["sim_corp_pct"] == 10
    at.slider(key="sim_eq_pct").set_value(100).run()
    assert not at.exception, f"100% Equity edge case exception: {at.exception}"

    # Click 25% / 75% quick-selection preset
    btn_25 = [b for b in at.button if "25% / 75%" in b.label][0]
    btn_25.click().run()
    assert not at.exception, f"Preset 25% click exception: {at.exception}"

    # Click RUN SIMULATION button
    at.button(key="run_allocation_sim_btn").click().run()
    assert not at.exception, f"RUN SIMULATION exception: {at.exception}"
    assert abs(at.session_state["active_sim_result"].equity_weight - 0.25) < 1e-6

    # Save scenario to session
    save_btn = [b for b in at.button if "Save Scenario to Session" in b.label][0]
    save_btn.click().run()
    assert not at.exception
    assert len(at.session_state["saved_scenarios"]) >= 1

    # Run Gradual Equity Transition form
    at.button(key="FormSubmitter:transition_form-RUN TRANSITION COMPARISON").click().run()
    assert not at.exception, f"Transition form exception: {at.exception}"

    # 3. Portfolio Comparison
    at.sidebar.radio[0].set_value("3. Portfolio Comparison").run()
    assert not at.exception, f"Portfolio Comparison exception: {at.exception}"
    assert len(at.session_state["cmp_results"]) == 6

    # 4. Long-Term Projections
    at.sidebar.radio[0].set_value("4. Long-Term Projections").run()
    assert not at.exception, f"Long-Term Projections exception: {at.exception}"
    assert any("RECONCILED" in m.value for m in at.markdown)

    # 5. Risk & Stress Testing
    at.sidebar.radio[0].set_value("5. Risk & Stress Testing").run()
    assert not at.exception, f"Risk & Stress Testing exception: {at.exception}"

    # 6. Member Sustainability
    at.sidebar.radio[0].set_value("6. Member Sustainability").run()
    assert not at.exception, f"Member Sustainability exception: {at.exception}"

    # 7. Equalisation Reserve
    at.sidebar.radio[0].set_value("7. Equalisation Reserve").run()
    assert not at.exception, f"Equalisation Reserve exception: {at.exception}"
    assert any("Policy Status Notice" in m.value for m in at.markdown)

    # 8. Research & Methodology + Board PDF generation
    at.sidebar.radio[0].set_value("8. Research & Methodology").run()
    assert not at.exception, f"Research & Methodology exception: {at.exception}"

    # Toggle Presentation Mode on & off
    at.sidebar.toggle[0].set_value(True).run()
    assert not at.exception
    at.sidebar.toggle[0].set_value(False).run()
    assert not at.exception

    # Click Prepare Board PDF button and confirm PDF bytes generated
    prep_btns = [b for b in at.button if "Prepare Board PDF" in b.label]
    assert len(prep_btns) == 1
    prep_btns[0].click().run()
    assert not at.exception, f"Board PDF generation exception: {at.exception}"
    assert at.session_state["board_pdf_bytes"][:4] == b"%PDF"
