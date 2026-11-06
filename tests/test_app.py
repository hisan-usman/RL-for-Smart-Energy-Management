from pathlib import Path

import pytest


def test_dashboard_modes_render_without_exception():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
    assert len(app.exception) == 0
    if not (root / "artifacts/benchmark/manifest.json").exists():
        return
    assert len(app.metric) == 3
    app.sidebar.radio[0].set_value("Battery sandbox").run()
    assert len(app.exception) == 0
    app.slider[0].set_value(12.0).run()
    assert len(app.exception) == 0
    app.sidebar.radio[0].set_value("Method and provenance").run()
    assert len(app.exception) == 0
