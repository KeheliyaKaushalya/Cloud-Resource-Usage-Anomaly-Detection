"""Exercise the real model and Streamlit entry point in the project environment."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_public_demo_runtime():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "cloud_demo.py"),
                            default_timeout=120).run()
    assert not app.exception and not app.error
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.metric[0].value in {"Normal", "Anomaly"}
    assert len(app.table) == 1
    app.radio[0].set_value("24-minute batch").run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 24
