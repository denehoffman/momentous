import runpy
from pathlib import Path

import laddu as ld


def test_polarized_demo_builds_model() -> None:
    demo_path = Path(__file__).resolve().parents[1] / "scripts" / "demo.py"
    demo = runpy.run_path(str(demo_path))
    assert isinstance(demo["event_model"](polarized=True), ld.Model)
