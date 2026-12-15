"""The dashboard builds without errors (needs app/assets/checkpoint.pt and torchvision's EfficientNet weights).

    python -m pytest tests -q
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.mark.skipif(not (ROOT / "app" / "assets" / "checkpoint.pt").exists(), reason="no checkpoint")
def test_dashboard_builds():
    spec = importlib.util.spec_from_file_location("secondlook_app", ROOT / "app" / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)                        # builds the Blocks; launch() is behind __main__
    assert module.demo is not None


def test_checker_answers_a_sentence():
    if not (ROOT / "app" / "assets" / "checkpoint.pt").exists():
        pytest.skip("no checkpoint")
    from PIL import Image
    from src.infer import SecondLook
    photo = next((ROOT / "app" / "game").glob("*.jpg"), None)
    if photo is None:
        pytest.skip("no game photos")
    out = SecondLook(ROOT / "app" / "assets").check(Image.open(photo), "A dog on a bed. A cat on a chair.")
    assert len(out["sentences"]) == 2
    assert all(s["answer"] in {"warn", "read aloud", "not sure"} for s in out["sentences"])
