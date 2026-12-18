import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("gradio")
from fastapi.testclient import TestClient  # noqa: E402

from app import api  # noqa: E402


class FakeCorrector:
    """Stands in for the model: fixes one homophone and the :: punctuation."""
    def correct(self, text, num_beams=4):
        return text.replace("ሀኪሞች", "ሐኪሞች").replace("::", "።")



