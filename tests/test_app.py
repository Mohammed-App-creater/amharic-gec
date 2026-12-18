import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("gradio")
from fastapi.testclient import TestClient  # noqa: E402

from app import api  # noqa: E402


class FakeCorrector:
    """Stands in for the model: fixes one homophone and the :: punctuation."""
    def correct(self, text, num_beams=4):
        return text.replace("ሀኪሞች", "ሐኪሞች").replace("::", "።")



@pytest.fixture()
def client():
    api.set_corrector(FakeCorrector())
    return TestClient(api.app)


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_correct_returns_edits(client):
    r = client.post("/api/correct", json={"text": "ሀኪሞች ምክር ሰጡ::"}).json()
    assert r["corrected"] == "ሐኪሞች ምክር ሰጡ።"
    assert {e["label"] for e in r["edits"]} == {"homophone", "punctuation"}


def test_correct_text_unchanged(client):
    r = client.post("/api/correct", json={"text": "ሰላም ነው።"}).json()
    assert r["edits"] == []


def test_too_long_is_rejected(client):
    assert client.post("/api/correct", json={"text": "ሀ" * 5000}).status_code == 400


def test_ui_function(client):
    spans, corrected, table, status = api.ui_correct("ሀኪሞች ሰጡ::")
    assert corrected == "ሐኪሞች ሰጡ።" and len(table) == 2 and "2 corrections" in status


def test_gradio_page_served(client):
    assert client.get("/").status_code == 200
