import io
import re

import pytest
from PIL import Image

import app as wastewise
from materials import MATERIALS, STREAMS
from waste.data import CLASSES


@pytest.fixture
def client():
    return wastewise.app.test_client()


def photo(kind="JPEG", size=(300, 200), **options):
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, kind, **options)
    buffer.seek(0)
    return buffer


def send(client, data, name="photo.jpg"):
    return client.post("/", data={"photo": (data, name)})


def fake_answer(monkeypatch, sure):
    probabilities = {"glass": 0.5, "plastic": 0.3, "metal": 0.1, "paper": 0.05, "cardboard": 0.03, "trash": 0.02}
    monkeypatch.setattr(wastewise, "predict_image", lambda *_: {
        "label": "glass", "confidence": 0.5, "sure": sure, "probabilities": probabilities})


def test_every_material_has_a_bin_and_tips():
    assert list(MATERIALS) == CLASSES
    assert all(m["bin"] and len(m["tips"]) == 3 for m in MATERIALS.values())


def test_home_offers_an_upload_and_six_samples(client):
    html = client.get("/").get_data(as_text=True)
    assert 'name="photo"' in html
    assert html.count('href="/sample/') == 6


def test_home_shows_the_guide_the_four_streams_and_the_real_score(client):
    html = client.get("/").get_data(as_text=True)
    assert all(info["examples"] in html for info in MATERIALS.values())
    assert len(STREAMS) == 4 and all(name in html for name, _, _ in STREAMS)
    accuracy = wastewise.metrics["models"][wastewise.arch]["test"]["accuracy"]
    assert f"{accuracy * 100:.1f}%" in html


@pytest.mark.parametrize("name", CLASSES)
def test_every_sample_shows_photo_and_heatmap(client, name):
    response = client.get(f"/sample/{name}")
    assert response.status_code == 200
    assert response.get_data(as_text=True).count("data:image/jpeg;base64,") == 2


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP"])
def test_upload_works_for_common_formats(client, kind):
    response = send(client, photo(kind), f"photo.{kind.lower()}")
    assert response.status_code == 200
    assert "How sure is it?" in response.get_data(as_text=True)


def test_confident_answer_gives_bin_and_tips(client, monkeypatch):
    fake_answer(monkeypatch, sure=True)
    html = send(client, photo()).get_data(as_text=True)
    assert "<h1>Glass</h1>" in html
    assert "Dry waste" in html and "Empty and rinse it." in html


def test_unsure_answer_gives_no_bin(client, monkeypatch):
    fake_answer(monkeypatch, sure=False)
    html = send(client, photo()).get_data(as_text=True)
    assert "<h1>Not sure</h1>" in html
    assert re.search(r"<b>glass</b> or <b>plastic</b>", html)
    assert "Goes in" not in html


def test_bad_uploads_get_a_message(client):
    assert client.post("/").status_code == 400
    response = send(client, io.BytesIO(b"not a photo"), "notes.jpg")
    assert response.status_code == 400
    assert "opened as a photo" in response.get_data(as_text=True).replace("&#39;", "'")


def test_cut_off_photo_gets_a_message(client):
    whole = photo("JPEG", (800, 800)).getvalue()
    assert send(client, io.BytesIO(whole[:len(whole) // 2])).status_code == 400


def test_too_large_upload_gets_a_message(client):
    response = send(client, io.BytesIO(b"0" * (wastewise.MAX_UPLOAD_MB * 1024 * 1024 + 1)))
    assert response.status_code == 413
    assert "over 15 MB" in response.get_data(as_text=True)


def test_sideways_phone_photo_is_turned_upright():
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees", as phones write it
    assert wastewise.open_photo(photo(size=(300, 200), exif=exif)).size == (200, 300)


def test_unknown_sample_is_not_found(client):
    assert client.get("/sample/battery").status_code == 404


def test_results_page_matches_the_saved_metrics(client):
    m = wastewise.metrics
    right = sum(row[i] for i, row in enumerate(m["confusion"]))
    total = sum(map(sum, m["confusion"]))
    accuracy = m["models"][m["chosen_on_validation"]]["test"]["accuracy"]
    assert total == m["images"]["test"]
    assert abs(right / total - accuracy) < 1e-3
    html = client.get("/results").get_data(as_text=True)
    assert f"{right} of {total} right" in html and f"{accuracy * 100:.1f}%" in html
