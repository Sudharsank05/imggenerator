import pytest
from fastapi.testclient import TestClient
from PIL import Image

import vercel_app
from generator import GenerationError

BODY = {
    "prompt": "a red fox",
    "model": "Z-Image Turbo",
    "size": "Square (1024 × 1024)",
    "steps": 8,
    "seed": 7,
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "owner-token")
    monkeypatch.setenv("APP_PASSWORD", "open sesame")
    return TestClient(vercel_app.app)


@pytest.fixture
def tokens(monkeypatch):
    used = []

    def fake(token, model, prompt, **options):
        used.append(token)
        return Image.new("RGB", (32, 32), "teal")

    monkeypatch.setattr(vercel_app, "generate_image_free", fake)
    monkeypatch.setattr(vercel_app, "generate_image", fake)
    return used


def test_page_and_config(client):
    assert "Text-to-Image Generator" in client.get("/").text
    config = client.get("/api/config")
    assert config.json()["password_enabled"] is True
    assert "owner-token" not in config.text and "open sesame" not in config.text


def test_owner_key_needs_the_password(client, tokens, monkeypatch):
    response = client.post("/api/generate", json=BODY)
    assert response.headers["content-type"] == "image/png"
    client.post("/api/generate", json={**BODY, "hf_token": "visitor-token"})
    client.post("/api/generate", json={**BODY, "password": "open sesame"})
    assert tokens == ["", "visitor-token", "owner-token"]
    wrong = client.post("/api/generate", json={**BODY, "password": "guess"})
    assert wrong.status_code == 401

    monkeypatch.delenv("APP_PASSWORD")
    client.post("/api/generate", json={**BODY, "password": "open sesame"})
    assert tokens[-1] == ""


@pytest.mark.parametrize(
    "change",
    [
        {"model": "nope"},
        {"steps": 50},
        {"model": "Qwen-Image"},  # not on the free service
        {"free": False},  # needs a token
    ],
)
def test_bad_requests_are_rejected(client, tokens, change):
    assert client.post("/api/generate", json={**BODY, **change}).status_code == 400
    assert tokens == []


def test_errors_are_readable(client, monkeypatch):
    def fail(*args, **kwargs):
        raise GenerationError("Quota used up.")

    monkeypatch.setattr(vercel_app, "generate_image_free", fail)
    response = client.post("/api/generate", json=BODY)
    assert response.status_code == 502
    assert response.json()["detail"] == "Quota used up."
