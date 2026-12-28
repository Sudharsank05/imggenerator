"""These tests replace the Hugging Face and Groq clients, so they need no key or network."""

from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

import pytest
from gradio_client.exceptions import AppError
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image
from streamlit.testing.v1 import AppTest

import generator
import prompt_enhancer
from generator import MAX_SEED, MODELS, GenerationError

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def calls(monkeypatch):
    made = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def text_to_image(self, prompt, **options):
            made.append({"prompt": prompt, **options})
            return Image.new("RGB", (32, 32), "teal")

    monkeypatch.setattr(generator, "InferenceClient", FakeClient)
    return made


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    app = AppTest.from_file(APP).run()
    return app.selectbox[0].select("Inference Providers (uses credits)").run()


@pytest.fixture
def free_app(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    return AppTest.from_file(APP).run()


@pytest.fixture
def space_calls(monkeypatch, tmp_path):
    made = []
    Image.new("RGB", (32, 32), "teal").save(tmp_path / "out.webp")

    class FakeSpace:
        def __init__(self, space, token=None, **kwargs):
            self.space, self.token = space, token

        def submit(self, **options):
            made.append({"space": self.space, "token": self.token, **options})
            return SimpleNamespace(
                result=lambda timeout: (str(tmp_path / "out.webp"), options["seed"])
            )

    monkeypatch.setattr(generator, "Client", FakeSpace)
    return made


def fake_groq(monkeypatch, reply=None, error=None):
    def create(**kwargs):
        if error:
            raise error
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    completions = SimpleNamespace(create=create)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(prompt_enhancer, "Groq", lambda **kwargs: client)


def fail_with(monkeypatch, status):
    class FailingClient:
        def __init__(self, **kwargs):
            pass

        def text_to_image(self, prompt, **options):
            error = HfHubHTTPError.__new__(HfHubHTTPError)
            error.response = SimpleNamespace(status_code=status)
            raise error

    monkeypatch.setattr(generator, "InferenceClient", FailingClient)


def test_prompt_and_seeds():
    assert generator.build_prompt(" a cat ") == "a cat"
    assert generator.build_prompt("a cat", "Anime").startswith("a cat, anime")
    with pytest.raises(GenerationError):
        generator.build_prompt("  ")
    assert generator.pick_seeds(3, 7) == [7, 8, 9]
    assert generator.pick_seeds(2, MAX_SEED) == [MAX_SEED, 0]


def test_only_supported_options_are_sent(calls):
    for name in ("FLUX.1 Schnell", "Stable Diffusion XL"):
        generator.generate_image(
            "t", MODELS[name], "a cat", size=(1344, 768), steps=4, seed=1,
            guidance=5.0, negative_prompt="blurry",
        )
    flux, sdxl = calls
    assert (flux["width"], flux["height"]) == (1344, 768)
    assert "guidance_scale" not in flux and "negative_prompt" not in flux
    assert sdxl["guidance_scale"] == 5.0 and sdxl["negative_prompt"] == "blurry"


def test_app_generates_batch_and_keeps_history(app, calls):
    app.slider[0].set_value(2)
    app.text_area[0].input("a red fox")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(calls) == 2
    assert calls[0]["seed"] != calls[1]["seed"]
    assert len(app.session_state.history) == 2


def test_app_works_with_every_model(app, calls):
    for name, model in MODELS.items():
        app.selectbox[1].select(name).run()
        app.text_area[0].input("a red fox")
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert calls[-1]["model"] == model.repo_id
        assert calls[-1]["num_inference_steps"] == model.default_steps


def test_app_reports_empty_prompt(app, calls):
    app.button[0].click().run()
    assert "enter a prompt" in app.error[0].value
    assert calls == []


@pytest.mark.parametrize("status, text", [(401, "invalid"), (402, "credits"), (503, "problems")])
def test_app_explains_api_errors(app, monkeypatch, status, text):
    fail_with(monkeypatch, status)
    app.text_area[0].input("a red fox")
    app.button[0].click().run()
    assert text in app.error[0].value
    assert not app.exception


def test_free_service_works_without_token(free_app, space_calls):
    free_models = [name for name, model in MODELS.items() if model.space]
    assert free_app.selectbox[1].options == free_models
    for name in free_models:
        free_app.selectbox[1].select(name).run()
        free_app.text_area[0].input("a red fox")
        free_app.button[0].click().run()
        assert not free_app.exception and not free_app.error
        assert space_calls[-1]["space"] == MODELS[name].space
        assert space_calls[-1]["token"] is None
        assert space_calls[-1]["randomize_seed"] is False


@pytest.mark.parametrize(
    "error, text",
    [
        (AppError("You have exceeded your ZeroGPU quota"), "daily GPU quota is used up"),
        (CancelledError(), "without giving a reason"),
    ],
)
def test_free_service_explains_errors(free_app, monkeypatch, error, text):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(generator, "Client", fail)
    free_app.text_area[0].input("a red fox")
    free_app.button[0].click().run()
    assert text in free_app.error[0].value


def test_groq_improves_prompt(free_app, space_calls, monkeypatch):
    fake_groq(monkeypatch, reply=' "a red fox in deep snow" ')
    free_app.toggle[0].set_value(True).run()
    free_app.text_area[0].input("a red fox")
    free_app.button[0].click().run()
    assert space_calls[0]["prompt"] == "a red fox in deep snow"


def test_groq_failure_falls_back_to_original_prompt(free_app, space_calls, monkeypatch):
    fake_groq(monkeypatch, error=RuntimeError("down"))
    free_app.toggle[0].set_value(True).run()
    free_app.text_area[0].input("a red fox")
    free_app.button[0].click().run()
    assert "original prompt" in free_app.warning[0].value
    assert space_calls[0]["prompt"] == "a red fox"
