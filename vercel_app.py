"""Web version of the generator, made for Vercel. app.py is the Streamlit version."""

import os
import secrets
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from generator import (
    MAX_SEED,
    MODELS,
    SIZES,
    STYLES,
    GenerationError,
    build_prompt,
    generate_image,
    generate_image_free,
    to_png,
)
from prompt_enhancer import EnhanceError, enhance_prompt

PAGE = Path(__file__).parent / "templates" / "index.html"

app = FastAPI(title="Text-to-Image Generator", docs_url=None, redoc_url=None)


class EnhanceRequest(BaseModel):
    prompt: str = Field(max_length=2000)
    groq_key: str = Field("", max_length=300)
    password: str = Field("", max_length=300)


class GenerateRequest(BaseModel):
    prompt: str = Field(max_length=4000)
    model: str
    style: str = "None"
    size: str
    steps: int = Field(ge=1, le=50)
    seed: int = Field(ge=0, le=MAX_SEED)
    free: bool = True
    guidance: float | None = Field(None, ge=1, le=15)
    negative_prompt: str = Field("", max_length=1000)
    hf_token: str = Field("", max_length=300)
    password: str = Field("", max_length=300)


def pick_key(visitor_key: str, password: str, env_name: str) -> str:
    """Use the visitor's key, or the owner's key if the password is right.

    The site is public, so the owner's keys are never used without APP_PASSWORD.
    """
    if visitor_key.strip():
        return visitor_key.strip()
    expected = os.getenv("APP_PASSWORD", "")
    if not password or not expected:
        return ""
    if not secrets.compare_digest(password.encode(), expected.encode()):
        raise HTTPException(401, "The site password is wrong.")
    return os.getenv(env_name, "").strip()


@app.exception_handler(GenerationError)
@app.exception_handler(EnhanceError)
def show_error(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=502)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return PAGE.read_text(encoding="utf-8")


@app.get("/api/config")
def config() -> dict:
    return {
        "models": {
            name: {
                "description": model.description,
                "steps": model.default_steps,
                "max_steps": model.max_steps,
                "guidance": model.default_guidance,
                "negative_prompt": model.negative_prompt,
                "free": model.space is not None,
            }
            for name, model in MODELS.items()
        },
        "styles": list(STYLES),
        "sizes": list(SIZES),
        "max_seed": MAX_SEED,
        "password_enabled": bool(os.getenv("APP_PASSWORD")),
    }


@app.post("/api/enhance")
def enhance(body: EnhanceRequest) -> dict:
    prompt = build_prompt(body.prompt)
    key = pick_key(body.groq_key, body.password, "GROQ_API_KEY")
    return {"prompt": enhance_prompt(key, prompt)}


@app.post("/api/generate")
def generate(body: GenerateRequest) -> Response:
    model = MODELS.get(body.model)
    if model is None or body.size not in SIZES or body.style not in STYLES:
        raise HTTPException(400, "Unknown model, size or style.")
    if body.steps > model.max_steps:
        raise HTTPException(400, f"This model allows at most {model.max_steps} steps.")
    if body.free and not model.space:
        raise HTTPException(400, "This model is not available on the free service.")

    prompt = build_prompt(body.prompt, body.style)
    token = pick_key(body.hf_token, body.password, "HF_TOKEN")
    options = {"size": SIZES[body.size], "steps": body.steps, "seed": body.seed}
    if body.free:
        image = generate_image_free(token, model, prompt, **options)
    else:
        if not token:
            raise HTTPException(400, "Add your Hugging Face token first.")
        image = generate_image(
            token,
            model,
            prompt,
            guidance=body.guidance,
            negative_prompt=body.negative_prompt,
            **options,
        )
    return Response(
        to_png(image), media_type="image/png", headers={"Cache-Control": "no-store"}
    )
