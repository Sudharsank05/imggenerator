"""Text-to-image generation through Hugging Face.

Two services are supported:
- free Spaces, which use a daily GPU quota
- Inference Providers, which use account credits
"""

import io
import random
import tempfile
from concurrent.futures import CancelledError
from concurrent.futures import TimeoutError as JobTimeoutError
from dataclasses import dataclass

from gradio_client import Client
from gradio_client.exceptions import AppError, AuthenticationError
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError
from PIL import Image

MAX_SEED = 2**31 - 1
TIMEOUT_SECONDS = 180


@dataclass(frozen=True)
class Model:
    repo_id: str
    description: str
    default_steps: int
    max_steps: int
    # None means the model does not use guidance, so the setting is not sent.
    default_guidance: float | None = None
    negative_prompt: bool = False
    # A public Space that runs this model for free, and its API endpoint.
    space: str | None = None
    space_endpoint: str | None = None


MODELS = {
    "FLUX.1 Schnell": Model(
        "black-forest-labs/FLUX.1-schnell", "Fast, good for trying out ideas", 4, 8,
        space="black-forest-labs/FLUX.1-schnell", space_endpoint="/infer",
    ),
    "Z-Image Turbo": Model(
        "Tongyi-MAI/Z-Image-Turbo", "Fast and photorealistic", 8, 12,
        space="mrfakename/Z-Image-Turbo", space_endpoint="/generate_image",
    ),
    "FLUX.1 Dev": Model(
        "black-forest-labs/FLUX.1-dev",
        "Higher detail, slower (non-commercial licence)",
        28,
        50,
        default_guidance=3.5,
    ),
    "Qwen-Image": Model(
        "Qwen/Qwen-Image", "Good at writing text inside images", 30, 50
    ),
    "Stable Diffusion XL": Model(
        "stabilityai/stable-diffusion-xl-base-1.0",
        "Classic model, supports negative prompts",
        30,
        50,
        default_guidance=7.0,
        negative_prompt=True,
    ),
}

STYLES = {
    "None": "",
    "Photorealistic": "photorealistic, natural lighting, sharp focus, 50mm photograph",
    "Digital art": "digital art, vibrant colors, highly detailed illustration",
    "Anime": "anime style, clean line art, cel shading",
    "Oil painting": "oil painting, visible brush strokes, rich texture",
    "Watercolor": "watercolor painting, soft washes, paper texture",
    "3D render": "3D render, soft studio lighting, octane render",
    "Pixel art": "pixel art, 16-bit retro game style",
}

SIZES = {
    "Square (1024 × 1024)": (1024, 1024),
    "Landscape (1344 × 768)": (1344, 768),
    "Portrait (768 × 1344)": (768, 1344),
}


class GenerationError(Exception):
    """A failure with a message that can be shown to the user."""


def build_prompt(prompt: str, style: str = "None") -> str:
    prompt = prompt.strip()
    if not prompt:
        raise GenerationError("Please enter a prompt first.")
    suffix = STYLES[style]
    return f"{prompt}, {suffix}" if suffix else prompt


def pick_seeds(count: int, seed: int | None = None) -> list[int]:
    """One seed per image. A fixed seed gives a repeatable, consecutive batch."""
    if seed is None:
        return [random.randint(0, MAX_SEED) for _ in range(count)]
    return [(seed + i) % (MAX_SEED + 1) for i in range(count)]


def generate_image(
    token: str,
    model: Model,
    prompt: str,
    *,
    size: tuple[int, int],
    steps: int,
    seed: int,
    guidance: float | None = None,
    negative_prompt: str = "",
) -> Image.Image:
    width, height = size
    options = {
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "seed": seed,
    }
    if model.default_guidance is not None and guidance is not None:
        options["guidance_scale"] = guidance
    if model.negative_prompt and negative_prompt.strip():
        options["negative_prompt"] = negative_prompt.strip()

    try:
        # "auto" uses the first live provider in the account's preference order.
        client = InferenceClient(provider="auto", api_key=token, timeout=TIMEOUT_SECONDS)
        return client.text_to_image(prompt, model=model.repo_id, **options)
    except InferenceTimeoutError as error:
        raise GenerationError(
            "The model took too long to respond. Please try again."
        ) from error
    except HfHubHTTPError as error:
        status = error.response.status_code if error.response is not None else None
        raise GenerationError(explain_status(status)) from error
    except Exception as error:
        raise GenerationError(
            f"Could not generate the image ({type(error).__name__}). "
            "Check your connection, or try another model."
        ) from error


def generate_image_free(
    token: str,
    model: Model,
    prompt: str,
    *,
    size: tuple[int, int],
    steps: int,
    seed: int,
) -> Image.Image:
    """Generate on a public Space. A token is optional but raises the daily quota."""
    width, height = size
    try:
        with tempfile.TemporaryDirectory() as folder:
            client = Client(
                model.space, token=token or None, verbose=False, download_files=folder
            )
            job = client.submit(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                seed=seed,
                randomize_seed=False,
                api_name=model.space_endpoint,
            )
            path, _seed = job.result(timeout=TIMEOUT_SECONDS)
            with Image.open(path) as image:
                return image.convert("RGB")
    except JobTimeoutError as error:
        raise GenerationError(
            "The free service is busy and took too long. Please try again later."
        ) from error
    except CancelledError as error:
        # Some Spaces end a failed job without saying why.
        raise GenerationError(
            "The free service stopped without giving a reason. Your daily quota may be "
            "used up, or the Space may be having problems. Try the other model, or add "
            "a Hugging Face token for a larger quota."
        ) from error
    except AuthenticationError as error:
        raise GenerationError(explain_status(401)) from error
    except AppError as error:
        if "quota" in str(error).lower():
            raise GenerationError(
                "Your free daily GPU quota is used up. It resets 24 hours after "
                "your first use. Adding a Hugging Face token gives a larger quota."
            ) from error
        raise GenerationError(f"The free service reported: {error}") from error
    except Exception as error:
        raise GenerationError(
            f"Could not reach the free service ({type(error).__name__}). "
            "Try again later, or pick the other model."
        ) from error


def explain_status(status: int | None) -> str:
    messages = {
        400: "The provider rejected this request. Try other settings or another prompt.",
        401: "Your Hugging Face token is invalid or expired.",
        402: "Your Hugging Face inference credits are used up. "
        "See https://huggingface.co/settings/billing",
        403: "Your token is not allowed to do this. Enable "
        "'Make calls to Inference Providers' on the token.",
        404: "This model is not available right now. Please pick another one.",
        422: "The provider rejected this request. Try other settings or another prompt.",
        429: "Too many requests. Wait a moment and try again.",
    }
    if status in messages:
        return messages[status]
    if status is not None and status >= 500:
        return "The model provider is having problems. Try again or pick another model."
    return f"Hugging Face returned an unexpected error (status {status})."


def to_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
