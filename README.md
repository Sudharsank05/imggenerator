# Text-to-Image Generator

Type a description and get an image back. Built with Streamlit,
Hugging Face image models and Groq. The models run on hosted servers, so you don't need a GPU.

## Features

- Two image services: free Hugging Face Spaces, or
  [Inference Providers](https://huggingface.co/docs/inference-providers), which use credits
- Optional prompt improvement with a Groq language model
- Two models on the free service: FLUX.1 Schnell and Z-Image Turbo
- Five models with credits: FLUX.1 Schnell, Z-Image Turbo, FLUX.1 Dev, Qwen-Image, Stable Diffusion XL
- Style presets, and square, landscape or portrait sizes
- Up to 4 images at a time
- Control over steps, guidance, seed and negative prompt, where the model supports them
- PNG download, and a history of the last 20 images in the session

## Setup

Needs Python 3.10 or newer.

```bash
git clone https://github.com/Sudharsank05/text-to-image-generator.git
cd text-to-image-generator
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a [Hugging Face token](https://huggingface.co/settings/tokens) with the
**Make calls to Inference Providers** permission. Copy `.env.example` to `.env`
and paste the token there:

```
HF_TOKEN=your_token_here
GROQ_API_KEY=your_groq_key_here
```

- `HF_TOKEN` is optional for the free service, but gives a larger daily quota.
- `GROQ_API_KEY` is only needed for **Improve my prompt with Groq**. Create one in the
  [Groq console](https://console.groq.com/keys). Groq writes the prompt; it does not
  create the image.

You can also leave them out and enter them in the app's sidebar.

## Run

```bash
streamlit run app.py
```

## Deploy to Vercel

Vercel's functions don't suit Streamlit, which needs a server that keeps running. The
repo therefore includes a web version, `vercel_app.py`, with the same models and
Groq option.

1. Sign in to [Vercel](https://vercel.com/new) with GitHub and import this repository.
2. Keep the detected settings and select **Deploy**.

Visitors enter their own keys, so no environment variables are needed. To use your own
keys on the site, add these in the Vercel project's **Settings → Environment Variables**
and redeploy:

| Variable | Value |
|---|---|
| `HF_TOKEN` | Your Hugging Face token |
| `GROQ_API_KEY` | Your Groq key |
| `APP_PASSWORD` | A long password. Your keys are used only when it is entered. |

To run the web version on your computer:

```bash
pip install -r requirements-dev.txt
uvicorn vercel_app:app --reload
```

## Cost

The free service uses Hugging Face's
[ZeroGPU quota](https://huggingface.co/docs/hub/spaces-zerogpu): about 5 minutes of GPU
time a day with a free account, or 2 minutes without a token. The Spaces are public
and run by other people, so they can be busy, change or go offline.

With Inference Providers, each image uses credits from your account. See your
[billing page](https://huggingface.co/settings/billing) for the balance. If you
deploy the Streamlit app publicly with your keys set, every visitor spends your quota
and credits.
Leave them unset to have visitors enter their own.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `vercel_app.py`, `templates/` | Web version for Vercel |
| `generator.py` | Models, styles and the Hugging Face calls |
| `prompt_enhancer.py` | Prompt improvement with Groq |
| `tests/` | Tests, which need no token or network |

To add a model, add an entry to `MODELS` in `generator.py`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```
