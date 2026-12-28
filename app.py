"""Streamlit interface for the text-to-image generator."""

import os

import streamlit as st
from dotenv import load_dotenv

from generator import (
    MAX_SEED,
    MODELS,
    SIZES,
    STYLES,
    GenerationError,
    build_prompt,
    generate_image,
    generate_image_free,
    pick_seeds,
    to_png,
)
from prompt_enhancer import EnhanceError, enhance_prompt

MAX_HISTORY = 20
FREE = "Free (Hugging Face Spaces)"
CREDITS = "Inference Providers (uses credits)"

load_dotenv()
st.set_page_config(page_title="Text-to-Image Generator", page_icon="🎨", layout="wide")
st.session_state.setdefault("history", [])  # newest first


def show_image(item: dict, key: str) -> None:
    st.image(item["png"], width="stretch")
    st.caption(f"{item['prompt']}  \n{item['model']} · seed {item['seed']}")
    st.download_button(
        "Download PNG",
        item["png"],
        file_name=f"image-{item['seed']}.png",
        mime="image/png",
        key=key,
        on_click="ignore",
    )


with st.sidebar:
    st.header("Settings")
    service = st.selectbox(
        "Image service",
        [FREE, CREDITS],
        help="Free uses a daily GPU quota. Inference Providers uses account credits.",
    )
    free = service == FREE
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        token = st.text_input(
            "Hugging Face token (optional)" if free else "Hugging Face token",
            type="password",
            help="Used only for this session. Set HF_TOKEN in .env to skip this.",
        ).strip()
        st.caption("[Create a token](https://huggingface.co/settings/tokens)")

    model_name = st.selectbox(
        "Model", [name for name, m in MODELS.items() if m.space or not free]
    )
    model = MODELS[model_name]
    st.caption(model.description)

    style = st.selectbox("Style", list(STYLES))
    size_name = st.selectbox("Size", list(SIZES))
    count = st.slider("Number of images", 1, 4, 1, help="Each image uses quota or credits.")

    improve = st.toggle(
        "Improve my prompt with Groq",
        help="Groq rewrites a short prompt with more visual detail.",
    )
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if improve and not groq_key:
        groq_key = st.text_input("Groq API key", type="password").strip()
        st.caption("[Create a key](https://console.groq.com/keys)")

    with st.expander("Advanced"):
        # Keys include the model so each model starts from its own defaults.
        steps = st.slider(
            "Steps", 1, model.max_steps, model.default_steps, key=f"steps-{model_name}"
        )
        guidance = None
        if model.default_guidance is not None:
            guidance = st.slider(
                "Guidance (how closely to follow the prompt)",
                1.0,
                15.0,
                model.default_guidance,
                0.5,
                key=f"guidance-{model_name}",
            )
        seed = None
        if st.checkbox("Use a fixed seed", help="Repeat a result you liked."):
            seed = int(st.number_input("Seed", 0, MAX_SEED, 42))

st.title("🎨 Text-to-Image Generator")
st.write("Describe a picture and a Hugging Face model will create it.")

with st.form("prompt-form"):
    prompt = st.text_area(
        "Prompt", placeholder="A lighthouse on a cliff at sunset, waves below"
    )
    negative_prompt = ""
    if model.negative_prompt:
        negative_prompt = st.text_input(
            "Negative prompt (what to avoid)", placeholder="blurry, low quality"
        )
    submitted = st.form_submit_button("Generate", type="primary")

if submitted:
    st.session_state.latest = []
    try:
        if not token and not free:
            raise GenerationError("Add your Hugging Face token in the sidebar first.")
        image_prompt = build_prompt(prompt)
        if improve:
            try:
                with st.spinner("Improving your prompt with Groq..."):
                    image_prompt = enhance_prompt(groq_key, image_prompt)
            except EnhanceError as error:
                st.warning(f"{error} Using your original prompt instead.")
        full_prompt = build_prompt(image_prompt, style)
        for number, image_seed in enumerate(pick_seeds(count, seed), start=1):
            with st.spinner(f"Generating image {number} of {count}..."):
                options = {
                    "size": SIZES[size_name],
                    "steps": steps,
                    "seed": image_seed,
                }
                if free:
                    image = generate_image_free(token, model, full_prompt, **options)
                else:
                    image = generate_image(
                        token,
                        model,
                        full_prompt,
                        guidance=guidance,
                        negative_prompt=negative_prompt,
                        **options,
                    )
            item = {
                "png": to_png(image),
                "prompt": image_prompt,
                "model": model_name,
                "seed": image_seed,
            }
            # Saved one by one, so a later failure does not lose earlier images.
            st.session_state.latest.append(item)
            st.session_state.history.insert(0, item)
            del st.session_state.history[MAX_HISTORY:]
    except GenerationError as error:
        st.error(str(error))

latest = st.session_state.get("latest", [])
if latest:
    st.subheader("Result")
    columns = st.columns(2)
    for index, item in enumerate(latest):
        with columns[index % 2]:
            show_image(item, key=f"latest-{index}")

if st.session_state.history:
    with st.expander(f"History ({len(st.session_state.history)})"):
        columns = st.columns(4)
        for index, item in enumerate(st.session_state.history):
            with columns[index % 4]:
                show_image(item, key=f"history-{index}")
        if st.button("Clear history"):
            st.session_state.history = []
            st.session_state.latest = []
            st.rerun()
