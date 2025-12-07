# gradio_image_app.py
# -------------------
# Gradio UI for the hybrid Mistral + OpenAI image generator.
#
# Flow:
#   1) User types a short idea in the UI.
#   2) (Optional) Append a style ("cinematic", "anime", etc.).
#   3) (Optional) Use Mistral to expand the idea into a detailed prompt.
#   4) OpenAI's image model (gpt-image-1) generates the image.
#   5) UI shows the final prompt + the generated image.

import os
import re
import base64
from pathlib import Path

import requests
import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI, PermissionDeniedError

# =========================================================
# 🔐 Environment & basic setup
# =========================================================

# Load .env from the current directory
load_dotenv(dotenv_path=".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-image-1")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing in .env")

VALID_IMAGE_MODELS = {
    "gpt-image-1",
    "gpt-image-1-mini",
    "gpt-image-1.5",
    "gpt-image-1.5-mini",
    "dall-e-2",
    "dall-e-3",
}

if OPENAI_MODEL not in VALID_IMAGE_MODELS:
    print(f"⚠️  '{OPENAI_MODEL}' is not an image model; using 'gpt-image-1'.")
    OPENAI_MODEL = "gpt-image-1"

client = OpenAI(api_key=OPENAI_API_KEY)

IMAGES_DIR = Path("images")
IMAGES_DIR.mkdir(exist_ok=True)

ALLOWED_SIZES = {"1024x1024", "1024x1536", "1536x1024", "auto"}

MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"

# =========================================================
# 🧰 Utility helpers (same logic as CLI)
# =========================================================

def sanitize_filename_from_prompt(prompt: str) -> str:
    """Turn the first few words of a prompt into a safe filename."""
    clean = re.sub(r"[^a-zA-Z0-9\s]", "", prompt.lower())
    words = clean.split()
    if not words:
        return "image"
    return "_".join(words[:5]) or "image"


def normalize_size(size_label: str) -> str:
    """
    The UI passes values like '1024x1024' or 'auto'.
    We still validate them and default to 1024x1024 if something is off.
    """
    s = (size_label or "").strip()
    if not s:
        return "1024x1024"
    if s not in ALLOWED_SIZES:
        return "1024x1024"
    return s


def expand_prompt_with_mistral(user_idea: str) -> str:
    """
    Use Mistral to expand a short idea into a detailed prompt.
    If Mistral is not available or fails, fall back to the raw idea.
    """
    if not MISTRAL_API_KEY:
        return user_idea

    try:
        headers = {
            "Authorization": f"Bearer {MISTRAL_API_KEY}",
            "Content-Type": "application/json",
        }

        data = {
            "model": "mistral-small-latest",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "You are an expert prompt engineer for AI image models. "
                        "Rewrite the following short idea as ONE detailed visual "
                        "description suitable for DALL·E / gpt-image-1. "
                        "Focus on visual details, mood, lighting, and style. "
                        "Return only the final prompt, nothing else.\n\n"
                        f"Idea: {user_idea}"
                    ),
                }
            ],
            "temperature": 0.7,
        }

        resp = requests.post(MISTRAL_URL, headers=headers, json=data, timeout=30)
        resp.raise_for_status()
        result = resp.json()
        content = result["choices"][0]["message"]["content"].strip()
        return content or user_idea

    except Exception as e:
        print("⚠️  Mistral expansion failed; using original idea.")
        print(f"   Reason: {type(e).__name__}: {e}")
        return user_idea


def generate_image(prompt: str, model: str = None, size: str = "1024x1024") -> Path:
    """
    Call OpenAI image API and save to disk. Return the Path.
    """
    if model is None:
        model = OPENAI_MODEL

    response = client.images.generate(
        model=model,
        prompt=prompt,
        n=1,
        size=size,
    )

    image_base64 = response.data[0].b64_json
    image_bytes = base64.b64decode(image_base64)

    base_name = sanitize_filename_from_prompt(prompt)
    output_path = IMAGES_DIR / f"{base_name}.png"

    with output_path.open("wb") as f:
        f.write(image_bytes)

    return output_path

# =========================================================
# 🧩 Gradio callback
# =========================================================

def make_image(idea: str, size_label: str, style: str, use_mistral: bool):
    """
    This function is called by Gradio.
    Returns:
      - image file path (for display)
      - final text prompt (for inspection)
      - status message
    """
    if not idea.strip():
        return None, "", "Please type an idea for the image."

    # 1) Combine idea + optional style into a single text
    combined = idea.strip()
    if style and style != "None":
        combined += f". Style: {style}"

    # 2) Optionally expand with Mistral
    if use_mistral:
        final_prompt = expand_prompt_with_mistral(combined)
    else:
        final_prompt = combined

    size = normalize_size(size_label)

    try:
        img_path = generate_image(final_prompt, size=size)
        status = f"✅ Image generated and saved to: {img_path}"
        # Gradio can display images from a file path directly
        return str(img_path), final_prompt, status

    except PermissionDeniedError as e:
        msg = (
            "❌ Permission denied by OpenAI. It looks like this organization "
            "is not allowed to use this image model.\n"
            f"Raw error: {e}"
        )
        return None, final_prompt, msg

    except Exception as e:
        msg = f"❌ Error while generating image: {type(e).__name__}: {e}"
        return None, final_prompt, msg

# =========================================================
# 🌐 Gradio UI definition
# =========================================================

def build_interface():
    with gr.Blocks(title="Hybrid Mistral + OpenAI Image Lab") as demo:
        gr.Markdown(
            """
            # 🖼 Hybrid Mistral + OpenAI Image Lab

            1. Type a short idea (e.g., **"a yellow cab on a rainy night"**).  
            2. Optionally pick a style and size.  
            3. (Optional) Let **Mistral** expand your idea into a detailed prompt.  
            4. **GPT-Image-1** will generate the image.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                idea = gr.Textbox(
                    label="Your idea",
                    placeholder="a yellow cab on a rainy night in New York",
                    lines=3,
                )

                size = gr.Radio(
                    label="Image size",
                    choices=["1024x1024", "1024x1536", "1536x1024", "auto"],
                    value="auto",
                    interactive=True,
                )

                style = gr.Dropdown(
                    label="Style (optional)",
                    choices=[
                        "None",
                        "cinematic, moody lighting",
                        "anime style",
                        "pixel art, 16-bit game",
                        "watercolor painting",
                        "hyper-realistic photography",
                        "noir, high contrast black and white",
                    ],
                    value="None",
                    interactive=True,
                )

                use_mistral = gr.Checkbox(
                    label="Use Mistral to expand the prompt",
                    value=True if MISTRAL_API_KEY else False,
                )

                generate_btn = gr.Button("Generate image", variant="primary")

            with gr.Column(scale=1):
                image_out = gr.Image(
                    label="Generated image",
                    type="filepath",
                )
                prompt_out = gr.Textbox(
                    label="Final prompt sent to OpenAI",
                    lines=6,
                )
                status_out = gr.Markdown(
                    label="Status",
                )

        generate_btn.click(
            fn=make_image,
            inputs=[idea, size, style, use_mistral],
            outputs=[image_out, prompt_out, status_out],
        )

    return demo

# =========================================================
# 🚀 Entry point
# =========================================================

if __name__ == "__main__":
    demo = build_interface()
    # share=True lets you get a public link if you want
    demo.launch()
