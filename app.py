# app.py
# -------------------
# Gradio UI for a Hybrid Mistral + OpenAI Image Lab.
#
# Modes:
#   1) Single Image:
#        - Idea (+ optional style)
#        - (Optional) Mistral expands the prompt
#        - OpenAI (gpt-image-1) generates one image
#
#   2) Short Movie Storyboard:
#        - Idea for a short movie
#        - Mistral writes a few scene descriptions
#        - OpenAI generates one image per scene
#        - Display images as a storyboard (gallery)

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

# On HF Spaces, secrets should be set as environment variables.
# Locally, you can keep them in a .env file.
load_dotenv(dotenv_path=".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-image-1")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing in environment or .env")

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
# 🧰 Utility helpers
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
    UI passes values like '1024x1024' or 'auto'.
    We validate them and:
      - treat 'auto' as '1024x1024'
      - default anything invalid to '1024x1024'
    """
    s = (size_label or "").strip()
    if not s:
        return "1024x1024"
    if s == "auto":
        return "1024x1024"
    if s not in ALLOWED_SIZES:
        return "1024x1024"
    return s


# =========================================================
# 🤝 Mistral: prompt expansion helpers
# =========================================================


def mistral_chat(
    messages: list[dict],
    model: str = "mistral-small-latest",
    temperature: float = 0.7,
) -> str:
    """
    Minimal helper to call Mistral's chat endpoint and return content text.
    """
    if not MISTRAL_API_KEY:
        raise RuntimeError("MISTRAL_API_KEY not set")

    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json",
    }
    data = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    resp = requests.post(MISTRAL_URL, headers=headers, json=data, timeout=60)
    resp.raise_for_status()
    result = resp.json()
    return result["choices"][0]["message"]["content"].strip()


def expand_prompt_with_mistral(user_idea: str) -> str:
    """
    Take a short idea and ask Mistral to turn it into a single detailed image prompt.
    If anything fails, fall back to the original idea.
    """
    if not MISTRAL_API_KEY:
        return user_idea

    try:
        content = (
            "You are an expert prompt engineer for AI image models. "
            "Rewrite the following short idea as ONE detailed visual description "
            "suitable for DALL·E / gpt-image-1. "
            "Focus on visual details, mood, lighting, and style. "
            "Return only the final prompt, nothing else.\n\n"
            f"Idea: {user_idea}"
        )

        expanded = mistral_chat(
            [
                {"role": "user", "content": content}
            ]
        )
        return expanded or user_idea

    except Exception as e:
        print("⚠️  Mistral expansion failed; using original idea.")
        print(f"   Reason: {type(e).__name__}: {e}")
        return user_idea


def build_storyboard_scenes_with_mistral(
    movie_idea: str, max_scenes: int = 5
) -> list[str]:
    """
    Ask Mistral to turn a short movie idea into a small list of scene descriptions.
    For example, we want something like:
       1. Opening wide shot...
       2. Close-up on the driver...
       3. Night city skyline...

    We then use each scene description as an image prompt.
    """
    if not MISTRAL_API_KEY:
        # No Mistral key -> just one scene = the idea
        return [movie_idea]

    try:
        content = (
            "You are a film director and storyboard artist. "
            "Take the following short movie idea and break it into a numbered list "
            f"of at most {max_scenes} visual scenes. "
            "Each scene description should be 1-3 sentences and very visual, "
            "describing framing, lighting, and mood. "
            "Return ONLY the numbered list, like:\n"
            "1. ...\n2. ...\n3. ...\n\n"
            f"Short movie idea: {movie_idea}"
        )

        raw = mistral_chat(
            [
                {"role": "user", "content": content}
            ],
            temperature=0.7,
        )

        # Simple parsing: split by lines starting with a number + dot
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        scenes: list[str] = []
        for line in lines:
            # e.g. "1. A yellow taxi ..." or "1) A yellow taxi ..."
            m = re.match(r"^\d+[\.)]\s*(.+)", line)
            if m:
                scenes.append(m.group(1).strip())
            else:
                # If it's not numbered but we already have some scenes, append to last scene
                if scenes:
                    scenes[-1] += " " + line

        # Safety: if parsing failed, fall back to whole text as one scene
        if not scenes:
            scenes = [raw]

        # Trim to max_scenes
        return scenes[:max_scenes]

    except Exception as e:
        print("⚠️  Mistral storyboard failed; using single scene.")
        print(f"   Reason: {type(e).__name__}: {e}")
        return [movie_idea]


# =========================================================
# 🎨 OpenAI image generation
# =========================================================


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
# 🧩 Gradio callbacks
# =========================================================


def make_single_image(idea: str, size_label: str, style: str, use_mistral: bool):
    """
    Callback for Single Image tab.
    """
    if not idea.strip():
        return None, "", "Please type an idea for the image."

    combined = idea.strip()
    if style and style != "None":
        combined += f". Style: {style}"

    if use_mistral:
        final_prompt = expand_prompt_with_mistral(combined)
    else:
        final_prompt = combined

    size = normalize_size(size_label)

    try:
        img_path = generate_image(final_prompt, size=size)
        status = f"✅ Image generated and saved to: {img_path}"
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


def make_storyboard(movie_idea: str, style: str, num_scenes: int, use_mistral: bool):
    """
    Callback for Short Movie Storyboard tab.

    Returns:
      - list of (filepath, caption) pairs for a Gradio Gallery
      - text of all scene prompts
      - status text
    """
    if not movie_idea.strip():
        return [], "", "Please type a short movie idea."

    combined = movie_idea.strip()
    if style and style != "None":
        combined += f". Overall style: {style}"

    # 1) Build list of scene descriptions
    if use_mistral:
        scenes = build_storyboard_scenes_with_mistral(
            combined, max_scenes=int(num_scenes)
        )
    else:
        # No Mistral: treat as one big scene
        scenes = [combined]

    if not scenes:
        return [], "", "No scenes were generated."

    size = "1024x1024"  # storyboard: keep it simple

    image_entries = []
    scene_texts = []

    try:
        for idx, scene_desc in enumerate(scenes, start=1):
            # Optionally prepend "Storyboard scene" to nudge composition
            prompt = f"Storyboard frame {idx}: {scene_desc}"
            img_path = generate_image(prompt, size=size)
            caption = f"Scene {idx}: {scene_desc}"
            image_entries.append((str(img_path), caption))
            scene_texts.append(caption)

        status = f"✅ Generated {len(image_entries)} storyboard frame(s)."
        all_scenes_text = "\n\n".join(scene_texts)
        return image_entries, all_scenes_text, status

    except PermissionDeniedError as e:
        msg = (
            "❌ Permission denied by OpenAI. It looks like this organization "
            "is not allowed to use this image model.\n"
            f"Raw error: {e}"
        )
        return [], "\n\n".join(scene_texts), msg

    except Exception as e:
        msg = f"❌ Error while generating storyboard: {type(e).__name__}: {e}"
        return [], "\n\n".join(scene_texts), msg


# =========================================================
# 🌐 Gradio UI definition
# =========================================================


def build_interface():
    with gr.Blocks(title="Hybrid Mistral + OpenAI Image Lab") as demo:
        gr.Markdown(
            """
            # 🖼 Hybrid Mistral + OpenAI Image Lab

            - **Single Image**: Great for posters, covers, one-shot concepts.  
            - **Short Movie Storyboard**: Turn a movie idea into several keyframes.
            """
        )

        with gr.Tabs():
            # ---------- Single Image tab ----------
            with gr.Tab("Single Image"):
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

                        style_single = gr.Dropdown(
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

                        use_mistral_single = gr.Checkbox(
                            label="Use Mistral to expand the prompt",
                            value=True if MISTRAL_API_KEY else False,
                        )

                        generate_btn = gr.Button(
                            "Generate image", variant="primary"
                        )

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
                    fn=make_single_image,
                    inputs=[idea, size, style_single, use_mistral_single],
                    outputs=[image_out, prompt_out, status_out],
                )

            # ---------- Short Movie Storyboard tab ----------
            with gr.Tab("Short Movie Storyboard"):
                with gr.Row():
                    with gr.Column(scale=1):
                        movie_idea = gr.Textbox(
                            label="Short movie idea",
                            placeholder=(
                                "A short film about a New York taxi driver who picks up "
                                "a mysterious passenger on a stormy night."
                            ),
                            lines=4,
                        )

                        style_story = gr.Dropdown(
                            label="Overall visual style (optional)",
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

                        num_scenes = gr.Slider(
                            label="Number of scenes",
                            minimum=2,
                            maximum=8,
                            step=1,
                            value=4,
                        )

                        use_mistral_story = gr.Checkbox(
                            label="Use Mistral to break idea into scenes",
                            value=True if MISTRAL_API_KEY else False,
                        )

                        storyboard_btn = gr.Button(
                            "Generate storyboard", variant="primary"
                        )

                    with gr.Column(scale=1):
                        storyboard_gallery = gr.Gallery(
                            label="Storyboard frames",
                            show_label=True,
                            columns=2,
                            height=400,
                        )
                        scenes_text = gr.Textbox(
                            label="Scene descriptions",
                            lines=10,
                        )
                        storyboard_status = gr.Markdown(
                            label="Status",
                        )

                storyboard_btn.click(
                    fn=make_storyboard,
                    inputs=[movie_idea, style_story, num_scenes, use_mistral_story],
                    outputs=[storyboard_gallery, scenes_text, storyboard_status],
                )

    return demo


# =========================================================
# 🚀 Gradio App (for Spaces + local)
# =========================================================

# Hugging Face Spaces will import `demo` from this file.
demo = build_interface()

# Workaround for Gradio's schema bug on Spaces: disable the open API endpoint.
demo.queue(api_open=False)

# Local-only launch:
if __name__ == "__main__":
    demo.launch()
