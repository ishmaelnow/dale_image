# image_cli.py
# ------------
# Hybrid Mistral + OpenAI image generator CLI.
#
# Flow:
#   1) You type a short idea (e.g., "a yellow cab at night").
#   2) Mistral turns it into a detailed image prompt.
#   3) OpenAI's gpt-image-1 generates the image from that prompt.
#   4) The image is saved under ./images/<something>.png

import os
import re
import base64
from pathlib import Path

import requests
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

# Allowed image models (protect against using chat models by mistake)
VALID_IMAGE_MODELS = {
    "gpt-image-1",
    "gpt-image-1-mini",
    "gpt-image-1.5",
    "gpt-image-1.5-mini",
    "dall-e-2",
    "dall-e-3",
}

if OPENAI_MODEL not in VALID_IMAGE_MODELS:
    print(f"⚠️  '{OPENAI_MODEL}' is not an image model; using 'gpt-image-1' instead.")
    OPENAI_MODEL = "gpt-image-1"

# Create OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY)

# Where we save images
IMAGES_DIR = Path("images")
IMAGES_DIR.mkdir(exist_ok=True)

# Supported sizes for gpt-image-1
ALLOWED_SIZES = {"1024x1024", "1024x1536", "1536x1024", "auto"}

# Mistral endpoint
MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"

# =========================================================
# 🧠 Helper: filename + size utilities
# =========================================================

def sanitize_filename_from_prompt(prompt: str) -> str:
    """
    Turn the first few words of a prompt into a safe filename.
    e.g. "A yellow taxi at night" -> "a_yellow_taxi_at_night"
    """
    clean = re.sub(r"[^a-zA-Z0-9\s]", "", prompt.lower())
    words = clean.split()
    if not words:
        return "image"
    return "_".join(words[:5]) or "image"


def normalize_size(size_input: str) -> str:
    """
    Clean and validate the size string.
    Accepts things like '1024*1024' and turns them into '1024x1024'.
    Defaults to '1024x1024' if invalid or empty.
    """
    s = size_input.strip()
    if not s:
        return "1024x1024"

    # Allow '1024*1024' style input, convert to '1024x1024'
    s = s.replace("*", "x")

    if s not in ALLOWED_SIZES:
        print(f"⚠️  '{s}' is not a supported size. Using '1024x1024'.")
        return "1024x1024"

    return s

# =========================================================
# 🤝 Mistral: expand a short idea into a detailed prompt
# =========================================================

def expand_prompt_with_mistral(user_idea: str) -> str:
    """
    Ask Mistral to turn a short idea into a detailed image prompt.
    If Mistral is not configured or there is any error, we just
    return the original user idea.
    """
    if not MISTRAL_API_KEY:
        # No Mistral key -> just use the idea directly
        return user_idea

    try:
        headers = {
            "Authorization": f"Bearer {MISTRAL_API_KEY}",
            "Content-Type": "application/json",
        }

        data = {
            # You can change this to another Mistral model your account supports.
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

        content = result["choices"][0]["message"]["content"]
        expanded = content.strip()
        if not expanded:
            return user_idea

        return expanded

    except Exception as e:
        print("⚠️  Mistral prompt expansion failed, using original idea.")
        print(f"   Reason: {type(e).__name__}: {e}")
        return user_idea

# =========================================================
# 🎨 OpenAI: generate image from the prompt
# =========================================================

def generate_image(prompt: str, model: str = None, size: str = "1024x1024") -> Path:
    """
    Call OpenAI's image API and save the result under ./images.
    Returns the Path to the saved file.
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
# 🖥️ CLI main loop
# =========================================================

def main():
    print("=== Hybrid Mistral + OpenAI Image Lab ===")
    print(f"🖼  Image model: {OPENAI_MODEL}")
    if MISTRAL_API_KEY:
        print("🧠 Mistral prompt expansion: ENABLED")
    else:
        print("🧠 Mistral prompt expansion: DISABLED (no MISTRAL_API_KEY in .env)")
    print("Type 'q' to quit.\n")

    while True:
        idea = input("Describe the image you want (or 'q' to quit):\n> ").strip()
        if idea.lower() in {"q", "quit", "exit"}:
            print("Bye!")
            break

        if not idea:
            print("Please enter a non-empty description.\n")
            continue

        # Ask for size
        size_in = input(
            "Size (Enter = 1024x1024, or 1536x1024 / 1024x1536 / auto):\n> "
        )
        size = normalize_size(size_in)

        # Expand the idea with Mistral (if available)
        expanded_prompt = expand_prompt_with_mistral(idea)
        print("\n🔍 Final prompt that will be sent to OpenAI:")
        print(expanded_prompt)
        print()

        try:
            print("🎨 Generating image... please wait...")
            output_path = generate_image(expanded_prompt, size=size)
            print(f"✅ Done! Saved to: {output_path.resolve()}\n")
        except PermissionDeniedError as e:
            print("\n❌ Permission denied by the OpenAI API.")
            print(
                "   It looks like your organization is not allowed to use this image model."
            )
            print("   Raw error:", e, "\n")
            break
        except Exception as e:
            print("❌ Something went wrong while generating the image.")
            print(f"   Error: {type(e).__name__}: {e}\n")


if __name__ == "__main__":
    main()
