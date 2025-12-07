# image_cli.py

import os
import re
import base64
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, PermissionDeniedError


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
default_model = os.getenv("OPENAI_MODEL", "gpt-image-1")

if not api_key:
    raise ValueError("OPENAI_API_KEY missing in .env")

VALID_IMAGE_MODELS = {
    "gpt-image-1",
    "gpt-image-1-mini",
    "gpt-image-1.5",
    "gpt-image-1.5-mini",
    "dall-e-2",
    "dall-e-3",
}

if default_model not in VALID_IMAGE_MODELS:
    print(f"⚠️  '{default_model}' is not an image model; using 'gpt-image-1'.")
    default_model = "gpt-image-1"

client = OpenAI(api_key=api_key)

IMAGES_DIR = Path("images")
IMAGES_DIR.mkdir(exist_ok=True)

ALLOWED_SIZES = {"1024x1024", "1024x1536", "1536x1024", "auto"}


def sanitize_filename_from_prompt(prompt: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9\s]", "", prompt.lower())
    words = clean.split()
    if not words:
        return "image"
    return "_".join(words[:5]) or "image"


def normalize_size(size_input: str) -> str:
    """
    Convert user input to a valid size string.
    - Replace '*' with 'x'
    - Default to '1024x1024' if invalid or empty
    """
    s = size_input.strip()
    if not s:
        return "1024x1024"
    s = s.replace("*", "x")  # allow 1024*1024 style input
    if s not in ALLOWED_SIZES:
        print(f"⚠️  '{s}' is not a supported size. Using '1024x1024'.")
        return "1024x1024"
    return s


def generate_image(prompt: str, model: str = None, size: str = "1024x1024") -> Path:
    if model is None:
        model = default_model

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


def main():
    print("=== DALL·E / GPT-Image Lab CLI ===")
    print(f"Using model: {default_model}")
    print("Type 'q' to quit.\n")

    while True:
        prompt = input("Describe the image you want (or 'q' to quit):\n> ").strip()
        if prompt.lower() in {"q", "quit", "exit"}:
            print("Bye!")
            break

        if not prompt:
            print("Please enter a non-empty description.\n")
            continue

        size_in = input("Size (Enter = 1024x1024, or 1536x1024 / 1024x1536 / auto):\n> ")
        size = normalize_size(size_in)

        try:
            print("🎨 Generating image... please wait...")
            output_path = generate_image(prompt, size=size)
            print(f"✅ Done! Saved to: {output_path.resolve()}\n")
        except PermissionDeniedError as e:
            print("\n❌ Permission denied by the API.")
            print("   The server says your organization is not allowed to use this image model.")
            print("   Make sure:")
            print("   1) Your organization is verified on the OpenAI Platform.")
            print("   2) Your API key comes from that verified organization.")
            print("   3) You updated OPENAI_API_KEY in your .env with that key.\n")
            print(f"   Raw error: {e}\n")
        except Exception as e:
            print("❌ Something went wrong while generating the image.")
            print(f"   Error: {e}\n")


if __name__ == "__main__":
    main()
