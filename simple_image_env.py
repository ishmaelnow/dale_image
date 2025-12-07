# simple_image_env.py

import os
import base64
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load variables from the .env file into the environment.
#    After this, os.getenv("OPENAI_API_KEY") will work.
load_dotenv()

# 2. Read values from the environment.
#    These come from your .env file.
api_key = os.getenv("OPENAI_API_KEY")
model_name = os.getenv("OPENAI_MODEL", "gpt-image-1")  # default if not set

# 3. Simple safety check: make sure the API key exists.
if not api_key:
    raise ValueError(
        "OPENAI_API_KEY is missing. "
        "Please add it to your .env file (OPENAI_API_KEY=...)."
    )

# 4. Create the OpenAI client using the key from .env.
client = OpenAI(api_key=api_key)

# 5. Write your prompt (what you want the model to draw).
prompt = (
    "A cute yellow taxi driving through a futuristic neon city at night, "
    "cinematic lighting, ultra detailed, digital art"
)

# 6. Call the image generation API.
#    We use model_name so you can switch models from .env
#    without editing this file.
response = client.images.generate(
    model=model_name,    # e.g. "gpt-image-1" from .env
    prompt=prompt,
    n=1,                 # generate 1 image
    size="1024x1024",    # resolution
)

# 7. Get the base64 image data and decode it to bytes.
image_base64 = response.data[0].b64_json  # base64 string
image_bytes = base64.b64decode(image_base64)

# 8. Save the image to a PNG file.
output_path = "taxi_neon_city_env.png"
with open(output_path, "wb") as f:
    f.write(image_bytes)

print(f"✅ Image generated and saved as: {output_path}")
print(f"   Model used: {model_name}")
