# test_image_access.py
import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load .env from the current folder
load_dotenv(dotenv_path=".env")

# 2. Build client from env var
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env")

client = OpenAI(api_key=api_key)

try:
    resp = client.images.generate(
        model="gpt-image-1",
        prompt="test image for access check",
        n=1,
        size="1024x1024",
    )
    print("✅ Image model OK! You have access.")
except Exception as e:
    print("❌ Image test failed.")
    print("   Type :", type(e).__name__)
    print("   Error:", e)
