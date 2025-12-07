# mistral_helper.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"

def expand_prompt_with_mistral(user_idea: str) -> str:
    """
    Ask Mistral to turn a short idea into a detailed image prompt.
    """
    if not MISTRAL_API_KEY:
        # fall back to the raw idea if no key
        return user_idea

    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json",
    }
    data = {
        "model": "mistral-small-latest",  # or whichever model your account supports
        "messages": [
            {
                "role": "user",
                "content": (
                    "You are an expert prompt writer for AI image models. "
                    "Take this short idea and turn it into a single, detailed, "
                    "visual description suitable for DALL·E / gpt-image-1.\n\n"
                    f"Idea: {user_idea}"
                ),
            }
        ],
        "temperature": 0.7,
    }

    resp = requests.post(MISTRAL_URL, headers=headers, json=data)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return content.strip()
