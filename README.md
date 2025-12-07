---
title: Koach Image Bot
emoji: 🎥
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
---

# 🎬 Hybrid Mistral + OpenAI Image & Storyboard Studio

This project is a small **AI visual studio** built with **Gradio**, combining:

- 🧠 **Mistral** – to expand short ideas into rich visual prompts and scene descriptions  
- 🎨 **OpenAI `gpt-image-1` (DALL·E)** – to generate high-quality images  
- 🌐 **Gradio** – to provide a simple web UI  
- 🎞 **Storyboard mode** – to turn a short movie idea into multiple frames (key shots)

You can run it **locally** or deploy it as a **Hugging Face Space**.

---

## ✨ Features

### 1. Single Image Mode
- Type a short idea (e.g. `a yellow cab on a rainy night in New York`).
- Optionally choose:
  - Image size (`1024x1024`, `1024x1536`, `1536x1024`, or `auto`)
  - Style (cinematic, anime, pixel art, etc.)
  - Whether to let **Mistral** expand the prompt.
- The app:
  - Uses Mistral (optional) to turn your idea into a detailed visual description.
  - Sends that final prompt to **OpenAI `gpt-image-1`**.
  - Displays the image and shows the **exact prompt** that was sent to OpenAI.
  - Saves the PNG file under the `images/` folder.

### 2. Short Movie Storyboard Mode
- Type a short movie idea (e.g. about a taxi driver and a mysterious passenger).
- Choose:
  - Overall visual style
  - Number of scenes (e.g. 4–6)
  - Whether to let **Mistral** break the idea into scenes.
- The app:
  - Asks Mistral to create **Scene 1, Scene 2, Scene 3, …** (visual descriptions).
  - Uses **OpenAI `gpt-image-1`** to generate one image per scene.
  - Shows a **gallery** of storyboard frames and the scene descriptions.
  - Saves all frames under `images/`.

---

## 🗂 Project Structure

Typical layout:

```text
dale_image/
├─ gradio_imovie_app.py   # Main Gradio app (UI)
├─ image_cli.py           # Optional CLI version (terminal usage)
├─ .env                   # Local secrets (NOT committed to git)
├─ images/                # Generated images (auto-created)
├─ requirements.txt       # Python dependencies (optional, recommended)
├─ README.md              # This file
└─ .gitignore             # Git ignore rules
