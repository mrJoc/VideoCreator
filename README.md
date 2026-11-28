# AI Storytelling Video Studio (Hindi & English)

An open-source, modular Python + Gradio application to create complete **16:9 YouTube Long** and **9:16 YouTube Shorts** storytelling videos — from script writing and natural Hindi/Hinglish voiceovers to AI visuals, background music, outro music, and 3D gold Hindi thumbnails.

---

## Features
- **Step 1 — Script Studio:**
  - Generate scene-by-scene scripts & visual prompts using **Google Gemini**, **Groq Llama 3.3 70B**, or **Local Ollama** (`qwen2.5`, `gemma2:9b`, `llama3.2`), OR paste your own script.
- **Step 2 — Natural Hindi & Hinglish Voiceover (`Edge-TTS` + `gTTS` + FFmpeg ASMR Mastering):**
  - Pre-rendered **Instant Voice Showcase** with 4 distinct voice personas (2 Male, 2 Female) and one-click **"Use Agent X as Default"** selection.
  - Supports native Hindi pronunciation (including `ड़ / ढ़` like `बड़ा`, `जुड़ा`, `मुड़ा`) and mixed Hindi-English (`Hinglish`) scripts.
- **Step 3 — Video Render & AI Thumbnail:**
  - **Visuals:** Smart Script-Matched Visuals (Pollinations / Openverse / Wikimedia + Ken Burns motion), Pexels HD Stock Videos, or **Local ComfyUI + AnimateDiff** (`http://127.0.0.1:8188`) for real moving `.mp4` AI clips.
  - **Background & Outro Music:** Auto-detects script mood (`devotional`, `emotional`, `motivational`, `mystery`, `calm`) and adds a smooth 3-second fade-out **Outro Music** tail at the end of the video.
  - **AI YouTube Thumbnail:** Uses Gemini Nano Banana 2 (if billing-enabled key is provided), Hugging Face `FLUX.1-merged` / `FLUX.1-schnell`, Pollinations Flux, Local ComfyUI, or your own uploaded image — overlaid with crisp 3D Metallic Gold Hindi Devanagari text via headless Microsoft Edge.

---

## Quick Setup Guide (For New Users)

### 1. Prerequisites
- **Python 3.10+** installed (`python --version`)
- **Microsoft Edge** installed (Windows default, used for crisp Hindi Devanagari thumbnail rendering)
- *(Optional)* **Ollama** (https://ollama.com) if you want 100% offline script generation:
  ```bash
  ollama pull qwen2.5
  ```

### 2. Clone & Install Dependencies
```bash
git clone <your-github-repo-url>
cd VideoCreator
pip install -r requirements.txt
```

### 3. Configure API Keys
You can either **enter your API key directly in the UI** (Step 1 → **Enter Your API Key**), or create a local `.env` file from `.env.example`:
```bash
cp .env.example .env
```
Open `.env` and add your keys (`.env` is in `.gitignore` and will never be pushed to GitHub):
- **`GEMINI_API_KEY`** *(Optional / Free at https://aistudio.google.com)* — For script generation & thumbnail planning.
- **`HF_TOKEN`** *(Optional / Free Read token at https://huggingface.co/settings/tokens)* — Unlocks higher free quota on Hugging Face `FLUX.1-merged` / `FLUX.1-schnell` thumbnail generation.
- **`PEXELS_API_KEY`** *(Optional / Free at https://www.pexels.com/api)* — Only needed if you choose Pexels HD Stock Videos.

### 4. Run the Application
```bash
python app.py
```
Open **http://127.0.0.1:7860** in your browser.

---

## Optional: Local AI Video Clips (ComfyUI + AnimateDiff)
If you have an NVIDIA GPU (8 GB+ VRAM) and want real moving `.mp4` scenes locally:
1. Install **ComfyUI** and start it on `http://127.0.0.1:8188` (for 8 GB VRAM use `--lowvram`).
2. Install `ComfyUI-AnimateDiff-Evolved` and `ComfyUI-VideoHelperSuite` in `ComfyUI/custom_nodes/`.
3. Place a Stable Diffusion 1.5 checkpoint (e.g., `dreamshaper_8.safetensors`) in `ComfyUI/models/checkpoints/` and motion module `mm_sd_v15_v2.ckpt` in `ComfyUI/custom_nodes/ComfyUI-AnimateDiff-Evolved/models/`.
4. In Step 3 of VideoCreator, select **`Local ComfyUI Text-to-Video`**.

## Optional: Custom Background & Outro Music
Drop your own royalty-free `.mp3` / `.wav` tracks (e.g., from YouTube Studio Audio Library) into:
- `assets/music/devotional/`
- `assets/music/emotional/`
- `assets/music/motivational/`
- `assets/music/mystery/`
- `assets/music/calm/`
- `assets/music/outro/`

---

## Automated Daily YouTube Publisher (`5 Shorts + 1 Long / Day`)
Run `auto_publisher.py` to automatically fetch trending Indian topics, generate scripts, voiceovers, weather-FX videos, thumbnails, SEO metadata (title, description, tags, hashtags), and upload to YouTube as **Private** (fits within YouTube's free 10,000 units/day quota):

1. In Google Cloud Console, enable **YouTube Data API v3**, create an **OAuth Desktop App** credential, and save it as `client_secret.json` in the project root.
2. Run 1-time authentication:
   ```bash
   python auto_publisher.py --auth-only
   ```
3. Test locally without uploading (`--dry-run`):
   ```bash
   python auto_publisher.py --shorts 1 --long 0 --dry-run
   ```
4. Run full daily batch (`5 Shorts + 1 Long`, uploaded as `private`):
   ```bash
   python auto_publisher.py --shorts 5 --long 1
   ```
