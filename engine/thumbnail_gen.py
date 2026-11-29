import base64
import os
import random
import subprocess
import urllib.parse
from typing import List, Tuple
import requests
from openai import OpenAI
from PIL import Image, ImageOps
import config
from engine.script_gen import _discover_gemini_models, _extract_json_payload
from engine.visual_gen import _fetch_openverse_image, _fetch_wikimedia_image, _fetch_script_matched_image
from engine import comfyui_client

_EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def _get_edge_exe() -> str:
    for p in _EDGE_CANDIDATES:
        if os.path.exists(p):
            return p
    return ""


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in (text or ""))


def _plan_thumbnail_content(
    scenes: List[dict],
    language: str,
    script_model: str,
    script_api_key: str,
    custom_title: str = "",
) -> Tuple[str, str, List[str], str, str]:
    """
    Use Gemini / Ollama to craft:
    1. A punchy 3-6 word Hindi Devanagari (or English) YouTube thumbnail title
    2. A short 2-3 word badge label
    3. 3 progressive English keyword queries for accurate image search
    4. A vivid English visual prompt directly matching the topic/custom_title
    5. A hex accent color matching the story mood
    """
    sample_narration = " ".join((s.get("script_text") or "") for s in scenes[:2])[:450].strip()
    user_focus = (custom_title or "").strip()
    combined_context = f"User Title/Topic: {user_focus}. Story Context: {sample_narration}".strip() if user_focus else sample_narration
    fallback_prompt = (scenes[0].get("visual_prompt") if scenes else "") or (user_focus or "dramatic cinematic storytelling")
    fallback_title = "एक अनकही कहानी" if str(language).lower() == "hindi" else "The Untold Story"
    fallback_badge = "STORYTELLING"
    fallback_queries = ["indian temple sunset", "golden forest light", "dramatic night sky"]
    fallback_accent = "#f97316"

    prompt = (
        f"Based on this {language} YouTube video input: '{combined_context}', return valid JSON ONLY:\n"
        "{\n"
        + (
            '  "title": "MUST be a HUGE, shocking, clickbait 3 to 5 word hook in pure Hindi Devanagari script (e.g. 7वां दरवाजा खुला तो प्रलय?, तंत्र का सबसे बड़ा सच!). If input is Roman Hinglish, convert to Hindi Devanagari!",\n'
            if str(language).lower() == "hindi"
            else f'  "title": "shocking clickbait 3 to 5 word YouTube thumbnail hook in {language}",\n'
        ) +
        '  "badge": "2 word uppercase category badge in English e.g. MYSTIC SECRETS or DIVINE STORY",\n'
        '  "search_queries": ["2-3 word specific English photo query", "2-3 word broader query", "2-word mood query"],\n'
        '  "visual_prompt": "vivid 20-25 word English image prompt keeping EXACT named characters/celebrities/deities from user input (e.g. Amitabh Bachchan, Lord Krishna and Sudama) with CONCRETE iconic props, bright front-facing cinematic lighting, clear faces (NEVER dark silhouette, NEVER replace named people with generic hero), NO text",\n'
        '  "accent_color": "#hexcolor matching mood e.g. #f59e0b"\n'
        "}"
    )

    attempts = []
    key = (script_api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    if key:
        gem_client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=key)
        for m in _discover_gemini_models(key)[:6]:
            attempts.append((gem_client, m, True))
    ollama_client = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
    attempts.append((ollama_client, config.OLLAMA_PRIMARY_MODEL, True))
    attempts.append((ollama_client, config.OLLAMA_FALLBACK_MODEL, False))

    for client, model_name, use_json_mode in attempts:
        try:
            kwargs = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.5,
            }
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            data = _extract_json_payload(resp.choices[0].message.content)
            title = str(data.get("title") or "").strip() or fallback_title
            badge = str(data.get("badge") or "").strip() or fallback_badge
            queries = data.get("search_queries") or fallback_queries
            if not isinstance(queries, list) or not queries:
                queries = fallback_queries
            vp = str(data.get("visual_prompt") or "").strip() or fallback_prompt
            accent = str(data.get("accent_color") or "").strip()
            if not accent.startswith("#") or len(accent) not in (4, 7):
                accent = fallback_accent
            return title, badge, [str(q) for q in queries[:3]], vp, accent
        except Exception:
            continue

    return fallback_title, fallback_badge, fallback_queries, fallback_prompt, fallback_accent


def _try_gemini_image_generation(prompt: str, aspect_ratio: str, api_key: str, out_path: str) -> Tuple[bool, str]:
    """Attempt native Gemini image generation across all available Gemini image models."""
    key = (api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    if not key:
        return False, "No Gemini API key"

    image_models = [
        "gemini-3.1-flash-image-preview",
        "gemini-3.1-flash-image",
        "gemini-2.5-flash-image",
        "gemini-3-pro-image-preview",
        "gemini-3-pro-image",
        "gemini-3.1-flash-lite-image",
    ]
    last_reason = ""
    for model in image_models:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {"aspectRatio": aspect_ratio},
                },
            }
            resp = requests.post(url, params={"key": key}, json=payload, timeout=45)
            if resp.status_code == 200:
                candidates = resp.json().get("candidates", [])
                for cand in candidates:
                    for part in cand.get("content", {}).get("parts", []):
                        inline = part.get("inlineData") or part.get("inline_data")
                        if inline and inline.get("data"):
                            img_bytes = base64.b64decode(inline["data"])
                            with open(out_path, "wb") as f:
                                f.write(img_bytes)
                            if os.path.exists(out_path) and os.path.getsize(out_path) > 5000:
                                return True, f"Gemini Native Image ({model})"
            elif resp.status_code == 429:
                last_reason = "Gemini Image API returned 429 (Free tier quota=0; enable billing in Google AI Studio for direct Gemini image generation)"
            else:
                last_reason = f"Gemini Image API ({resp.status_code})"
        except Exception as exc:
            last_reason = str(exc)
            continue
    return False, last_reason


def _render_thumbnail_with_edge(
    bg_path: str,
    title: str,
    badge: str,
    accent_color: str,
    width: int,
    height: int,
    out_jpg_path: str,
) -> bool:
    """Render crisp, natively-shaped Hindi Devanagari & English YouTube thumbnail via Edge headless."""
    edge_exe = _get_edge_exe()
    if not edge_exe:
        return False

    with open(bg_path, "rb") as f:
        bg_b64 = base64.b64encode(f.read()).decode("utf-8")

    is_vertical = height > width
    tlen = len((title or "").strip())
    if is_vertical:
        font_size = "84px" if tlen <= 18 else ("74px" if tlen <= 28 else "64px")
    else:
        font_size = "104px" if tlen <= 18 else ("92px" if tlen <= 28 else "78px")
    pad_bottom = "75px" if is_vertical else "38px"
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    safe_badge = badge.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    html = f"""<!DOCTYPE html>
<html lang="hi">
<head>
<meta charset="utf-8" />
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    font-family: 'Nirmala UI', 'Segoe UI', 'Mangal', sans-serif;
    background: #0b0f19;
  }}
  .canvas {{
    position: relative;
    width: {width}px;
    height: {height}px;
    background-image: url('data:image/jpeg;base64,{bg_b64}');
    background-size: cover;
    background-position: center;
    border: 6px solid {accent_color};
  }}
  .gradient {{
    position: absolute;
    inset: 0;
    background: linear-gradient(
      to bottom,
      rgba(0, 0, 0, 0.08) 0%,
      rgba(0, 0, 0, 0.25) 45%,
      rgba(8, 10, 18, 0.90) 85%,
      rgba(8, 10, 18, 0.97) 100%
    );
  }}
  .title-wrap {{
    position: absolute;
    left: 40px;
    right: 40px;
    bottom: {pad_bottom};
    text-align: center;
  }}
  .badge {{
    display: inline-block;
    background: {accent_color};
    color: #ffffff;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: 1.5px;
    padding: 8px 22px;
    border-radius: 999px;
    margin-bottom: 14px;
    text-transform: uppercase;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.7);
  }}
  .title {{
    font-size: {font_size};
    font-weight: 900;
    line-height: 1.15;
    background: linear-gradient(180deg, #fffbe0 0%, #ffd54f 45%, #f59e0b 85%, #d97706 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    -webkit-text-stroke: 2px rgba(0, 0, 0, 0.65);
    filter: drop-shadow(0 6px 12px rgba(0, 0, 0, 1)) drop-shadow(0 0 28px rgba(245, 158, 11, 0.6));
    word-wrap: break-word;
  }}
</style>
</head>
<body>
  <div class="canvas">
    <div class="gradient"></div>
    <div class="title-wrap">
      <div class="badge">{safe_badge}</div>
      <div class="title">{safe_title}</div>
    </div>
  </div>
</body>
</html>"""

    html_path = os.path.join(config.TEMP_DIR, "_thumb.html")
    png_path = os.path.join(config.TEMP_DIR, "_thumb_shot.png")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    file_url = "file:///" + html_path.replace("\\", "/")
    cmd = [
        edge_exe,
        "--headless",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        f"--screenshot={png_path}",
        file_url,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        if res.returncode == 0 and os.path.exists(png_path) and os.path.getsize(png_path) > 5000:
            im = Image.open(png_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            im.save(out_jpg_path, format="JPEG", quality=94)
            return True
    except Exception:
        pass
    return False


def _fetch_hf_flux_schnell(prompt: str, width: int, height: int, out_path: str) -> bool:
    """Generate a high-resolution watermark-free image using free HuggingFace FLUX Spaces."""
    from gradio_client import Client

    full_prompt = f"{prompt}, cinematic artwork, vibrant colors, dramatic lighting, ultra detailed, no text"
    w = min(1280, max(512, (width // 16) * 16))
    h = min(1280, max(512, (height // 16) * 16))

    spaces = [
        (
            "multimodalart/FLUX.1-merged",
            "/infer",
            dict(
                prompt=full_prompt,
                seed=random.randint(1, 2**31 - 1),
                randomize_seed=True,
                width=min(1024, w),
                height=min(1024, h if w <= 1024 else int(h * 1024 / w)),
                guidance_scale=3.5,
                num_inference_steps=8,
            ),
        ),
        (
            "black-forest-labs/FLUX.1-schnell",
            "/infer",
            dict(
                prompt=full_prompt,
                seed=random.randint(1, 2**31 - 1),
                randomize_seed=True,
                width=w,
                height=h,
                num_inference_steps=4,
            ),
        ),
    ]
    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
    for space_id, api_name, kwargs in spaces:
        try:
            client = Client(space_id, token=hf_token) if hf_token else Client(space_id)
            res = client.predict(**kwargs, api_name=api_name)
            img_path = res[0] if isinstance(res, (list, tuple)) and res else res
            if isinstance(img_path, str) and os.path.exists(img_path) and os.path.getsize(img_path) > 5000:
                im = Image.open(img_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                im.save(out_path, "JPEG", quality=94)
                if os.path.exists(out_path) and os.path.getsize(out_path) > 5000:
                    return True
        except Exception:
            continue
    return False


def _fetch_pollinations_flux_clean(prompt: str, width: int, height: int, out_path: str) -> bool:
    """Generate a high-resolution Pollinations Flux image and crop out the bottom watermark strip."""
    try:
        req_h = height + 64
        seed = random.randint(1, 999999)
        full_prompt = f"{prompt}, cinematic artwork, vibrant rich colors, dramatic lighting, ultra detailed, no text"
        encoded = urllib.parse.quote(full_prompt)
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={width}&height={req_h}&model=flux&seed={seed}&nologo=true"
        )
        resp = requests.get(url, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200 and len(resp.content) > 8000 and "image" in resp.headers.get("content-type", "").lower():
            raw_tmp = out_path + ".raw.jpg"
            with open(raw_tmp, "wb") as f:
                f.write(resp.content)
            im = Image.open(raw_tmp).convert("RGB")
            if im.height > height:
                im = im.crop((0, 0, im.width, im.height - 64))
            im = im.resize((width, height), Image.Resampling.LANCZOS)
            im.save(out_path, "JPEG", quality=94)
            try:
                os.remove(raw_tmp)
            except Exception:
                pass
            return os.path.exists(out_path) and os.path.getsize(out_path) > 5000
    except Exception:
        pass
    return False


def generate_ai_thumbnail(
    scenes: List[dict],
    thumb_format: str = "16:9 YouTube Thumbnail (1280x720)",
    language: str = "Hindi",
    custom_title: str = "",
    script_model: str = config.SCRIPT_MODELS[0],
    script_api_key: str = "",
    custom_bg_path: str = "",
) -> Tuple[str, str]:
    """
    Generate a format-matched YouTube Thumbnail (1280x720 for 16:9, 720x1280 for 9:16).
    Returns (thumbnail_path, status_note).
    """
    is_shorts = "9:16" in (thumb_format or "")
    width, height = (720, 1280) if is_shorts else (1280, 720)
    aspect_ratio = "9:16" if is_shorts else "16:9"

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.TEMP_DIR, exist_ok=True)

    ai_title, badge, queries, visual_prompt, accent = _plan_thumbnail_content(
        scenes, language, script_model, script_api_key, custom_title=custom_title
    )
    cleaned_custom = (custom_title or "").strip()
    if cleaned_custom:
        if str(language).lower() == "hindi" and not _has_devanagari(cleaned_custom) and _has_devanagari(ai_title):
            final_title = ai_title
        else:
            final_title = cleaned_custom
    else:
        final_title = ai_title

    raw_bg = os.path.join(config.TEMP_DIR, "_thumb_bg.jpg")
    if custom_bg_path and os.path.exists(custom_bg_path):
        im = Image.open(custom_bg_path).convert("RGB")
        im = ImageOps.fit(im, (width, height), method=Image.Resampling.LANCZOS)
        im.save(raw_bg, "JPEG", quality=95)
        status_note = "Thumbnail generated from your Uploaded Image + 3D Gold Hindi Title!"
    else:
        gemini_ok, gemini_note = _try_gemini_image_generation(visual_prompt, aspect_ratio, script_api_key, raw_bg)
        if gemini_ok:
            status_note = f"Thumbnail generated with {gemini_note}!"
        elif _fetch_hf_flux_schnell(visual_prompt, width, height, raw_bg):
            status_note = "Thumbnail generated with Gemini AI Prompt + HuggingFace FLUX.1-schnell + 3D Gold Hindi Title!"
        elif _fetch_pollinations_flux_clean(visual_prompt, width, height, raw_bg):
            status_note = "Thumbnail generated with Gemini AI Prompt + Pollinations Flux AI + 3D Gold Hindi Title!"
        else:
            # Fallback to Local ComfyUI RTX 2070 Super GPU or stock if Pollinations is unreachable
            comfy_used = False
            try:
                if comfyui_client.is_comfyui_available():
                    comfy_base = os.path.join(config.TEMP_DIR, "_thumb_comfy")
                    comfy_img = comfyui_client.generate_video_for_scene(
                        visual_prompt, width, height, comfy_base, prefer_image_only=True
                    )
                    if os.path.exists(comfy_img):
                        Image.open(comfy_img).convert("RGB").resize((width, height), Image.Resampling.LANCZOS).save(raw_bg, "JPEG", quality=94)
                        comfy_used = True
            except Exception:
                comfy_used = False

            if comfy_used:
                status_note = f"Thumbnail generated with Gemini AI Prompt + Local RTX 2070 Super ComfyUI AI Art ({gemini_note})"
            else:
                ai_ok = _fetch_script_matched_image(visual_prompt, width, height, 0, raw_bg)
                if not ai_ok:
                    for q in queries:
                        if _fetch_openverse_image(q, width, height, 0, raw_bg) or _fetch_wikimedia_image(q, width, height, 0, raw_bg):
                            break
                status_note = f"Thumbnail generated with Gemini AI Prompt + AI Artwork ({gemini_note})."

    suffix = "9x16" if is_shorts else "16x9"
    out_path = os.path.join(config.OUTPUT_DIR, f"thumbnail_{suffix}.jpg")

    if not _render_thumbnail_with_edge(raw_bg, final_title, badge, accent, width, height, out_path):
        im = Image.open(raw_bg).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        im.save(out_path, format="JPEG", quality=94)

    return out_path, status_note
