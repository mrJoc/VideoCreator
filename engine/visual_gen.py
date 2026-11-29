import io
import os
import random
import re
import urllib.parse
from typing import List
import requests
from PIL import Image, ImageDraw
import config
from engine import comfyui_client

_HTTP_HEADERS = {"User-Agent": "LocalAIVideoStudio/1.0"}


def _extract_search_keywords(prompt: str, max_words: int = 5) -> str:
    """Extract clean, high-signal English keywords from a visual prompt for image/video search."""
    stop_words = {
        "a", "an", "the", "in", "on", "at", "of", "with", "and", "or", "for", "to", "from",
        "is", "are", "was", "were", "cinematic", "scene", "shot", "angle", "lighting",
        "widescreen", "vertical", "portrait", "framing", "high", "detail", "detailed",
        "camera", "soft", "dramatic", "atmosphere", "atmospheric", "16", "9", "ultra",
    }
    words = re.findall(r"[a-zA-Z]{3,}", (prompt or "").lower())
    keywords = [w for w in words if w not in stop_words]
    if not keywords:
        return "nature landscape"
    return " ".join(keywords[:max_words])


def _fit_image_to_resolution(img: Image.Image, width: int, height: int) -> Image.Image:
    """Center-crop and resize an image cleanly to exact target (width, height)."""
    img = img.convert("RGB")
    src_w, src_h = img.size
    target_ratio = width / float(height)
    src_ratio = src_w / float(src_h)

    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, src_h))
    elif src_ratio < target_ratio:
        new_h = int(src_w / target_ratio)
        top = (src_h - new_h) // 2
        img = img.crop((0, top, src_w, top + new_h))

    return img.resize((width, height), Image.Resampling.LANCZOS)


def _create_fallback_image(width: int, height: int, scene_index: int) -> Image.Image:
    """Generate a rich cinematic gradient + bokeh fallback image if completely offline."""
    img = Image.new("RGB", (width, height), (24, 32, 54))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        ratio = y / float(max(1, height - 1))
        r = int(24 + 55 * ratio)
        g = int(32 + 35 * ratio)
        b = int(54 + 65 * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    rng = random.Random(scene_index + 101)
    for _ in range(12):
        cx = rng.randint(0, width)
        cy = rng.randint(0, height)
        rad = rng.randint(40, 160)
        color = (rng.randint(80, 180), rng.randint(70, 150), rng.randint(120, 220))
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=color, width=2)
    return img


def _download_image_to_path(url: str, width: int, height: int, out_path: str, timeout: int = 18) -> bool:
    try:
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout, allow_redirects=True)
        ctype = resp.headers.get("content-type", "").lower()
        if resp.status_code == 200 and "image" in ctype and len(resp.content) > 5000:
            img = Image.open(io.BytesIO(resp.content))
            fitted = _fit_image_to_resolution(img, width, height)
            fitted.save(out_path, format="JPEG", quality=92)
            return True
    except Exception:
        pass
    return False


def _fetch_openverse_image(query: str, width: int, height: int, scene_index: int, out_path: str) -> bool:
    try:
        resp = requests.get(
            "https://api.openverse.org/v1/images/",
            params={"q": query, "page_size": 5},
            headers=_HTTP_HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            if results:
                pick = results[scene_index % len(results)]
                img_url = pick.get("url")
                if img_url and _download_image_to_path(img_url, width, height, out_path):
                    return True
    except Exception:
        pass
    return False


def _fetch_wikimedia_image(query: str, width: int, height: int, scene_index: int, out_path: str) -> bool:
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": 6,
                "gsrlimit": 5,
                "prop": "imageinfo",
                "iiprop": "url|mime",
                "format": "json",
            },
            headers=_HTTP_HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            pages = list((resp.json().get("query", {}).get("pages", {}) or {}).values())
            bad_terms = ("logo", "flag", "map", "emblem", "crest", "coat_of_arms", "icon", "diagram", "chart", "kit", "jersey", ".svg")
            for offset in range(len(pages)):
                page = pages[(scene_index + offset) % len(pages)]
                title_lower = (page.get("title") or "").lower()
                info = (page.get("imageinfo") or [{}])[0]
                mime = info.get("mime", "").lower()
                img_url = info.get("url", "")
                if any(b in title_lower or b in img_url.lower() for b in bad_terms):
                    continue
                if img_url and ("jpeg" in mime or "png" in mime or "webp" in mime):
                    if _download_image_to_path(img_url, width, height, out_path):
                        return True
    except Exception:
        pass
    return False


def _fetch_coverr_video(query: str, coverr_api_key: str, width: int, height: int, scene_index: int, out_mp4: str) -> bool:
    """Fetch a copyright-safe HD MP4 stock video from Coverr.co when COVERR_API_KEY is configured."""
    clean_key = (coverr_api_key or "").strip() or os.environ.get("COVERR_API_KEY", "").strip()
    if not clean_key:
        return False

    want_vertical = height > width
    try:
        resp = requests.get(
            "https://api.coverr.co/videos",
            params={"api_key": clean_key, "query": query, "urls": "true", "page_size": 6},
            headers=_HTTP_HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            hits = [h for h in resp.json().get("hits", []) if not h.get("is_premium")]
            if not hits:
                return False
            oriented = [h for h in hits if bool(h.get("is_vertical")) == want_vertical]
            pool = oriented or hits
            pick = pool[scene_index % len(pool)]
            urls = pick.get("urls") or {}
            mp4_url = urls.get("mp4") or urls.get("mp4_preview")
            if mp4_url:
                dl = requests.get(mp4_url, headers=_HTTP_HEADERS, timeout=45)
                if dl.status_code == 200 and len(dl.content) > 20000:
                    with open(out_mp4, "wb") as f:
                        f.write(dl.content)
                    return True
    except Exception:
        pass
    return False


def _fetch_pexels_video(query: str, pexels_api_key: str, width: int, height: int, scene_index: int, out_mp4: str) -> bool:
    clean_key = (pexels_api_key or "").strip() or os.environ.get("PEXELS_API_KEY", "").strip()
    if not clean_key:
        raise ValueError("Pexels API Key is required for Pexels Free HD Stock Videos (get a free key at pexels.com/api).")

    orientation = "portrait" if height > width else "landscape"
    try:
        resp = requests.get(
            "https://api.pexels.com/videos/search",
            params={"query": query, "orientation": orientation, "per_page": 5},
            headers={"Authorization": clean_key, "User-Agent": _HTTP_HEADERS["User-Agent"]},
            timeout=15,
        )
        if resp.status_code == 401:
            raise PermissionError("Invalid Pexels API Key (401).")
        if resp.status_code == 200:
            videos = resp.json().get("videos", [])
            if videos:
                vid = videos[scene_index % len(videos)]
                files = vid.get("video_files", [])
                # Prefer HD mp4
                mp4_files = [f for f in files if f.get("file_type") == "video/mp4" and f.get("link")]
                mp4_files.sort(key=lambda f: abs((f.get("width") or 0) - width))
                if mp4_files:
                    dl = requests.get(mp4_files[0]["link"], timeout=45)
                    if dl.status_code == 200 and len(dl.content) > 10000:
                        with open(out_mp4, "wb") as f:
                            f.write(dl.content)
                        return True
    except (ValueError, PermissionError):
        raise
    except Exception:
        pass
    return False


def _extract_place_query(script_text: str, prompt: str) -> str:
    """Extract capitalized proper nouns / real-world place names for accurate photo lookup."""
    combined = f"{prompt or ''} {script_text or ''}"
    # Capture multi-word or single capitalized place/entity names (e.g. Kuari Pass, Chopta, Tungnath)
    stop_caps = {
        "The", "A", "An", "In", "On", "At", "Of", "And", "With", "From", "Scene", "Narration",
        "Visual", "Cinematic", "Dramatic", "High", "Ultra", "Shot", "Angle", "Camera", "Wide",
    }
    matches = re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b", combined)
    filtered = []
    for m in matches:
        words = [w for w in m.split() if w not in stop_caps]
        if words:
            filtered.append(" ".join(words))
    return " ".join(filtered[:3]).strip()


def _fetch_script_matched_image(
    prompt: str,
    width: int,
    height: int,
    scene_index: int,
    out_path: str,
    script_text: str = "",
) -> str:
    keywords = _extract_search_keywords(prompt, max_words=4)
    place_query = _extract_place_query(script_text, prompt)
    encoded_prompt = urllib.parse.quote(prompt, safe="")
    seed = random.randint(1, 999999)

    combined_lower = f"{prompt} {script_text}".lower()
    is_sports_or_action = any(
        w in combined_lower
        for w in ("football", "soccer", "cricket", "stadium", "player", "match", "goal", "league", "standings", "fight", "action", "vs ")
    )
    is_myth_or_astro = any(
        w in combined_lower
        for w in (
            "तंत्र", "मंत्र", "ज्योतिष", "शनि", "राहु", "वास्तु", "महाभारत", "रामायण", "शिव", "कृष्ण",
            "tantra", "mantra", "astrology", "zodiac", "shiva", "krishna", "mahabharat", "ramayan", "deity", "celestial", "cosmic",
        )
    )

    # 1. For real geographical places/temples/monuments (not sports/abstract), try Wikimedia/Openverse first
    if place_query and not is_sports_or_action and not is_myth_or_astro:
        if _fetch_wikimedia_image(place_query, width, height, scene_index, out_path):
            return out_path
        if _fetch_openverse_image(place_query, width, height, scene_index, out_path):
            return out_path

    # 2. For sports/action, try real Openverse action photos first
    if is_sports_or_action:
        sport_q = "football soccer stadium players match" if any(w in combined_lower for w in ("football", "soccer", "league", "goal", "munich", "lazio", "torino", "fc")) else keywords
        if _fetch_openverse_image(sport_q, width, height, scene_index, out_path):
            return out_path

    # 3. Custom topic-matched AI Art via Pollinations Flux (no random stock/Picsum!)
    req_h = height + 64
    pollinations_url = (
        f"{config.POLLINATIONS_IMAGE_URL.format(prompt=encoded_prompt)}"
        f"?width={width}&height={req_h}&model=flux&seed={seed}&nologo=true"
    )
    try:
        resp = requests.get(pollinations_url, headers=_HTTP_HEADERS, timeout=25, allow_redirects=True)
        ctype = resp.headers.get("content-type", "").lower()
        if resp.status_code == 200 and "image" in ctype and len(resp.content) > 5000:
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            if img.height > height:
                img = img.crop((0, 0, img.width, img.height - 64))
            fitted = _fit_image_to_resolution(img, width, height)
            fitted.save(out_path, format="JPEG", quality=92)
            return out_path
    except Exception:
        pass

    # 4. Local ComfyUI GPU fallback (always topic-matched) -> Openverse/Wikimedia -> Stylized Bokeh
    try:
        if comfyui_client.is_comfyui_available():
            base_out = os.path.splitext(out_path)[0] + "_comfy"
            c_img = comfyui_client.generate_video_for_scene(prompt, width, height, base_out, prefer_image_only=True)
            if c_img and os.path.exists(c_img):
                fitted = _fit_image_to_resolution(Image.open(c_img), width, height)
                fitted.save(out_path, format="JPEG", quality=92)
                return out_path
    except Exception:
        pass

    if _fetch_openverse_image(keywords, width, height, scene_index, out_path):
        return out_path
    if _fetch_wikimedia_image(keywords, width, height, scene_index, out_path):
        return out_path

    fallback = _create_fallback_image(width, height, scene_index)
    fallback.save(out_path, format="JPEG", quality=90)
    return out_path


def generate_visuals(
    scenes: List[dict],
    video_format: str,
    visual_engine: str,
    temp_dir: str,
    pexels_api_key: str = "",
) -> List[str]:
    """
    Generate or fetch script-matched visual assets for each scene:
    - Smart Script-Matched Visuals: Pollinations AI -> Openverse -> Wikimedia Commons
    - Pexels Free HD Stock Videos: Real MP4 clips matching each scene's keywords
    - Local ComfyUI Text-to-Video: LTX-Video / Wan 2.1
    """
    os.makedirs(temp_dir, exist_ok=True)
    width, height = config.RESOLUTIONS[video_format]
    visual_paths: List[str] = []

    use_comfy = "ComfyUI" in (visual_engine or "")
    use_pexels = "Pexels" in (visual_engine or "")

    coverr_key = os.environ.get("COVERR_API_KEY", "").strip()

    for idx, scene in enumerate(scenes):
        prompt = scene["visual_prompt"]
        script_txt = scene.get("script_text") or scene.get("hindi_text") or ""
        if use_comfy:
            base_out = os.path.join(temp_dir, f"scene_{idx + 1}")
            actual_path = comfyui_client.generate_video_for_scene(prompt, width, height, base_out)
            visual_paths.append(actual_path)
        elif use_pexels:
            keywords = _extract_place_query(script_txt, prompt) or _extract_search_keywords(prompt, max_words=3)
            out_mp4 = os.path.join(temp_dir, f"scene_{idx + 1}.mp4")
            if _fetch_pexels_video(keywords, pexels_api_key, width, height, idx, out_mp4):
                visual_paths.append(out_mp4)
            else:
                out_jpg = os.path.join(temp_dir, f"scene_{idx + 1}.jpg")
                _fetch_script_matched_image(prompt, width, height, idx, out_jpg, script_text=script_txt)
                visual_paths.append(out_jpg)
        else:
            if coverr_key:
                keywords = _extract_search_keywords(prompt, max_words=2)
                out_mp4 = os.path.join(temp_dir, f"scene_{idx + 1}.mp4")
                if _fetch_coverr_video(keywords, coverr_key, width, height, idx, out_mp4):
                    visual_paths.append(out_mp4)
                    continue
            out_path = os.path.join(temp_dir, f"scene_{idx + 1}.jpg")
            _fetch_script_matched_image(prompt, width, height, idx, out_path, script_text=script_txt)
            visual_paths.append(out_path)

    return visual_paths
