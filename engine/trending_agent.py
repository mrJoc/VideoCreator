import json
import os
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Set
import requests
from openai import OpenAI
import config
from engine.script_gen import _discover_gemini_models, _extract_json_payload

_HISTORY_PATH = os.path.join(config.BASE_DIR, "published_history.json")


def load_published_topics(history_path: str = _HISTORY_PATH) -> Set[str]:
    if not os.path.exists(history_path):
        return set()
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {str(item.get("topic", "")).strip().lower() for item in data if isinstance(item, dict)}
    except Exception:
        return set()


def record_published_topic(entry: dict, history_path: str = _HISTORY_PATH) -> None:
    items = []
    if os.path.exists(history_path):
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                items = loaded
        except Exception:
            items = []
    items.append(entry)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def _fetch_rss_titles(url: str, limit: int = 20) -> List[str]:
    titles: List[str] = []
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200 and resp.text:
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item/title"):
                txt = (item.text or "").strip()
                if txt and txt not in titles:
                    # Strip trailing source name from Google News titles
                    clean = re.split(r"\s+-\s+", txt)[0].strip()
                    if clean and clean not in titles:
                        titles.append(clean)
                if len(titles) >= limit:
                    break
    except Exception:
        pass
    return titles


def _brainstorm_trending_topics(needed: int, avoid: Set[str], language: str, api_key: str) -> List[str]:
    key = (api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    attempts = []
    if key:
        gem = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=key)
        for m in _discover_gemini_models(key)[:5]:
            attempts.append((gem, m, True))
    ol = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
    attempts.append((ol, config.OLLAMA_PRIMARY_MODEL, True))

    avoid_sample = ", ".join(list(avoid)[:15])
    prompt = (
        f"Return valid JSON ONLY with key 'topics' containing {needed} high-CTR trending Indian YouTube "
        f"storytelling/mystery/travel/mythology/tech video topics in {language}. "
        f"Avoid these already used topics: [{avoid_sample}]."
    )
    for client, model_name, use_json in attempts:
        try:
            kwargs = {"model": model_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.8}
            if use_json:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            data = _extract_json_payload(resp.choices[0].message.content)
            raw = data.get("topics") or []
            if isinstance(raw, list) and raw:
                return [str(t).strip() for t in raw if str(t).strip() and str(t).strip().lower() not in avoid][:needed]
        except Exception:
            continue
    return [
        "Uttarakhand ke 5 Sabse Rahasyamayi Treks",
        "Space ka Sabse Bada Black Hole Rahasya",
        "Mahabharat ka Sabse Anokha Shrap",
        "AI kaise badal raha hai hamari duniya",
        "Bharat ke 5 Sabse Prachin Mandir",
        "Samudra ki Gahrai ka Anjana Sach",
    ][:needed]


def fetch_trending_topics(
    count: int = 6,
    geo: str = "IN",
    language: str = "Hindi",
    api_key: str = "",
) -> List[str]:
    """Fetch fresh, non-duplicate trending topics from Google Trends / News RSS + AI fallback."""
    used = load_published_topics()
    candidates: List[str] = []

    for rss_url in [
        f"https://trends.google.com/trending/rss?geo={geo}",
        f"https://news.google.com/rss?hl=hi&gl={geo}&ceid={geo}:hi",
    ]:
        for t in _fetch_rss_titles(rss_url, limit=25):
            # Keep only Latin (English/Hinglish) or Devanagari (Hindi) topics; skip regional scripts
            has_valid_script = bool(re.search(r"[A-Za-z0-9\u0900-\u097F]", t))
            has_other_indic = bool(re.search(r"[\u0980-\u0D7F]", t))
            if has_valid_script and not has_other_indic and t.lower() not in used and t not in candidates:
                candidates.append(t)

    if len(candidates) < count:
        extra = _brainstorm_trending_topics(count - len(candidates) + 2, used | {c.lower() for c in candidates}, language, api_key)
        for t in extra:
            if t.lower() not in used and t not in candidates:
                candidates.append(t)

    return candidates[:count]


def generate_youtube_seo_metadata(
    topic: str,
    scenes: List[dict],
    is_short: bool = False,
    language: str = "Hindi",
    api_key: str = "",
) -> Dict[str, object]:
    """Generate high-CTR YouTube Title, SEO Description, Tags, and Hashtags."""
    summary = " ".join((s.get("script_text") or "") for s in scenes[:3])[:600]
    key = (api_key or "").strip() or config.DEFAULT_GEMINI_API_KEY
    attempts = []
    if key:
        gem = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=key)
        for m in _discover_gemini_models(key)[:5]:
            attempts.append((gem, m, True))
    ol = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
    attempts.append((ol, config.OLLAMA_PRIMARY_MODEL, True))

    kind = "YouTube Short (vertical, under 60s)" if is_short else "YouTube Long Storytelling Video"
    prompt = (
        f"Generate viral YouTube SEO metadata in {language} for this {kind} on topic '{topic}'. "
        f"Script snippet: '{summary}'. Return valid JSON ONLY:\n"
        "{\n"
        '  "title": "catchy clickable title under 85 characters",\n'
        '  "description": "engaging 3-4 line video description with call-to-action",\n'
        '  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],\n'
        '  "hashtags": ["#Shorts", "#HindiStories", "#Trending"]\n'
        "}"
    )

    for client, model_name, use_json in attempts:
        try:
            kwargs = {"model": model_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.6}
            if use_json:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            data = _extract_json_payload(resp.choices[0].message.content)
            title = str(data.get("title") or topic).strip()[:95]
            if is_short and "#shorts" not in title.lower():
                title = f"{title[:85]} #Shorts"
            elif not is_short:
                title = re.sub(r"\[?\s*#?shorts\s*\]?", "", title, flags=re.IGNORECASE).strip()
            hashtags = [str(h).strip() for h in (data.get("hashtags") or []) if str(h).strip()]
            if is_short and "#Shorts" not in hashtags:
                hashtags.insert(0, "#Shorts")
            elif not is_short:
                hashtags = [h for h in hashtags if "shorts" not in h.lower()]
            tags = [str(t).strip() for t in (data.get("tags") or []) if str(t).strip()][:15]
            desc_body = str(data.get("description") or topic).strip()
            full_desc = f"{desc_body}\n\n{' '.join(hashtags[:10])}".strip()
            return {"title": title, "description": full_desc, "tags": tags, "hashtags": hashtags}
        except Exception:
            continue

    fallback_tags = ["Hindi Story", "Trending", "YouTube India", topic[:30]]
    fallback_hash = ["#Shorts", "#Trending", "#HindiStory"] if is_short else ["#Trending", "#HindiStory", "#Documentary"]
    title = f"{topic[:82]} #Shorts" if is_short else topic[:95]
    return {
        "title": title,
        "description": f"{topic}\n\nSubscribe for more stories!\n\n{' '.join(fallback_hash)}",
        "tags": fallback_tags,
        "hashtags": fallback_hash,
    }
