import argparse
import datetime
import os
import shutil
import config
from engine.script_gen import generate_script_and_scenes
from engine.voice_gen import generate_voiceovers
from engine.visual_gen import generate_visuals
from engine.video_editor import assemble_video
from engine.thumbnail_gen import generate_ai_thumbnail
from engine.trending_agent import (
    fetch_trending_topics,
    generate_youtube_seo_metadata,
    record_published_topic,
)
from engine.youtube_uploader import get_authenticated_youtube_service, upload_video_to_youtube


def run_daily_batch(
    num_shorts: int = 5,
    num_long: int = 1,
    language: str = "Hindi",
    dry_run: bool = False,
    api_key: str = "",
) -> list:
    """
    Daily automated pipeline within YouTube Data API v3 free quota (~10,000 units/day):
    5 Shorts + 1 Long = 6 uploads (~9,900 units/day), all uploaded as 'private' with SEO + Thumbnail.
    """
    total_needed = max(0, int(num_shorts)) + max(0, int(num_long))
    if total_needed == 0:
        print("Nothing to generate (num_shorts=0, num_long=0).")
        return []

    topics = fetch_trending_topics(count=total_needed, geo="IN", language=language, api_key=api_key)
    print(f"Fetched {len(topics)} trending topics: {topics}")

    jobs = [("9:16 YouTube Shorts", 3, True, topics[i]) for i in range(min(num_shorts, len(topics)))]
    offset = len(jobs)
    for j in range(min(num_long, max(0, len(topics) - offset))):
        jobs.append(("16:9 YouTube Long", 5, False, topics[offset + j]))

    batch_dir = os.path.join(config.OUTPUT_DIR, "auto_batch_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(batch_dir, exist_ok=True)

    results = []
    for idx, (video_format, num_scenes, is_short, topic) in enumerate(jobs, start=1):
        kind = "SHORT" if is_short else "LONG"
        print(f"\n[{idx}/{len(jobs)}] Building {kind}: {topic}")

        scenes = generate_script_and_scenes(
            topic=topic,
            num_scenes=num_scenes,
            video_format=video_format,
            language=language,
            script_model=config.SCRIPT_MODELS[0],
            script_api_key=api_key,
        )
        seo = generate_youtube_seo_metadata(
            topic=topic,
            scenes=scenes,
            is_short=is_short,
            language=language,
            api_key=api_key,
        )

        job_temp = os.path.join(config.TEMP_DIR, f"auto_job_{idx}")
        audios = generate_voiceovers(
            scenes=scenes,
            agent_label=config.STORYTELLING_AGENTS[idx % len(config.STORYTELLING_AGENTS)]["label"],
            language=language,
            temp_dir=job_temp,
            voice_model=config.VOICE_MODELS[0],
            voice_speed=0.90,
            api_key=api_key,
        )
        visuals = generate_visuals(
            scenes=scenes,
            video_format=video_format,
            visual_engine=config.VISUAL_ENGINES[0],
            temp_dir=job_temp,
        )

        out_mp4 = os.path.join(batch_dir, f"{idx}_{kind.lower()}.mp4")
        assemble_video(
            visual_paths=visuals,
            audio_paths=audios,
            video_format=video_format,
            output_path=out_mp4,
            temp_dir=job_temp,
            scenes=scenes,
            bgm_mood="Auto-Detect from Script",
            bgm_volume=config.DEFAULT_BGM_VOLUME,
        )

        thumb_fmt = "9:16 Shorts Cover (720x1280)" if is_short else "16:9 YouTube Thumbnail (1280x720)"
        thumb_path, thumb_note = generate_ai_thumbnail(
            scenes=scenes,
            thumb_format=thumb_fmt,
            language=language,
            custom_title="",
            script_model=config.SCRIPT_MODELS[0],
            script_api_key=api_key,
        )
        out_thumb = os.path.join(batch_dir, f"{idx}_{kind.lower()}_thumb.jpg")
        shutil.copy2(thumb_path, out_thumb)

        upload_info = {"status": "dry_run", "privacy": "private", "url": ""}
        if not dry_run:
            upload_info = upload_video_to_youtube(
                video_path=out_mp4,
                thumbnail_path=out_thumb,
                title=str(seo["title"]),
                description=str(seo["description"]),
                tags=list(seo["tags"]),
                privacy_status="private",
            )
            record_published_topic({
                "timestamp": datetime.datetime.now().isoformat(),
                "topic": topic,
                "kind": kind,
                "title": seo["title"],
                "youtube_url": upload_info.get("url", ""),
            })

        print(f"Done [{kind}] Title: {seo['title']} | Video: {out_mp4} | Thumb Note: {thumb_note} | Upload: {upload_info}")
        results.append({"topic": topic, "kind": kind, "seo": seo, "video": out_mp4, "thumb": out_thumb, "upload": upload_info})

    return results


def main():
    parser = argparse.ArgumentParser(description="Automated Daily Trending VideoCreator -> YouTube Private Publisher")
    parser.add_argument("--shorts", type=int, default=5, help="Number of 9:16 Shorts per day (default: 5)")
    parser.add_argument("--long", type=int, default=1, help="Number of 16:9 Long videos per day (default: 1)")
    parser.add_argument("--language", type=str, default="Hindi", choices=["Hindi", "English"])
    parser.add_argument("--dry-run", action="store_true", help="Generate videos & SEO locally without uploading to YouTube")
    parser.add_argument("--auth-only", action="store_true", help="Run 1-time YouTube OAuth login to save token.json")
    args = parser.parse_args()

    if args.auth_only:
        get_authenticated_youtube_service()
        print("YouTube OAuth authenticated and token.json saved successfully!")
        return

    run_daily_batch(
        num_shorts=args.shorts,
        num_long=args.long,
        language=args.language,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
