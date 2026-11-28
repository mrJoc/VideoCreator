import os
import shutil
from typing import List
import numpy as np
from PIL import Image
import config
from engine.music_manager import get_background_music_track, get_outro_music_track, mix_voice_with_bgm

# Support both MoviePy v2.x and v1.x imports
try:
    from moviepy import AudioFileClip, ImageClip, VideoFileClip, concatenate_videoclips, vfx
    MOVIEPY_V2 = True
except ImportError:
    from moviepy.editor import AudioFileClip, ImageClip, VideoFileClip, concatenate_videoclips, vfx
    MOVIEPY_V2 = False


def _set_clip_duration(clip, duration: float):
    return clip.with_duration(duration) if MOVIEPY_V2 else clip.set_duration(duration)


def _set_clip_audio(clip, audio_clip):
    return clip.with_audio(audio_clip) if MOVIEPY_V2 else clip.set_audio(audio_clip)


def _resize_clip(clip, width: int, height: int):
    return clip.resized((width, height)) if MOVIEPY_V2 else clip.resize((width, height))


def _make_ken_burns_clip(image_path: str, duration: float, width: int, height: int, scene_index: int = 0, zoom_amount: float = 0.14):
    """
    Create a dynamic Ken Burns animation (alternating Zoom-In, Pan-Right, Zoom-Out, Pan-Left)
    with smooth fade-in/out so every scene looks like an engaging motion video.
    """
    overscan_w = int(width * 1.16)
    overscan_h = int(height * 1.16)
    base_img = Image.open(image_path).convert("RGB").resize((overscan_w, overscan_h), Image.Resampling.LANCZOS)
    base_clip = ImageClip(np.array(base_img))
    base_clip = _set_clip_duration(base_clip, duration)

    mode = scene_index % 4

    def _transform_frame(get_frame, t):
        progress = min(1.0, max(0.0, t / max(duration, 0.01)))
        frame = get_frame(t)

        if mode == 0:  # Smooth Zoom In
            scale = 1.0 + zoom_amount * progress
            cw, ch = int(width / scale * 1.16), int(height / scale * 1.16)
            x1 = (overscan_w - cw) // 2
            y1 = (overscan_h - ch) // 2
        elif mode == 1:  # Smooth Pan Left -> Right
            cw, ch = width, height
            x1 = int((overscan_w - cw) * progress)
            y1 = (overscan_h - ch) // 2
        elif mode == 2:  # Smooth Zoom Out
            scale = 1.0 + zoom_amount * (1.0 - progress)
            cw, ch = int(width / scale * 1.16), int(height / scale * 1.16)
            x1 = (overscan_w - cw) // 2
            y1 = (overscan_h - ch) // 2
        else:  # Smooth Pan Right -> Left
            cw, ch = width, height
            x1 = int((overscan_w - cw) * (1.0 - progress))
            y1 = (overscan_h - ch) // 2

        cw = max(1, min(overscan_w - x1, cw))
        ch = max(1, min(overscan_h - y1, ch))
        cropped = Image.fromarray(frame[y1:y1 + ch, x1:x1 + cw])
        resized = cropped.resize((width, height), Image.Resampling.BILINEAR)
        arr = np.array(resized)

        # Subtle 0.35s fade-in / fade-out transition
        fade_len = min(0.35, duration * 0.25)
        if t < fade_len:
            alpha = t / max(fade_len, 0.01)
            arr = (arr * alpha).astype(np.uint8)
        elif t > duration - fade_len:
            alpha = max(0.0, (duration - t) / max(fade_len, 0.01))
            arr = (arr * alpha).astype(np.uint8)
        return arr

    if MOVIEPY_V2:
        return base_clip.transform(_transform_frame)
    return base_clip.fl(_transform_frame)


def assemble_video(
    visual_paths: List[str],
    audio_paths: List[str],
    video_format: str,
    output_path: str,
    temp_dir: str,
    scenes: List[dict] = None,
    bgm_mood: str = "Auto-Detect from Script",
    bgm_volume: float = 0.30,
    uploaded_bgm_path: str = None,
) -> str:
    """
    Match each visual clip's duration to its corresponding voiceover clip,
    mix mood-matched background music at 30% volume, concatenate all scenes,
    export to MP4 (24fps, H.264, AAC), and clean up temp/.
    """
    if len(visual_paths) != len(audio_paths):
        raise ValueError("Mismatch between number of visual clips and audio clips.")

    width, height = config.RESOLUTIONS[video_format]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    scene_clips = []
    audio_clips = []

    try:
        # Calculate total duration and mix BGM across the full voiceover track if enabled
        raw_durations = []
        for aud_path in audio_paths:
            ac = AudioFileClip(aud_path)
            raw_durations.append(max(0.5, float(ac.duration)))
            ac.close()
        total_duration = sum(raw_durations)

        bgm_path, _resolved_mood = get_background_music_track(
            scenes=scenes or [],
            selected_mood=bgm_mood,
            duration_sec=total_duration,
            temp_dir=temp_dir,
            uploaded_music_path=uploaded_bgm_path,
        )

        # Concatenate scene voiceovers -> mix with 30% BGM -> attach to concatenated visuals
        for idx, (vis_path, aud_path) in enumerate(zip(visual_paths, audio_paths)):
            audio_clip = AudioFileClip(aud_path)
            audio_clips.append(audio_clip)
            duration = max(0.5, float(audio_clip.duration))

            ext = os.path.splitext(vis_path)[1].lower()
            if ext in (".mp4", ".mov", ".webm", ".mkv"):
                v_clip = VideoFileClip(vis_path)
                v_clip = _resize_clip(v_clip, width, height)
                if v_clip.duration >= duration:
                    v_clip = v_clip.subclipped(0, duration) if MOVIEPY_V2 else v_clip.subclip(0, duration)
                else:
                    # Loop AI video clip seamlessly to match voiceover duration
                    repeats = int(duration // max(0.2, float(v_clip.duration))) + 1
                    looped = concatenate_videoclips([v_clip] * repeats, method="compose")
                    v_clip = looped.subclipped(0, duration) if MOVIEPY_V2 else looped.subclip(0, duration)
            else:
                v_clip = _make_ken_burns_clip(vis_path, duration, width, height, scene_index=idx)

            v_clip = _set_clip_audio(v_clip, audio_clip)
            scene_clips.append(v_clip)

        final_clip = concatenate_videoclips(scene_clips, method="compose")
        voice_dur = float(final_clip.duration or total_duration)
        outro_path = get_outro_music_track()
        outro_tail_sec = 3.0 if outro_path else 0.0

        if outro_path:
            try:
                last_frame = final_clip.get_frame(max(0.0, voice_dur - 0.05))
                tail_clip = _set_clip_duration(ImageClip(last_frame), outro_tail_sec)
                if MOVIEPY_V2:
                    tail_clip = tail_clip.with_effects([vfx.FadeOut(1.5)])
                else:
                    tail_clip = tail_clip.fx(vfx.fadeout, 1.5)
                scene_clips.append(tail_clip)
                final_clip = concatenate_videoclips([final_clip, tail_clip], method="compose")
            except Exception:
                outro_path = None
                outro_tail_sec = 0.0

        if (bgm_path and float(bgm_volume) > 0.01) or outro_path:
            voice_only_wav = os.path.join(temp_dir, "_voice_full.wav")
            mixed_mp3 = os.path.join(temp_dir, "_voice_with_bgm.mp3")
            final_clip.audio.write_audiofile(voice_only_wav, fps=44100, logger=None)
            mixed_path = mix_voice_with_bgm(
                voice_only_wav,
                bgm_path,
                mixed_mp3,
                bgm_volume=bgm_volume,
                outro_path=outro_path,
                voice_duration_sec=voice_dur,
                outro_tail_sec=outro_tail_sec,
            )
            mixed_audio = AudioFileClip(mixed_path)
            audio_clips.append(mixed_audio)
            final_clip = _set_clip_audio(final_clip, mixed_audio)

        final_clip.write_videofile(
            output_path,
            fps=config.DEFAULT_FPS,
            codec="libx264",
            audio_codec="aac",
            threads=4,
            logger=None,
        )
        final_clip.close()
    finally:
        for c in scene_clips:
            try:
                c.close()
            except Exception:
                pass
        for a in audio_clips:
            try:
                a.close()
            except Exception:
                pass

        # Auto-cleanup temporary files after rendering
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)

    return output_path
