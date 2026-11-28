import os
import gradio as gr
import config
from engine.script_gen import (
    generate_script_and_scenes,
    format_scenes_for_editor,
    parse_scenes_from_editor,
    plan_scenes_from_pasted_script,
)
from engine.voice_gen import (
    extract_preview_script,
    generate_single_model_sample,
    generate_voiceovers,
)
from engine.visual_gen import generate_visuals
from engine.video_editor import assemble_video
from engine.thumbnail_gen import generate_ai_thumbnail

STUDIO_CSS = """
.studio-header {
    background: linear-gradient(135deg, #111827 0%, #1e293b 55%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 18px 24px;
    margin-bottom: 14px;
    color: #f8fafc;
}
.studio-header h1 {
    margin: 0 0 6px 0;
    font-size: 24px;
    font-weight: 700;
    color: #f97316;
}
.studio-header p {
    margin: 0;
    font-size: 14px;
    color: #cbd5e1;
}
.step-card {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 14px;
}
"""


def check_voicestudio_status(voicestudio_url: str):
    running = is_voicestudio_running(voicestudio_url)
    if running:
        voices = list_voicestudio_voices(voicestudio_url)
        return (
            gr.update(choices=voices, value=voices[0]),
            f"VoiceStudio Connected at {voicestudio_url}! Found {len(voices)} voices. (Ensure Model Catalogue licence is accepted at {voicestudio_url})",
        )
    return (
        gr.update(choices=["onyx"], value="onyx"),
        f"VoiceStudio not detected at {voicestudio_url}. Start VoiceStudio or select 'Edge-TTS Free' from the dropdown.",
    )


def step1_generate_script(
    topic: str,
    language: str,
    num_scenes: int,
    video_format: str,
    script_model: str,
    script_api_key: str,
    progress=gr.Progress(),
):
    if not topic or not topic.strip():
        raise gr.Error("Please enter a topic or idea first.")

    try:
        progress(0.25, desc=f"Writing natural spoken {language} script via {script_model}...")
        scenes = generate_script_and_scenes(
            topic,
            int(num_scenes),
            video_format,
            language=language,
            script_model=script_model,
            script_api_key=script_api_key,
        )
        editable_text = format_scenes_for_editor(scenes)
        progress(1.0, desc="Script ready! Review/edit on the right, then go to Tab 2 (Voice Audition).")
        return (
            editable_text,
            f"Step 1 Complete: Natural {language} script generated ({len(scenes)} scenes) using {script_model}.",
        )
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Script Generation Error: {exc}")


def step1b_use_pasted_script(
    pasted_script_text: str,
    video_format: str,
    progress=gr.Progress(),
):
    if not pasted_script_text or not pasted_script_text.strip():
        raise gr.Error("Please paste your script first.")

    try:
        progress(0.30, desc="Splitting pasted script into scenes & planning matching visuals...")
        scenes = plan_scenes_from_pasted_script(pasted_script_text, video_format)
        editable_text = format_scenes_for_editor(scenes)
        progress(1.0, desc="Pasted script approved & formatted into scenes!")
        return (
            editable_text,
            f"Step 1 Complete (Pasted Script): Prepared {len(scenes)} scenes with matching visual prompts. Proceed to Step 2!",
        )
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Pasted Script Error: {exc}")


def step2a_listen_selected_model(
    script_editor_text: str,
    language: str,
    voice_model: str,
    selected_agent_label: str,
    voice_speed: str,
    script_api_key: str = "",
    progress=gr.Progress(),
):
    if not script_editor_text or not script_editor_text.strip():
        raise gr.Error("Please generate a script in Step 1 first.")

    try:
        scenes = parse_scenes_from_editor(script_editor_text)
        sample_text = extract_preview_script(scenes, max_words=145)
        word_count = len(sample_text.split())
        speed_val = float(str(voice_speed).replace("x", "").strip())

        progress(0.30, desc=f"Generating ~1 min sample ({word_count} words @ {speed_val}x) with {voice_model}...")
        sample_path = generate_single_model_sample(
            sample_text=sample_text,
            agent_label=selected_agent_label,
            language=language,
            temp_dir=config.TEMP_DIR,
            voice_model=voice_model,
            voice_speed=speed_val,
            api_key=script_api_key,
        )
        progress(1.0, desc="Sample ready!")
        return (
            gr.update(value=sample_path, label=f"Sample Preview: {voice_model} ({selected_agent_label} @ {speed_val}x)"),
            f"Sample ready for '{voice_model}' at {speed_val}x ({word_count} words). If it sounds great, go to 'Step 3: Video Render'!",
        )
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Voice Sample Error: {exc}")


def select_default_agent(agent_label: str):
    return (
        gr.update(value=agent_label),
        f"Default voice set to: {agent_label}",
    )


def step3_generate_video(
    script_editor_text: str,
    language: str,
    video_format: str,
    voice_model: str,
    voice_speed: str,
    selected_agent_label: str,
    visual_engine: str,
    pexels_api_key: str,
    bgm_mood: str,
    bgm_volume_pct: int,
    uploaded_bgm_file,
    script_api_key: str = "",
    progress=gr.Progress(),
):
    if not script_editor_text or not script_editor_text.strip():
        raise gr.Error("Please complete Step 1 (Generate or Paste Script) before generating the video.")

    try:
        scenes = parse_scenes_from_editor(script_editor_text)
        output_path = os.path.join(config.OUTPUT_DIR, config.FINAL_VIDEO_FILENAME)
        speed_val = float(str(voice_speed).replace("x", "").strip())

        progress(0.25, desc=f"Generating storytelling voiceovers with {voice_model} @ {speed_val}x...")
        audio_paths = generate_voiceovers(
            scenes=scenes,
            agent_label=selected_agent_label,
            language=language,
            temp_dir=config.TEMP_DIR,
            voice_model=voice_model,
            voice_speed=speed_val,
            api_key=script_api_key,
        )

        progress(0.55, desc=f"Fetching/generating script-matched visuals ({visual_engine})...")
        visual_paths = generate_visuals(
            scenes,
            video_format,
            visual_engine,
            config.TEMP_DIR,
            pexels_api_key=pexels_api_key,
        )

        progress(0.85, desc=f"Mixing {bgm_volume_pct}% background music ({bgm_mood}) & rendering MP4...")
        final_path = assemble_video(
            visual_paths,
            audio_paths,
            video_format,
            output_path,
            config.TEMP_DIR,
            scenes=scenes,
            bgm_mood=bgm_mood,
            bgm_volume=float(bgm_volume_pct) / 100.0,
            uploaded_bgm_path=uploaded_bgm_file,
        )

        progress(1.0, desc="Done! Your AI YouTube storytelling video is ready.")
        return final_path, final_path, f"Step 3 Complete: Video generated with {bgm_volume_pct}% BGM ({bgm_mood}) & {len(scenes)} scenes!"
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Video Generation Error: {exc}")


def step3b_generate_thumbnail(
    script_editor_text: str,
    topic: str,
    thumb_format: str,
    language: str,
    custom_thumb_title: str,
    script_model: str,
    script_api_key: str,
    uploaded_thumb_bg: str = "",
    progress=gr.Progress(),
):
    try:
        progress(0.3, desc=f"Designing AI Cover Photo / Thumbnail ({thumb_format})...")
        if script_editor_text and script_editor_text.strip() and "Narration:" in script_editor_text:
            scenes = parse_scenes_from_editor(script_editor_text)
        else:
            scenes = [{"script_text": topic or "Story", "visual_prompt": topic or "cinematic storytelling"}]

        thumb_path, status_note = generate_ai_thumbnail(
            scenes=scenes,
            thumb_format=thumb_format,
            language=language,
            custom_title=custom_thumb_title,
            script_model=script_model,
            script_api_key=script_api_key,
            custom_bg_path=uploaded_thumb_bg or "",
        )
        progress(1.0, desc="AI Cover Photo / Thumbnail ready!")
        return thumb_path, thumb_path, f"{thumb_format} — {status_note}"
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Thumbnail Error: {exc}")


def build_ui() -> gr.Blocks:
    agent_labels = [str(a["label"]) for a in config.STORYTELLING_AGENTS]

    with gr.Blocks(title="AI Storytelling Video Studio") as demo:
        gr.HTML(
            "<div class='studio-header'>"
            "<h1>AI Storytelling Video Studio</h1>"
            "<p>Step 1: Natural Spoken Script (Hindi / English) &rarr; Step 2: Audition Realistic Male &amp; Female Voices (~1 Min) &rarr; Step 3: Render Video</p>"
            "</div>"
        )

        status_banner = gr.Textbox(
            label="Studio Status",
            value="Ready. Start in Step 1: Enter your topic, select Hindi or English, and generate your script.",
            interactive=False,
        )

        with gr.Row():
            # Left Column: Clean 3-Tab Studio Workflow
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("Step 1: Script Studio"):
                        with gr.Row():
                            language_input = gr.Radio(
                                choices=config.LANGUAGES,
                                value="Hindi",
                                label="Script Language",
                            )
                            format_input = gr.Radio(
                                choices=list(config.RESOLUTIONS.keys()),
                                value="16:9 YouTube Long",
                                label="Video Format",
                            )
                        with gr.Tabs():
                            with gr.Tab("Option A: AI Generate Script"):
                                script_model_input = gr.Dropdown(
                                    choices=config.SCRIPT_MODELS,
                                    value=config.SCRIPT_MODELS[0],
                                    label="Script Writer AI Model (Gemini/Groq = Best Hindi, or Local Ollama)",
                                )
                                script_api_key_input = gr.Textbox(
                                    label="Enter Your API Key (Gemini or Groq)",
                                    value="",
                                    type="password",
                                    placeholder="Enter your Gemini (aistudio.google.com) or Groq (console.groq.com) API key...",
                                )
                                topic_input = gr.Textbox(
                                    label="Video Topic / Story Idea",
                                    placeholder="e.g., Shri Krishna aur Radha ji ke prem ki anokhi kahani",
                                    lines=3,
                                )
                                scenes_input = gr.Slider(
                                    minimum=2,
                                    maximum=10,
                                    step=1,
                                    value=4,
                                    label="Number of Scenes",
                                )
                                gen_script_btn = gr.Button("1A. Generate AI Script", variant="primary")

                            with gr.Tab("Option B: Paste Your Own Script"):
                                pasted_script_input = gr.Textbox(
                                    label="Paste Script (From ChatGPT / Gemini / Any Source)",
                                    placeholder="Yahan apni poori Hindi ya English script paste karein... System automatically scenes aur matching visual prompts bana dega.",
                                    lines=7,
                                )
                                use_pasted_btn = gr.Button("1B. Approve & Plan Scenes from Pasted Script", variant="primary")

                    with gr.Tab("Step 2: Voice Audition (~1 Min)"):
                        voice_model_input = gr.Dropdown(
                            choices=config.VOICE_MODELS,
                            value=config.VOICE_MODELS[0],
                            label="Voice Model / Engine (Natural Hindi & Hinglish Storytelling)",
                        )
                        selected_agent_input = gr.Dropdown(
                            choices=agent_labels,
                            value=agent_labels[0],
                            label="Storytelling Style / Persona",
                        )
                        voice_speed_input = gr.Radio(
                            choices=["0.7x", "0.8x", "0.9x", "1.0x"],
                            value="0.8x",
                            label="Voice Speed (0.7x = Slow RJ, 0.8x = Storytelling, 0.9x = Calm, 1.0x = Normal)",
                        )

                        _samples_dir = os.path.join(config.BASE_DIR, "assets", "voice_samples")
                        def _sample_file(name):
                            p = os.path.join(_samples_dir, name)
                            return p if os.path.exists(p) else None

                        with gr.Accordion("Instant Voice Showcase (Sunein aur Direct Default Select Karein)", open=True):
                            with gr.Row():
                                with gr.Column():
                                    gr.Audio(label=agent_labels[0], value=_sample_file("agent_1.mp3"), type="filepath", interactive=False)
                                    select_agent_1_btn = gr.Button("Use Agent 1 as Default", size="sm")
                                with gr.Column():
                                    gr.Audio(label=agent_labels[1], value=_sample_file("agent_2.mp3"), type="filepath", interactive=False)
                                    select_agent_2_btn = gr.Button("Use Agent 2 as Default", size="sm")
                            with gr.Row():
                                with gr.Column():
                                    gr.Audio(label=agent_labels[2], value=_sample_file("agent_3.mp3"), type="filepath", interactive=False)
                                    select_agent_3_btn = gr.Button("Use Agent 3 as Default", size="sm")
                                with gr.Column():
                                    gr.Audio(label=agent_labels[3], value=_sample_file("agent_4.mp3"), type="filepath", interactive=False)
                                    select_agent_4_btn = gr.Button("Use Agent 4 as Default", size="sm")

                        listen_selected_btn = gr.Button("2A. Listen Sample of Your Script (Selected Voice)", variant="primary")
                        selected_sample_audio = gr.Audio(label="Selected Model Sample Preview", type="filepath")

                    with gr.Tab("Step 3: Video Render"):
                        visual_engine_input = gr.Radio(
                            choices=config.VISUAL_ENGINES,
                            value=config.VISUAL_ENGINES[0],
                            label="Visual Engine Mode",
                        )
                        pexels_key_input = gr.Textbox(
                            label="Optional: Pexels Free API Key (Only for 'Pexels Free HD Stock Videos' — free at pexels.com/api)",
                            value=os.environ.get("PEXELS_API_KEY", ""),
                            type="password",
                            placeholder="Paste free Pexels API key here...",
                        )
                        with gr.Row():
                            bgm_mood_input = gr.Dropdown(
                                choices=config.BGM_MOODS,
                                value=config.BGM_MOODS[0],
                                label="Background Music Mood (Auto-matched to Script)",
                            )
                            bgm_volume_input = gr.Slider(
                                minimum=0,
                                maximum=50,
                                step=5,
                                value=30,
                                label="Background Music Volume (%)",
                            )
                        uploaded_bgm_input = gr.File(
                            label="Optional: Upload Royalty-Free Track (.mp3/.wav from YouTube Audio Library)",
                            file_types=[".mp3", ".wav"],
                            type="filepath",
                        )
                        gen_video_btn = gr.Button("3A. Approve Script & Generate Final Video", variant="primary")
                        video_output = gr.Video(label="Final Video Preview")
                        download_output = gr.DownloadButton(label="Download final_video.mp4", visible=True)

                        gr.Markdown("#### AI Cover Photo / YouTube Thumbnail")
                        thumb_format_input = gr.Radio(
                            choices=["16:9 YouTube Thumbnail (1280x720)", "9:16 Shorts Cover (720x1280)"],
                            value="16:9 YouTube Thumbnail (1280x720)",
                            label="Thumbnail / Cover Format",
                        )
                        thumb_title_input = gr.Textbox(
                            label="Optional: Custom Thumbnail Title (Leave blank for Gemini AI Auto-Title)",
                            placeholder="e.g., श्री कृष्ण और राधा जी का अमर प्रेम",
                        )
                        uploaded_thumb_bg_input = gr.Image(
                            label="Optional: Upload Custom / Gemini App (Nano Banana 2) Background Image",
                            type="filepath",
                        )
                        gen_thumb_btn = gr.Button("3B. Generate AI Thumbnail / Cover Photo")
                        thumb_output = gr.Image(label="AI Thumbnail / Cover Photo Preview", type="filepath")
                        download_thumb_output = gr.DownloadButton(label="Download Cover Photo (.jpg)", visible=True)

            # Right Column: Always-visible Editable Script & Visual Prompts
            with gr.Column(scale=5):
                script_editor = gr.Textbox(
                    label="Script & Visual Prompts Editor (Edit freely before Step 2 & Step 3)",
                    lines=24,
                    interactive=True,
                    placeholder="Your natural spoken script and visual prompts will appear here after Step 1...",
                )

        gen_script_btn.click(
            fn=step1_generate_script,
            inputs=[topic_input, language_input, scenes_input, format_input, script_model_input, script_api_key_input],
            outputs=[script_editor, status_banner],
        )

        use_pasted_btn.click(
            fn=step1b_use_pasted_script,
            inputs=[pasted_script_input, format_input],
            outputs=[script_editor, status_banner],
        )

        listen_selected_btn.click(
            fn=step2a_listen_selected_model,
            inputs=[
                script_editor,
                language_input,
                voice_model_input,
                selected_agent_input,
                voice_speed_input,
                script_api_key_input,
            ],
            outputs=[selected_sample_audio, status_banner],
        )

        select_agent_1_btn.click(
            fn=lambda: select_default_agent(agent_labels[0]),
            inputs=[],
            outputs=[selected_agent_input, status_banner],
        )
        select_agent_2_btn.click(
            fn=lambda: select_default_agent(agent_labels[1]),
            inputs=[],
            outputs=[selected_agent_input, status_banner],
        )
        select_agent_3_btn.click(
            fn=lambda: select_default_agent(agent_labels[2]),
            inputs=[],
            outputs=[selected_agent_input, status_banner],
        )
        select_agent_4_btn.click(
            fn=lambda: select_default_agent(agent_labels[3]),
            inputs=[],
            outputs=[selected_agent_input, status_banner],
        )

        gen_video_btn.click(
            fn=step3_generate_video,
            inputs=[
                script_editor,
                language_input,
                format_input,
                voice_model_input,
                voice_speed_input,
                selected_agent_input,
                visual_engine_input,
                pexels_key_input,
                bgm_mood_input,
                bgm_volume_input,
                uploaded_bgm_input,
                script_api_key_input,
            ],
            outputs=[video_output, download_output, status_banner],
        )

        gen_thumb_btn.click(
            fn=step3b_generate_thumbnail,
            inputs=[
                script_editor,
                topic_input,
                thumb_format_input,
                language_input,
                thumb_title_input,
                script_model_input,
                script_api_key_input,
                uploaded_thumb_bg_input,
            ],
            outputs=[thumb_output, download_thumb_output, status_banner],
        )

    return demo


if __name__ == "__main__":
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.VOICES_DIR, exist_ok=True)
    app = build_ui()
    app.launch(inbrowser=True, theme=gr.themes.Soft(primary_hue="orange", neutral_hue="slate"), css=STUDIO_CSS)
