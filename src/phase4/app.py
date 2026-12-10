"""
Phase 4 — Gradio Web UI
Full drag-and-drop dashcam incident analysis interface.

Features:
  - Video upload → real-time processing log
  - Keyframe count selection (1 / 3 / 5)
  - Gemini API models by default; local Ollama model alternatives
  - Annotated keyframes gallery
  - JSON viewer + prose report display
  - PDF download button
  - Confidence flag highlight

Run:
    python app.py
Then open:  http://localhost:7860 (default; override with PORT)
"""

from __future__ import annotations

import json
import csv
import html
import os
import sys
import time
import shutil
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

# Make imports work from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gradio as gr

from src.phase2.detector import DashcamDetector
from src.phase2.incident_extractor import IncidentExtractor
from src.phase3.keyframe_sampler import sample_keyframes
from src.phase3.vlm_narrator import VLMNarrator
from src.phase3.gating import gate_three_passes
from src.phase3.report_generator import ReportGenerator
from src.phase3.gemini_api import (
    DEFAULT_MODEL,
    list_generate_content_models,
    resolve_api_key,
)
from src.phase3.response_cache import clear_model_response_cache
from src.phase4.pdf_exporter import PDFExporter


# ─── Global singletons (loaded once) ─────────────────────────────────────────

_detector: DashcamDetector | None = None
_pdf_exporter: PDFExporter | None = None

LOCAL_VLM_CHOICES = [
    ("MiniCPM-V (Ollama, local)", "minicpm-v"),
    ("InternVL2 (Ollama, local)", "internvl2"),
    ("LLaVA (Ollama, local)", "llava"),
    ("BakLLaVA (Ollama, local)", "bakllava"),
]
MINICPM_VLM_MODEL = "openbmb/MiniCPM-V-2_6"
MINICPM_VLM_CHOICE = ("MiniCPM-V 2.6 (HuggingFace ZeroGPU)", MINICPM_VLM_MODEL)
LOCAL_LLM_CHOICES = [
    ("Mistral (Ollama, local)", "mistral"),
    ("Llama 3 (Ollama, local)", "llama3"),
    ("Gemma 2 (Ollama, local)", "gemma2"),
    ("Phi-3 (Ollama, local)", "phi3"),
]
_GEMINI_NON_INCIDENT_MODELS = (
    "image", "nano-banana", "embedding", "tts", "live", "transcribe",
    "omni", "veo", "lyria", "decision", "robotics",
)


def _load_nexar_clip_catalog(project_root: Path) -> list[dict[str, str]]:
    """Return Nexar clip files and their metadata from the subset CSV."""
    csv_path = project_root / "nexar" / "nexar_subset.csv"
    clips_dir = project_root / "nexar" / "clips"
    if not csv_path.is_file():
        return []

    catalog: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            clip_id = (row.get("id") or "").strip()
            filename = Path((row.get("clip_path") or "").strip()).name
            if not filename and clip_id:
                filename = f"{clip_id}.mp4"
            clip_path = clips_dir / filename
            if not clip_id or not clip_path.is_file():
                continue

            fields = {
                "target": (row.get("target") or "—").strip(),
                "time_of_event": (row.get("time_of_event") or "—").strip(),
                "time_of_alert": (row.get("time_of_alert") or "—").strip(),
                "light_conditions": (row.get("light_conditions") or "—").strip(),
                "weather": (row.get("weather") or "—").strip(),
                "scene": (row.get("scene") or "—").strip(),
            }
            label = (
                f"{clip_id} | {fields['scene']} | {fields['weather']} | "
                f"target {fields['target']} | event {fields['time_of_event']}s"
            )
            def md(value: str) -> str:
                return html.escape(value).replace("`", "&#96;")

            details = "\n".join([
                f"**Clip {md(clip_id)}**",
                f"- Target: `{md(fields['target'])}`",
                f"- Event: `{md(fields['time_of_event'])}s` | alert: `{md(fields['time_of_alert'])}s`",
                f"- Scene: {md(fields['scene'])} | weather: {md(fields['weather'])} | light: {md(fields['light_conditions'])}",
            ])
            catalog.append({"id": clip_id, "path": str(clip_path), "label": label, "details": details})

    catalog.sort(key=lambda clip: clip["id"])
    return catalog


def _gemini_choices(api_key: str | None = None) -> tuple[list[tuple[str, str]], bool]:
    """List selectable Gemini text-output models that accept incident images."""
    models = list_generate_content_models(api_key=api_key)
    choices: list[tuple[str, str]] = []
    for model in models:
        model_id = (model.get("baseModelId") or model.get("name", "")).removeprefix("models/")
        if not model_id.startswith("gemini-"):
            continue
        if any(fragment in model_id.lower() for fragment in _GEMINI_NON_INCIDENT_MODELS):
            continue
        choices.append((f"{model.get('displayName', model_id)} (Google Gemini API)", model_id))

    choices.sort(key=lambda choice: choice[1])
    has_flash_lite = any(model_id == DEFAULT_MODEL for _, model_id in choices)
    if not has_flash_lite:
        choices.insert(0, ("Gemini 3.5 Flash-Lite (not listed for this API key)", DEFAULT_MODEL))
    return choices, has_flash_lite


def refresh_gemini_models(
    vlm_current: str,
    llm_current: str,
    api_key: str | None = None,
):
    """Refresh both model dropdowns from the key-scoped Gemini models.list API."""
    try:
        gemini_choices, flash_lite_available = _gemini_choices(api_key)
        vlm_choices = LOCAL_VLM_CHOICES + [MINICPM_VLM_CHOICE] + gemini_choices
        llm_choices = LOCAL_LLM_CHOICES + gemini_choices
        vlm_values = {value for _, value in vlm_choices}
        llm_values = {value for _, value in llm_choices}
        vlm_value = vlm_current if vlm_current in vlm_values else "minicpm-v"
        llm_value = llm_current if llm_current in llm_values else "mistral"
        if flash_lite_available:
            status = "Gemini model list refreshed. Gemini 3.5 Flash-Lite is available for this key."
        else:
            status = (
                "Gemini model list refreshed, but Gemini 3.5 Flash-Lite was not returned "
                "for this key. Check Google AI Studio model access and API restrictions."
            )
        return gr.Dropdown(choices=vlm_choices, value=vlm_value), gr.Dropdown(choices=llm_choices, value=llm_value), status
    except Exception as exc:
        fallback = [("Gemini 3.5 Flash-Lite (Google Gemini API)", DEFAULT_MODEL)]
        return (
            gr.Dropdown(
                choices=LOCAL_VLM_CHOICES + [MINICPM_VLM_CHOICE] + fallback,
                value=vlm_current or "minicpm-v",
            ),
            gr.Dropdown(choices=LOCAL_LLM_CHOICES + fallback, value=llm_current or "mistral"),
            f"Gemini model list failed: {exc}",
        )


def get_singletons():
    global _detector, _pdf_exporter
    if _detector is None:
        weights_path = Path("outputs/weights/yolo11n.pt")
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        if not weights_path.is_file():
            bundled_weights = Path("yolo11n.pt")
            if bundled_weights.is_file():
                shutil.copy2(bundled_weights, weights_path)
            else:
                from ultralytics.utils.downloads import attempt_download_asset

                attempt_download_asset(weights_path)
        _detector = DashcamDetector(model_name=str(weights_path), device="cpu")
    if _pdf_exporter is None:
        _pdf_exporter = PDFExporter()
    return _detector, _pdf_exporter


def _video_time_range(video_path: str) -> dict[str, float]:
    """Return the full source-video range, rounded to the displayed precision."""
    capture = cv2.VideoCapture(video_path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / fps if fps and frame_count else 0.0
    finally:
        capture.release()
    duration = round(max(0.0, duration), 2)
    return {"start_sec": 0.0, "end_sec": duration, "duration_sec": duration}


def _incident_summary_text(overview: dict, selected_index: int | None = None) -> str:
    status = overview.get("status", "pending")
    incidents = overview.get("incidents", [])
    video_range = overview.get("video_range") or {}
    if status == "pending":
        return "Incident timestamps will appear here after detection."
    if status == "skipped":
        return (
            "Incident detection skipped; analyzing the full video.\n"
            f"Start: {video_range.get('start_sec', 0.0):.2f}s | "
            f"End: {video_range.get('end_sec', 0.0):.2f}s | "
            f"Duration: {video_range.get('duration_sec', 0.0):.2f}s"
        )
    if not incidents:
        return "0 incidents detected."

    count = len(incidents)
    noun = "incident" if count == 1 else "incidents"
    lines = [f"{count} {noun} detected."]
    for index, metadata in enumerate(incidents, start=1):
        incident_number = metadata.get("incident_index", index)
        lines.append(
            f"Incident {incident_number}: Start: {metadata['start_sec']:.2f}s | "
            f"End: {metadata['end_sec']:.2f}s | "
            f"Duration: {metadata['duration_sec']:.2f}s"
        )
    if selected_index is not None and 0 <= selected_index < count:
        incident_number = incidents[selected_index].get("incident_index", selected_index + 1)
        lines.append(f"Displaying Incident {incident_number}.")
    return "\n".join(lines)


def _incident_dropdown_update(results: list[dict]):
    choices = [(item["label"], str(index)) for index, item in enumerate(results)]
    multiple = len(choices) > 1
    return gr.Dropdown(
        choices=choices,
        value="0" if choices else None,
        visible=multiple,
        interactive=multiple,
    )


def process_video(
    video_file,
    n_keyframes: int,
    vlm_model: str,
    llm_model: str,
    skip_detection: bool,
    gemini_api_key: str | None = None,
    enable_3call_gating: bool = False,
    minicpm_runner=None,
    incident_results: list[dict] | None = None,
    incident_overview: dict | None = None,
    progress=gr.Progress(track_tqdm=True),
):
    """
    Main Gradio processing function.
    Yields (log_text, gallery_images, json_text, prose_text, pdf_path, clip_path)
    """
    if video_file is None:
        yield "❌ Please upload a dashcam video.", [], "{}", "", None, None
        return

    uses_gemini = any(
        str(model or "").startswith("gemini-")
        for model in (vlm_model, llm_model)
    )
    uses_minicpm_gpu = vlm_model == MINICPM_VLM_MODEL
    if uses_minicpm_gpu and minicpm_runner is None:
        yield (
            "MiniCPM-V 2.6 needs the Hugging Face Spaces ZeroGPU runner. "
            "Run this app in a Space with ZeroGPU enabled."
        ), [], "{}", "", None, None
        return

    api_key = resolve_api_key(gemini_api_key) if uses_gemini else None
    if uses_gemini and not api_key:
        yield (
            "⚠️ Gemini is selected, but no API key is configured. Add `GEMINI_API_KEY` "
            "or `GOOGLE_API_KEY` in the environment, or enter a key in Advanced Settings."
        ), [], "{}", "", None, None
        return

    uses_ollama = any(
        model
        and not str(model).startswith("gemini-")
        and model != MINICPM_VLM_MODEL
        for model in (vlm_model, llm_model)
    )
    if uses_ollama:
        try:
            import ollama

            ollama.list()
        except Exception:
            yield (
                "⚠️ Ollama is not reachable. Start the local Ollama server, or select Gemini "
                "for both model settings. No analysis was started."
            ), [], "{}", "", None, None
            return

    if uses_gemini and skip_detection:
        yield (
            "⚠️ Gemini mode requires incident detection so only the short incident context is analyzed. "
            "Turn off Skip incident detection; the full video will not be sent to Gemini."
        ), [], "{}", "", None, None
        return

    video_path = video_file if isinstance(video_file, str) else video_file.name
    video_range = _video_time_range(video_path)
    log_lines = [f"▶ Processing: {Path(video_path).name}"]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"outputs/reports/{ts}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    def log(msg: str):
        log_lines.append(msg)
        return "\n".join(log_lines)

    detector, pdf_exp = get_singletons()
    processed_results = incident_results if incident_results is not None else []
    processed_results.clear()
    overview = incident_overview if incident_overview is not None else {}
    overview.clear()
    overview.update({"status": "pending", "incidents": [], "video_range": video_range})

    # ── Step 1: Incident Detection ──────────────────────────────────────────
    yield log("🔍 Step 1/4: Detecting incidents..."), [], "{}", "", None, None

    incident_clips: list[str] = []
    clip_metadata: dict[str, dict] = {}
    if skip_detection:
        incident_clips = [video_path]
        overview.update({"status": "skipped", "incidents": []})
        log("  ℹ Skip-detection mode: using full video")
    else:
        extractor = IncidentExtractor()
        inc_dir = f"outputs/incidents/{ts}"

        def update_detection_progress(frames_done: int, total_frames: int):
            if total_frames > 0:
                progress(
                    frames_done / total_frames,
                    desc=f"Step 1/4: detecting incidents ({frames_done:,}/{total_frames:,} frames)",
                )

        windows = extractor.process_video(
            video_path,
            inc_dir,
            progress_callback=update_detection_progress,
        )
        if windows:
            for window in windows:
                clip_path = window.metadata.get("clip_path")
                if clip_path and Path(clip_path).is_file():
                    clip_path = str(clip_path)
                    incident_clips.append(clip_path)
                    clip_metadata[clip_path] = window.metadata
            overview.update({
                "status": "detected",
                "incidents": [dict(window.metadata) for window in windows],
            })
            log(f"  ✓ Found {len(windows)} incident(s)")
        else:
            overview.update({"status": "none", "incidents": []})
            if uses_gemini:
                log("  ⚠ No incident detected. Gemini was not called; the full video stayed on this device.")
                yield "\n".join(log_lines), [], "{}", "", None, None
                return
            incident_clips = [video_path]
            log("  ℹ No incidents detected — processing full video")

    yield "\n".join(log_lines), [], "{}", "", None, None

    all_json: list[dict] = []

    for idx, clip_path in enumerate(incident_clips, 1):
        current_clip = clip_path
        time_metadata = clip_metadata.get(str(clip_path), video_range)
        incident_number = time_metadata.get("incident_index", idx)
        yield log(f"\n🎞  Incident {incident_number}: {Path(clip_path).name}"), [], "{}", "", None, current_clip

        # ── Step 2: Keyframe Sampling ────────────────────────────────────
        log(f"  📷 Step 2/4: Sampling {n_keyframes} keyframes...")
        yield "\n".join(log_lines), [], "{}", "", None, current_clip

        kf_out = f"outputs/keyframes/{ts}_incident{idx}"
        keyframes = sample_keyframes(clip_path, n=n_keyframes, output_dir=kf_out)
        if not keyframes:
            log("  ⚠  No keyframes extracted, skipping.")
            continue

        frame_arrays = [f for _, f in keyframes]

        # Annotate keyframes for review.
        annotated_frames: list[np.ndarray] = []

        for frame in frame_arrays:
            dets = detector.detect_frame(frame)
            annotated_frames.append(detector.annotate_frame(frame, dets))

        # Keep each gallery separate so the incident selector can swap it cleanly.
        gallery_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in annotated_frames]

        log(f"  ✓ {len(annotated_frames)} frames annotated")
        yield "\n".join(log_lines), gallery_rgb, "{}", "", None, current_clip

        # ── Step 3: VLM Narration ────────────────────────────────────────
        log(f"  🤖 Step 3/4: VLM narration ({vlm_model})...")
        yield "\n".join(log_lines), gallery_rgb, "{}", "", None, current_clip

        t0 = time.time()
        if enable_3call_gating:
            temperatures = [0.0, 0.3, 0.6]
            if uses_minicpm_gpu:
                try:
                    # One decorated invocation contains all three MiniCPM passes.
                    passes = minicpm_runner(annotated_frames, temperatures)
                except Exception as exc:
                    log(f"  ⚠ MiniCPM ZeroGPU inference failed: {exc}")
                    yield "\n".join(log_lines), gallery_rgb, "{}", "", None, current_clip
                    return
            else:
                narrator = VLMNarrator(model=vlm_model, api_key=api_key)
                passes = [
                    narrator.narrate(annotated_frames, temperature=temperature)
                    for temperature in temperatures
                ]
            incident_json = gate_three_passes(*passes)
        elif uses_minicpm_gpu:
            try:
                single_pass = minicpm_runner(annotated_frames, [0.1])
                incident_json = single_pass[0]
            except Exception as exc:
                log(f"  ⚠ MiniCPM ZeroGPU inference failed: {exc}")
                yield "\n".join(log_lines), gallery_rgb, "{}", "", None, current_clip
                return
        else:
            narrator = VLMNarrator(model=vlm_model, api_key=api_key)
            # Leave the existing single-pass backend path unchanged by default.
            incident_json = narrator.narrate(annotated_frames)
        t1 = time.time()

        incident_json.update({
            "clip_path": str(clip_path),
            "start_sec": time_metadata["start_sec"],
            "end_sec": time_metadata["end_sec"],
            "duration_sec": time_metadata["duration_sec"],
            "incident_index": incident_number,
            "keyframe_count": n_keyframes,
            "vlm_model": vlm_model,
            "inference_time_s": round(t1 - t0, 2),
        })

        log(f"  ✓ VLM done in {incident_json['inference_time_s']}s | "
            f"severity={incident_json.get('severity')} | "
            f"flag={'⚠' if incident_json.get('confidence_flag') else '✓'}")
        yield "\n".join(log_lines), gallery_rgb, json.dumps(incident_json, indent=2), "", None, current_clip

        # ── Step 4: Report Generation + PDF ─────────────────────────────
        log(f"  📝 Step 4/4: Generating report ({llm_model})...")
        yield "\n".join(log_lines), gallery_rgb, json.dumps(incident_json, indent=2), "", None, current_clip

        reporter = ReportGenerator(model=llm_model, api_key=api_key)
        prose = reporter.generate(incident_json)
        incident_json["prose_report"] = prose

        # Save JSON
        json_path = os.path.join(output_dir, f"report_{idx:03d}.json")
        with open(json_path, "w") as f:
            json.dump(incident_json, f, indent=2)

        # Save PDF
        pdf_path = os.path.join(output_dir, f"report_{idx:03d}.pdf")
        kf_paths = sorted(Path(kf_out).glob("*.jpg")) if Path(kf_out).exists() else []
        pdf_exp.export(
            incident_json,
            keyframe_paths=[str(p) for p in kf_paths],
            output_path=pdf_path,
            keyframe_arrays=annotated_frames,
        )

        log(f"  ✓ PDF: {pdf_path}")
        all_json.append(incident_json)
        if str(clip_path) in clip_metadata:
            incident_label = (
                f"Incident {incident_number} ({time_metadata['start_sec']:.2f}s - "
                f"{time_metadata['end_sec']:.2f}s)"
            )
        else:
            incident_label = (
                f"Full video ({time_metadata['start_sec']:.2f}s - "
                f"{time_metadata['end_sec']:.2f}s)"
            )
        result_record = {
            "label": incident_label,
            "gallery": gallery_rgb,
            "json_text": json.dumps(incident_json, indent=2),
            "prose": prose,
            "pdf_path": pdf_path,
            "clip_path": current_clip,
            "start_sec": time_metadata["start_sec"],
            "end_sec": time_metadata["end_sec"],
            "duration_sec": time_metadata["duration_sec"],
            "incident_index": incident_number,
        }
        processed_results.append(result_record)

        yield (
            "\n".join(log_lines),
            gallery_rgb,
            result_record["json_text"],
            prose,
            pdf_path,
            current_clip,
        )

    final_log = log(f"\n✅ Done! {len(all_json)} incident(s) processed.")
    if processed_results:
        first_result = processed_results[0]
        yield (
            final_log,
            first_result["gallery"],
            first_result["json_text"],
            first_result["prose"],
            first_result["pdf_path"],
            first_result["clip_path"],
        )
    else:
        yield final_log, [], "{}", "", None, None


# Monochrome UI styling.

CSS = """
:root { color-scheme: light; }
body, .gradio-container {
    background: #ffffff !important;
    color: #111111 !important;
}
.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
}
.gradio-container *, .gradio-container *::before, .gradio-container *::after {
    box-shadow: none !important;
}
.gradio-container .block,
.gradio-container .panel,
.gradio-container .form,
.gradio-container .wrap {
    background: #ffffff !important;
    border-color: #dddddd !important;
    color: #111111 !important;
}
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
    background: #ffffff !important;
    border-color: #c9c9c9 !important;
    color: #111111 !important;
}
.gradio-container button {
    background: #f4f4f4 !important;
    border: 1px solid #c9c9c9 !important;
    color: #111111 !important;
}
.gradio-container button,
.gradio-container input,
.gradio-container select,
.gradio-container textarea,
.gradio-container [role="button"],
.gradio-container [role="checkbox"],
.gradio-container [role="combobox"] {
    pointer-events: auto !important;
}
.gradio-container button,
.gradio-container input[type="checkbox"],
.gradio-container [role="button"],
.gradio-container [role="checkbox"] {
    cursor: pointer !important;
}
.gradio-container button.primary {
    background: #111111 !important;
    border-color: #111111 !important;
    color: #ffffff !important;
}
"""


def build_ui(zerogpu_handler=None, minicpm_runner=None):
    project_root = Path(__file__).resolve().parents[2]
    nexar_clip_catalog = _load_nexar_clip_catalog(project_root)
    nexar_clips_by_path = {clip["path"]: clip for clip in nexar_clip_catalog}

    with gr.Blocks(title="Dashcam Incident Explainer") as demo:
        incident_results_state = gr.State({
            "results": [],
            "overview": {"status": "pending", "incidents": []},
        })
        gr.Markdown(
            "# VLM-Powered Accident Analysis from Dashcam Footage"
            # "Choose a Nexar clip or upload a video, then analyze the incident."
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=340):
                nexar_clip_picker = gr.Dropdown(
                    label="Select a Nexar clip",
                    choices=[(clip["label"], clip["path"]) for clip in nexar_clip_catalog],
                    value=None,
                    info="Clip metadata comes from nexar/nexar_subset.csv.",
                )
                nexar_clip_details = gr.Markdown(
                    "Choose a Nexar clip to view its details."
                    if nexar_clip_catalog
                    else "No Nexar clips found in nexar/clips/."
                )
                video_input = gr.Video(label="Dashcam video", height=240)

                def load_nexar_clip(clip_path: str | None):
                    clip = nexar_clips_by_path.get(clip_path or "")
                    if clip is None:
                        return None, "Choose a Nexar clip to view its details."
                    return clip["path"], clip["details"]

                nexar_clip_picker.change(
                    fn=load_nexar_clip,
                    inputs=[nexar_clip_picker],
                    outputs=[video_input, nexar_clip_details],
                    show_progress="hidden",
                )

                gr.Examples(
                    examples=[
                        [str(project_root / "nexar" / "clips" / "00329.mp4")],
                        [str(project_root / "nexar" / "clips" / "00095.mp4")],
                    ],
                    inputs=video_input,
                    label="Sample Nexar clips (click to load)",
                )

                n_keyframes = gr.Slider(
                    label="Keyframes per incident",
                    minimum=1,
                    maximum=5,
                    step=2,
                    value=3,
                    info="Choose 1, 3, or 5 frames.",
                )

                with gr.Accordion("Advanced settings", open=False):
                    vlm_model = gr.Dropdown(
                        label="Vision model (VLM)",
                        choices=LOCAL_VLM_CHOICES + [MINICPM_VLM_CHOICE] + [
                            ("Gemini 3.5 Flash-Lite (Google Gemini API)", DEFAULT_MODEL)
                        ],
                        value=DEFAULT_MODEL,
                    )
                    llm_model = gr.Dropdown(
                        label="Report model",
                        choices=LOCAL_LLM_CHOICES + [
                            ("Gemini 3.5 Flash-Lite (Google Gemini API)", DEFAULT_MODEL)
                        ],
                        value=DEFAULT_MODEL,
                    )
                    gemini_api_key = gr.Textbox(
                        label="Gemini API Key (optional if set in Space Secrets)",
                        type="password",
                        value="",
                    )
                    gemini_refresh = gr.Button("Refresh Gemini model list", interactive=True)
                    gemini_model_status = gr.Markdown()
                    if zerogpu_handler is not None:
                        gpu_runtime_button = gr.Button("Check GPU runtime", interactive=True)
                        gpu_runtime_status = gr.Markdown()
                        gpu_runtime_button.click(
                            fn=zerogpu_handler,
                            inputs=[],
                            outputs=[gpu_runtime_status],
                            api_name=False,
                            show_progress="hidden",
                        )
                    gr.Markdown(
                        "Matching model requests reuse cached responses from `outputs/model_cache`."
                    )
                    clear_cache_button = gr.Button("Clear cached model responses", interactive=True)
                    cache_status = gr.Markdown()
                    skip_det = gr.Checkbox(
                        label="Skip incident detection and process the full video",
                        value=False,
                        interactive=True,
                    )
                    gr.Markdown(
                        "Gemini receives selected keyframes and report text for detected incidents. "
                        "The source video remains on this device."
                    )

                enable_3call_gating = gr.Checkbox(
                    value=False,
                    label="Enable 3-Call Gating (2/3 Majority Vote Anti-Hallucination)",
                    info="Runs the selected vision model at temperatures 0.0, 0.3, and 0.6, then keeps 2/3 consensus.",
                    interactive=True,
                )
                submit_btn = gr.Button(
                    "Analyze incident",
                    variant="primary",
                    size="lg",
                    interactive=True,
                )

            with gr.Column(scale=1, min_width=380):
                log_box = gr.Textbox(
                    label="Processing log",
                    lines=8,
                    max_lines=14,
                    placeholder="Analysis progress appears here.",
                )
                incident_summary = gr.Textbox(
                    label="Detected Incidents & Timestamps",
                    lines=4,
                    interactive=False,
                    value="Incident timestamps will appear here after detection.",
                )
                incident_selector = gr.Dropdown(
                    label="Select Incident",
                    choices=[],
                    value=None,
                    visible=False,
                    interactive=False,
                )
                incident_clip = gr.Video(
                    label="Incident clip",
                    height=220,
                    interactive=False,
                )
                gallery = gr.Gallery(
                    label="Annotated keyframes",
                    height=280,
                    columns=3,
                    object_fit="contain",
                    preview=True,
                )
                prose_output = gr.Textbox(
                    label="Incident report",
                    lines=9,
                    placeholder="The report appears here after analysis.",
                )
                json_output = gr.Code(
                    label="Structured analysis (JSON)",
                    language="json",
                    lines=16,
                )
                pdf_download = gr.File(
                    label="Download PDF report",
                    interactive=False,
                )

        def run_analysis_from_ui(
            video_file,
            keyframe_count,
            vision_model,
            report_model,
            skip_detection,
            api_key,
            enable_gating,
            progress=gr.Progress(track_tqdm=True),
        ):
            incident_results: list[dict] = []
            incident_overview: dict = {}
            for update in process_video(
                video_file,
                keyframe_count,
                vision_model,
                report_model,
                skip_detection,
                gemini_api_key=api_key,
                enable_3call_gating=enable_gating,
                minicpm_runner=minicpm_runner,
                incident_results=incident_results,
                incident_overview=incident_overview,
                progress=progress,
            ):
                state_value = {
                    "results": list(incident_results),
                    "overview": {
                        "status": incident_overview.get("status", "pending"),
                        "incidents": [
                            dict(item)
                            for item in incident_overview.get("incidents", [])
                        ],
                        "video_range": dict(incident_overview.get("video_range", {})),
                    },
                }
                yield (
                    *update,
                    _incident_summary_text(incident_overview),
                    _incident_dropdown_update(incident_results),
                    state_value,
                )

        def show_selected_incident(selected_index, state_value):
            state_value = state_value or {}
            results = state_value.get("results", [])
            try:
                index = int(selected_index)
                record = results[index]
            except (TypeError, ValueError, IndexError):
                return [], "{}", "", None, None, _incident_summary_text(
                    state_value.get("overview", {"status": "pending", "incidents": []})
                )
            return (
                record["gallery"],
                record["json_text"],
                record["prose"],
                record["pdf_path"],
                record["clip_path"],
                _incident_summary_text(state_value.get("overview", {}), index),
            )

        submit_btn.click(
            fn=run_analysis_from_ui,
            inputs=[
                video_input,
                n_keyframes,
                vlm_model,
                llm_model,
                skip_det,
                gemini_api_key,
                enable_3call_gating,
            ],
            outputs=[
                log_box,
                gallery,
                json_output,
                prose_output,
                pdf_download,
                incident_clip,
                incident_summary,
                incident_selector,
                incident_results_state,
            ],
            show_progress="full",
        )
        incident_selector.change(
            fn=show_selected_incident,
            inputs=[incident_selector, incident_results_state],
            outputs=[gallery, json_output, prose_output, pdf_download, incident_clip, incident_summary],
            show_progress="hidden",
        )
        gemini_refresh.click(
            fn=refresh_gemini_models,
            inputs=[vlm_model, llm_model, gemini_api_key],
            outputs=[vlm_model, llm_model, gemini_model_status],
            show_progress="minimal",
        )
        clear_cache_button.click(
            fn=clear_model_response_cache,
            inputs=[],
            outputs=[cache_status],
            show_progress="hidden",
        )

    return demo

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7861")),
        share=False,
        show_error=True,
        # css=CSS,
        # theme=gr.themes.Base(
        #     primary_hue=gr.themes.colors.gray,
        #     secondary_hue=gr.themes.colors.gray,
        #     neutral_hue=gr.themes.colors.gray,
        # ),
    )
