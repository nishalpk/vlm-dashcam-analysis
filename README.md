---
title: Dashcam Incident Explainer
emoji: 🚗
colorFrom: blue
colorTo: red
sdk: gradio
python_version: "3.11"
app_file: app.py
pinned: false
---

# Local AI Dashcam Incident Explainer

> A local-first dashcam incident analysis system with optional cloud model support.
> **Gemini API by default · Local Ollama models optional · Windows, macOS, and Linux**

---

## 🏗 End-to-End System Architecture

```mermaid
flowchart TD
    %% Inputs
    A[Raw Dashcam Video .mp4] -->|Upload via UI or CLI| B(Phase 1: Keyframe Extraction)
    
    %% Phase 1
    subgraph P1[Phase 1: FFmpeg Keyframes & Motion]
        B --> C{Smart Extraction?}
        C -->|Yes| D[Frame-differencing Motion Score]
        C -->|No| E[Uniform FPS Extraction]
        D --> F[High-motion Frames Only]
        E --> F
    end

    %% Phase 2
    subgraph P2[Phase 2: Incident Detection]
        F --> G[YOLO11 Object Detector]
        G -->|Vehicles/Pedestrians| H[SORT Tracker]
        F --> I[Farneback Optical Flow]
        I --> J[Velocity Anomalies / Spike Detection]
        H & J --> K{Incident Trigger Rule}
        K -->|IoU > 0.15 & Flow Spike| L[Identify Incident Window up to ±5s]
        L -->|FFmpeg| M[Incident Clip Extracted]
    end

    %% Phase 3
    subgraph P3[Phase 3: Multi-modal AI Analysis]
        M --> N[Keyframe Sampler]
        N -->|Pre, Impact, Post frames| O[Base64 Encoding]
        O --> P[MiniCPM-V locally via Ollama]
        P -->|Structured Analysis| Q[JSON Output: fault, severity, conditions]
        Q --> R[Mistral 7B via Ollama]
        R --> S[Prose Report Generation]
    end

    %% Phase 4
    subgraph P4[Phase 4: Export UI]
        M --> T[Frame Annotations]
        S & Q & T --> W[ReportLab PDF Exporter]
        W --> X[Final Formatted Insurance PDF]
    end

    %% Output
    X --> Y((Gradio UI Output / Local Files))
```

---

## ⚙️ Phase-by-Phase Technical Breakdown

### Phase 1 — Keyframe Extraction (`src/phase1/`)
This phase handles the initial video ingestion and frame sampling.
- **Tools**: `FFmpeg` 
- **Implementation Mechanism**: The system can extract frames at a uniform configurable FPS (e.g., 5 or 10 FPS) using `extract_keyframes.py`. To optimize performance on long dashcam videos, a **smart mode** (`motion_detector.py`) is employed. It calculates an absolute frame-difference motion score between consecutive frames. Frames are only saved to disk if the motion score exceeds a dynamic threshold. This intelligently reduces computational load by skipping static or slow scenes (e.g., waiting at a red light).

### Phase 2 — Incident Detection Core (`src/phase2/`)
This is the classical Computer Vision and Deep Learning core that finds exactly *when* an incident occurs so we don't send an entire hour of video to a resource-intensive Vision-Language Model.
- **YOLO11 Detector**: Runs object detection inference on the extracted keyframes (`detector.py`). The system selectively filters for relevant COCO classes (`{0, 1, 2, 3, 5, 7}` which map to people, bicycles, cars, motorcycles, buses, and trucks).
- **SORT Tracker**: (Simple Online and Realtime Tracking) implementation (`tracker.py`). Bounding boxes from YOLO are tracked across consecutive frames. The network predicts the next state using constant-velocity Kalman filters and assigns identities by correlating Bounding Box IoU (Intersection over Union) via the Hungarian Algorithm.
- **Farneback Optical Flow**: A dense optical flow algorithm (`optical_flow.py`) computes the per-pixel velocity vector to understand global motion dynamics. The system calculates a rolling average of scene velocity over a 30-frame window and flags spikes (instances moving faster than `mean + k * std`).
- **Trigger Logic**: The overall incident extractor (`incident_extractor.py`) fuses the SORT stream and the flow stream. If two tracked bounding boxes converge (IoU > 0.15, indicating a collision or near-miss) AND there is a simultaneous optical flow velocity anomaly spike, an incident is flagged. FFmpeg saves a local clip with up to 5 seconds before and 5 seconds after the trigger (shorter at the start or end of the video).

### Phase 3 — VLM Narration (`src/phase3/`)
Translating visual pixels into profound semantic textual understanding.
- **Keyframe Selection**: `keyframe_sampler.py` is invoked to select the single best "Impact" frame, along with essential context frames: "Pre-impact" and "Post-impact". 
- **MiniCPM-V via Ollama**: These 3 frames are base64 encoded and fed directly to MiniCPM-V 2.6 (`vlm_narrator.py`), a powerful 8B vision-language model running completely locally. The instruction prompt leverages structured output formatting to strictly mandate that the LLM returns valid JSON. The JSON maps keys like `vehicles`, `fault_analysis`, `conditions`, `severity`, and a chronological `timeline`. A confidence flag is attached if hedging terminology (e.g., "might", "potentially") is detected.
- **Mistral 7B Prose**: The structured JSON payload is then securely piped to Mistral `report_generator.py` to synthesize a well-formatted, human-readable, professional insurance prose narrative.

### Phase 4 — Report Export and UI (`src/phase4/`)
- **Frame Annotations**: YOLO draws vehicle detections on selected keyframes. Face and plate blurring is currently disabled; exported images remain unblurred.
- **PDF Generation (`pdf_exporter.py`)**: Uses ReportLab to assemble the selected keyframes, structured incident data, severity badges, and narrative into a PDF report.
- **Gradio User Interface (`app.py`)**: Mounts the entire autonomous infrastructure onto a web server running locally via `http://127.0.0.1:7861`. Users are greeted with an intuitive drag-and-drop video upload zone, can watch raw terminal backend logs stream in real-time, and download their finalized PDF formats and MP4 incident clips immediately.

### Phase 5 — System Evaluation (`src/phase5/`)
Dedicated metric calculation for academic, performance, and practical system validation.
- **Evaluation Tooling (`evaluate.py`)**: Ground-truth benchmarking and reporting use sophisticated NLP metrics including **BLEU-4** (Bilingual Evaluation Understudy) and **ROUGE-L** (Recall-Oriented Understudy for Gisting Evaluation). These compare the generated local LLM prose directly against human-annotated summaries from validated traffic datasets like CCD, DoTA, and DADA-2000.

---

## 📋 Requirements

| Requirement | Minimum |
|---|---|
| Python | 3.10+ |
| RAM | 8 GB (16 GB recommended) |
| Disk | 10 GB (for model weights) |
| CPU/GPU | Any (MPS/CUDA auto-detected) |
| OS | macOS 12+ / Ubuntu 20.04+ |

Software prerequisites:
- [Ollama](https://ollama.com/) — local LLM/VLM runtime
- [FFmpeg](https://ffmpeg.org/) — video processing

---

## 🚀 Quick Start

### 1. Install Prerequisites

```bash
# macOS
brew install ffmpeg
# Install Ollama from https://ollama.com/download
```

### 2. Setup Project

```bash
cd "Local AI Dashcam Incident Explainer"
chmod +x setup.sh
./setup.sh
```

This will:
- Create a Python virtual environment
- Install all dependencies
- Pull `minicpm-v` and `mistral` via Ollama

### 3. Activate Environment

```bash
.\.venv\Scripts\Activate.ps1
```

### 4. Run Full Pipeline (CLI)

```bash
python3 src/phase3/pipeline.py \
    --video data/samples/your_dashcam.mp4 \
    --keyframes 3
```

### 5. Launch Web UI

```bash
.\.venv\Scripts\python.exe src\phase4\app.py
# Open http://127.0.0.1:7861
```

In the Analyze tab, choose a clip from **Select a Nexar clip** to load it into the video player and view its CSV metadata. You can still upload another video directly.

---

## 📁 Project Structure

```
.
├── requirements.txt          # Python dependencies
├── setup.sh                  # One-command environment setup
├── data/
│   └── samples/              # Place dashcam videos here
├── nexar/
│   ├── clips/                # Clips available in the Analyze dropdown
│   └── nexar_subset.csv      # Clip labels and event/scene metadata
├── outputs/
│   ├── keyframes/            # Extracted frames
│   ├── incidents/            # Up to 5s before and after each incident
│   └── reports/              # JSON + TXT + PDF reports
├── src/
│   ├── phase1/
│   │   ├── extract_keyframes.py    # FFmpeg uniform & smart modes
│   │   └── motion_detector.py      # Frame-differencing motion score
│   ├── phase2/
│   │   ├── detector.py             # YOLO11 vehicle/person/moto detector
│   │   ├── tracker.py              # SORT IoU tracker
│   │   ├── optical_flow.py         # Farneback flow + spike detector
│   │   └── incident_extractor.py   # Incident trigger + clip export
│   ├── phase3/
│   │   ├── keyframe_sampler.py     # Pre/impact/post frame selector
│   │   ├── vlm_narrator.py         # Ollama VLM structured JSON output
│   │   ├── report_generator.py     # Mistral prose report
│   │   ├── gemini_api.py           # Gemini model listing and generation
│   │   ├── response_cache.py       # Persistent model response cache
│   │   └── pipeline.py             # ← Main CLI entry point
│   ├── phase4/
│   │   ├── privacy.py              # Legacy blur utility; inactive in the current app and CLI
│   │   ├── pdf_exporter.py         # ReportLab PDF builder
│   │   └── app.py                  # ← Gradio web UI
│   └── phase5/
│       └── evaluate.py             # BLEU/ROUGE + ablation
└── docs/
    └── system_architecture_and_flow.md # Deep-dive documentation
```

---

## 🔧 Usage Examples

### Single image VLM test
```bash
python3 src/phase3/vlm_narrator.py \
    --frames data/samples/frame.jpg \
    --model minicpm-v
```

### Motion detection only
```bash
python3 src/phase1/motion_detector.py --video data/samples/test.mp4 --threshold 8
```

### Incident detection only
```bash
python3 src/phase2/incident_extractor.py --video data/samples/test.mp4
```

### Ablation study (1/3/5 keyframes)
```bash
python3 src/phase5/evaluate.py ablation \
    --video data/samples/test.mp4 --vlm minicpm-v
```

### Score reports against references
```bash
python3 src/phase5/evaluate.py score \
    --refs data/references/ \
    --gens outputs/reports/
```

---

## 📊 Supported Datasets

| Dataset | Use |
|---|---|
| [CCD](https://github.com/MoonBlvd/tad-IROS2019) | Car crash detection |
| [DoTA](https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly) | Anomaly detection |
| [DADA-2000](https://github.com/JWFangit/LOTVS-DADA) | Driver attention + accident |

---

## 📜 License

MIT — for educational / research use.

![alt text](<Screenshot 2026-03-28 at 5.18.29 PM.png>)

![alt text](<Screenshot 2026-03-28 at 5.21.37 PM.png>)
## Deployment & Reproducibility

### Run locally

Install Python 3.11, install the Python dependencies, and start the Gradio app from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Install FFmpeg and make sure `ffmpeg` is available on `PATH`. Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in your environment, add `GEMINI_API_KEY` to the root `.env` file, or enter a key in **Analyze → Advanced Settings**. The app selects Gemini 3.5 Flash-Lite for vision and report generation by default; Ollama models remain available for local use.

### Run on Hugging Face Spaces

Create a Gradio Space and add `GEMINI_API_KEY` under **Settings → Variables and secrets**. Spaces installs `requirements.txt` and the system packages in `packages.txt`, then launches the root `app.py`. The optional password field also accepts a key entered in the browser. `GOOGLE_API_KEY` is supported as an environment fallback.

This app runs YOLO detection on CPU. If the Space uses ZeroGPU, the **Check GPU runtime** button provides the registered `@spaces.GPU` handler that ZeroGPU requires at startup. It requests a GPU only when clicked; normal video analysis stays on CPU. Choose **CPU Basic** in Space settings when available.

Completed analyses are cached under `outputs/run_cache`, keyed by the uploaded video's SHA-256 content and analysis settings. An exact repeat returns the saved gallery, report, PDF, and incident clip before detection starts, skipping detection, keyframe extraction, and model calls. The uploaded source video is not copied into this cache. Individual model responses are also cached under `outputs/model_cache`. Hugging Face Space disk is ephemeral and is cleared on restart or rebuild. For persistence, attach a writable Storage Bucket volume (for example, mounted at `/data`) and set the Space variable `DASHCAM_CACHE_DIR=/data/dashcam-cache`. Use **Clear analysis and model caches** in Advanced Settings to remove both. Set `DASHCAM_DISABLE_RUN_CACHE=1` to disable full-analysis caching or `DASHCAM_DISABLE_MODEL_CACHE=1` to disable both caches. No paid API calls are made during startup.

## Optional Gemini API

The app defaults to Gemini 3.5 Flash-Lite. Set your Google API key as `GEMINI_API_KEY` in the root `.env` file or environment, or enter it in **Analyze → Advanced Settings** (see `.env.example`; do not commit `.env`). `GOOGLE_API_KEY` is also accepted as an environment fallback. Choose **Refresh Gemini model list** to call Google's `GET /v1beta/models` endpoint for models visible to that key. Models advertising `generateContent` are listed in the model selectors. Local Ollama models are available as alternatives.

When a Gemini model is selected, the app calls `POST /v1beta/models/{model}:generateContent`. Detection and clipping happen locally. For vision analysis, Gemini receives selected unblurred still keyframes from each local incident clip, plus the prompt; the source video and clips are not uploaded. Faces and plates are not blurred in these images or in exported keyframes. Each clip covers up to 5 seconds before and 5 seconds after the detected trigger. If incident detection is skipped or no incident is found, Gemini is not called, so the full video is never used as a cloud fallback. If the report model is Gemini, the structured incident/report text is also sent. Gemini requires internet access. Google documents Gemini 3.5 Flash-Lite as supporting image input and says free-tier inputs may be used to improve its products; paid-tier inputs are not. Review Google's [model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [API model listing](https://ai.google.dev/api/models), and [terms](https://ai.google.dev/gemini-api/docs/terms) before sending incident material.

## Analysis and Model Caches

Completed analysis artifacts are cached under `run_cache` inside `DASHCAM_CACHE_DIR` (default: `outputs`), keyed by exact video content and output-affecting settings. A hit skips detection, keyframe sampling, and all model calls. The cache stores the annotated gallery, JSON and prose report, PDF, and extracted incident clip; it does not store the uploaded source video. Successful Gemini and Ollama model responses are separately cached in `model_cache` under the same root, keyed by the model request and exact inputs. Use **Clear analysis and model caches** in Advanced Settings to force a fresh run. Set `DASHCAM_CACHE_DIR=/data/dashcam-cache` to place both caches on a writable mounted volume, `DASHCAM_DISABLE_RUN_CACHE=1` to bypass whole-analysis caching, or `DASHCAM_DISABLE_MODEL_CACHE=1` to disable both caches.
