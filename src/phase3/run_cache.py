"""Persistent cache for complete dashcam analysis runs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from PIL import Image
import numpy as np


CACHE_ROOT = Path(
    os.environ.get(
        "DASHCAM_CACHE_DIR",
        str(Path(__file__).resolve().parents[2] / "outputs"),
    )
).expanduser()
RUN_CACHE_DIR = CACHE_ROOT / "run_cache"
RUN_CACHE_SCHEMA_VERSION = 1
PIPELINE_CACHE_VERSION = 1
_RUN_LOCKS: dict[str, threading.Lock] = {}
_RUN_LOCKS_GUARD = threading.Lock()


def _cache_enabled() -> bool:
    disabled = {"1", "true", "yes", "on"}
    return all(
        os.environ.get(variable, "0").strip().lower() not in disabled
        for variable in ("DASHCAM_DISABLE_MODEL_CACHE", "DASHCAM_DISABLE_RUN_CACHE")
    )


def analysis_run_key(video_path: str | Path, settings: dict[str, Any]) -> str | None:
    """Hash exact video bytes and output-affecting settings without storing the video."""
    if not _cache_enabled():
        return None

    path = Path(video_path)
    if not path.is_file():
        return None

    video_hash = hashlib.sha256()
    try:
        with path.open("rb") as video_file:
            for chunk in iter(lambda: video_file.read(1024 * 1024), b""):
                video_hash.update(chunk)
    except OSError as exc:
        print(f"[RunCache] Could not fingerprint video: {exc}")
        return None

    key_payload = {
        "schema_version": RUN_CACHE_SCHEMA_VERSION,
        "pipeline_version": PIPELINE_CACHE_VERSION,
        "video_sha256": video_hash.hexdigest(),
        "settings": settings,
    }
    canonical = json.dumps(
        key_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _run_lock(key: str) -> threading.Lock:
    with _RUN_LOCKS_GUARD:
        return _RUN_LOCKS.setdefault(key, threading.Lock())


def load_analysis_run(key: str, source_video_path: str | Path) -> dict[str, Any] | None:
    """Load a completed run, returning None for missing or incomplete entries."""
    entry_dir = RUN_CACHE_DIR / key
    manifest_path = entry_dir / "manifest.json"
    try:
        with manifest_path.open("r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        if manifest.get("schema_version") != RUN_CACHE_SCHEMA_VERSION:
            return None

        gallery: list[np.ndarray] = []
        for image_name in manifest.get("gallery_files", []):
            if Path(image_name).name != image_name:
                return None
            image_path = entry_dir / image_name
            if not image_path.is_file():
                return None
            with Image.open(image_path) as image_file:
                gallery.append(np.asarray(image_file.convert("RGB")).copy())

        pdf_name = manifest.get("pdf_file")
        if pdf_name and Path(pdf_name).name != pdf_name:
            return None
        pdf_path = entry_dir / pdf_name if pdf_name else None
        if pdf_path and not pdf_path.is_file():
            return None

        clip_name = manifest.get("clip_file")
        clip_path: Path | None
        if manifest.get("clip_is_source"):
            clip_path = Path(source_video_path)
            if not clip_path.is_file():
                return None
        elif clip_name:
            if Path(clip_name).name != clip_name:
                return None
            clip_path = entry_dir / clip_name
            if not clip_path.is_file():
                return None
        else:
            clip_path = None

        json_text = manifest.get("json_text")
        prose = manifest.get("prose")
        if not isinstance(json_text, str) or not isinstance(prose, str):
            return None

        return {
            "gallery": gallery,
            "json": json_text,
            "prose": prose,
            "pdf": str(pdf_path) if pdf_path else None,
            "clip": str(clip_path) if clip_path else None,
        }
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def save_analysis_run(
    key: str | None,
    *,
    source_video_path: str | Path,
    clip_path: str | Path | None,
    gallery: list[np.ndarray],
    json_text: str,
    prose: str,
    pdf_path: str | Path | None,
) -> None:
    """Persist final display artifacts; never copies the uploaded source video."""
    if not key or not _cache_enabled():
        return

    entry_dir = RUN_CACHE_DIR / key
    lock = _run_lock(key)
    with lock:
        try:
            RUN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            if (entry_dir / "manifest.json").is_file():
                return

            entry_dir.mkdir(parents=True, exist_ok=True)
            gallery_files: list[str] = []
            for index, frame_rgb in enumerate(gallery, start=1):
                image_name = f"frame_{index:03d}.jpg"
                Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).save(
                    entry_dir / image_name,
                    format="JPEG",
                    quality=92,
                    optimize=True,
                )
                gallery_files.append(image_name)

            pdf_file = None
            if pdf_path and Path(pdf_path).is_file():
                pdf_file = "report.pdf"
                shutil.copy2(pdf_path, entry_dir / pdf_file)

            clip_file = None
            clip_is_source = False
            if clip_path and Path(clip_path).is_file():
                try:
                    clip_is_source = Path(clip_path).resolve() == Path(source_video_path).resolve()
                except OSError:
                    clip_is_source = False
                if not clip_is_source:
                    clip_file = "incident_clip.mp4"
                    shutil.copy2(clip_path, entry_dir / clip_file)

            manifest = {
                "schema_version": RUN_CACHE_SCHEMA_VERSION,
                "pipeline_version": PIPELINE_CACHE_VERSION,
                "json_text": json_text,
                "prose": prose,
                "gallery_files": gallery_files,
                "pdf_file": pdf_file,
                "clip_file": clip_file,
                "clip_is_source": clip_is_source,
            }
            manifest_path = entry_dir / "manifest.json"
            temp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    "w", encoding="utf-8", dir=entry_dir, suffix=".tmp", delete=False
                ) as manifest_file:
                    json.dump(manifest, manifest_file, ensure_ascii=False)
                    temp_path = manifest_file.name
                os.replace(temp_path, manifest_path)
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)
            print(f"[RunCache] Saved complete analysis {key[:12]}")
        except Exception as exc:
            # A cache write must never turn a successful analysis into a failed run.
            print(f"[RunCache] Could not save complete analysis: {exc}")


def clear_analysis_run_cache() -> str:
    """Remove cached full-analysis artifacts."""
    if not RUN_CACHE_DIR.exists():
        return "Full analysis cache is already empty."
    try:
        shutil.rmtree(RUN_CACHE_DIR)
    except OSError as exc:
        return f"Could not clear full analysis cache: {exc}"
    return "Cleared full analysis cache."
