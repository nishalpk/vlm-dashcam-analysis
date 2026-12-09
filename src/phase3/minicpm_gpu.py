"""Lazy MiniCPM-V 2.6 inference helpers, called from a Spaces GPU handler."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def _load_minicpm_model():
    """Load model only on first inference inside the decorated Spaces GPU call."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "openbmb/MiniCPM-V-2_6",
        trust_remote_code=True,
    )
    model = AutoModel.from_pretrained(
        "openbmb/MiniCPM-V-2_6",
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
    ).eval().cuda()
    return model, tokenizer


def _to_pil(frame: Any) -> Image.Image:
    if isinstance(frame, Image.Image):
        image = frame.convert("RGB")
    elif isinstance(frame, (str, bytes)):
        image = Image.open(frame).convert("RGB")
    else:
        array = np.asarray(frame)
        if array.ndim == 3 and array.shape[2] == 3:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(array).convert("RGB")

    if image.width > 768:
        height = max(1, round(image.height * 768 / image.width))
        image = image.resize((768, height), Image.Resampling.LANCZOS)
    return image


def _parse_response(raw_response: Any) -> dict[str, Any]:
    if isinstance(raw_response, (tuple, list)) and raw_response:
        raw_response = raw_response[0]
    raw_text = str(raw_response or "")
    try:
        parsed = json.loads(raw_text.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", raw_text)
        try:
            parsed = json.loads(match.group()) if match else None
        except json.JSONDecodeError:
            parsed = None

    if not isinstance(parsed, dict):
        parsed = {
            "vehicles": [],
            "fault_analysis": "MiniCPM-V did not return parseable JSON.",
            "conditions": {"road": "unknown", "weather": "unknown", "visibility": "unknown"},
            "severity": "unknown",
            "timeline": [],
            "confidence_flag": True,
        }

    parsed.setdefault("vehicles", [])
    parsed.setdefault("fault_analysis", "")
    conditions = parsed.get("conditions")
    if not isinstance(conditions, dict):
        conditions = {}
    parsed["conditions"] = {
        key: str(conditions.get(key) or "unknown")
        for key in ("road", "weather", "visibility")
    }
    parsed.setdefault("severity", "unknown")
    parsed.setdefault("timeline", [])
    parsed["confidence_flag"] = bool(parsed.get("confidence_flag", False))
    return parsed


def run_minicpm_passes(
    frames: list[Any],
    temperatures: list[float],
    prompt: str,
) -> list[dict[str, Any]]:
    """Run one or more temperatures while retaining a single loaded GPU model."""
    model, tokenizer = _load_minicpm_model()
    images = [_to_pil(frame) for frame in frames]
    content = [*images, prompt]
    results: list[dict[str, Any]] = []
    for temperature in temperatures:
        response = model.chat(
            image=None,
            msgs=[{"role": "user", "content": content}],
            tokenizer=tokenizer,
            sampling=True,
            temperature=float(temperature),
        )
        results.append(_parse_response(response))
    return results
