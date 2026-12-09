"""Small REST client for Google Gemini API model listing and generation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values

from src.phase3.response_cache import cached_model_response


ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.5-flash-lite"


class GeminiAPIError(RuntimeError):
    """An API error with the response message and no credential data."""


def resolve_api_key(api_key: str | None = None) -> str | None:
    """Resolve a supplied key, then Space/local environment configuration."""
    key = (
        api_key
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or dotenv_values(ENV_FILE).get("GEMINI_API_KEY")
    )
    return key.strip() if key and key.strip() else None


def _api_key(api_key: str | None = None) -> str:
    key = resolve_api_key(api_key)
    if not key:
        raise GeminiAPIError(
            "No Gemini API key is configured. Set GEMINI_API_KEY or GOOGLE_API_KEY, "
            "or enter a key in the app's Gemini API Key field."
        )
    return key


def _headers(api_key: str | None = None) -> dict[str, str]:
    return {"x-goog-api-key": _api_key(api_key), "Content-Type": "application/json"}


def _response_json(response: requests.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not response.ok:
        message = payload.get("error", {}).get("message") or response.reason
        raise GeminiAPIError(f"Gemini API HTTP {response.status_code}: {message}")
    return payload


def list_models(api_key: str | None = None) -> list[dict[str, Any]]:
    """Return all models visible to this API key, following pagination."""
    models: list[dict[str, Any]] = []
    page_token: str | None = None

    while True:
        params: dict[str, Any] = {"pageSize": 100}
        if page_token:
            params["pageToken"] = page_token
        response = requests.get(
            f"{API_BASE}/models",
            headers=_headers(api_key),
            params=params,
            timeout=30,
        )
        page = _response_json(response)
        models.extend(page.get("models", []))
        page_token = page.get("nextPageToken")
        if not page_token:
            return models


def list_generate_content_models(api_key: str | None = None) -> list[dict[str, Any]]:
    """Filter the API model list to resources advertising generateContent."""
    return [
        model for model in list_models(api_key)
        if "generateContent" in model.get("supportedGenerationMethods", [])
    ]


def generate_content(
    model: str,
    *,
    system_prompt: str,
    user_text: str,
    images_b64: list[str] | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 1200,
    json_output: bool = False,
    api_key: str | None = None,
) -> str:
    """Call Gemini generateContent with optional base64 JPEG image parts."""
    model_id = model.removeprefix("models/").strip()
    if not model_id or "/" in model_id or ":" in model_id:
        raise GeminiAPIError("Invalid Gemini model ID.")

    parts: list[dict[str, Any]] = [{"text": user_text}]
    for image_b64 in images_b64 or []:
        parts.append({
            "inlineData": {"mimeType": "image/jpeg", "data": image_b64}
        })

    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }
    if json_output:
        body["generationConfig"]["responseMimeType"] = "application/json"

    def request_model() -> str:
        response = requests.post(
            f"{API_BASE}/models/{model_id}:generateContent",
            headers=_headers(api_key),
            json=body,
            timeout=180,
        )
        payload = _response_json(response)
        candidates = payload.get("candidates") or []
        if not candidates:
            feedback = payload.get("promptFeedback", {}).get("blockReason", "no candidate returned")
            raise GeminiAPIError(f"Gemini returned no response: {feedback}")
        response_parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in response_parts).strip()
        if not text:
            raise GeminiAPIError("Gemini returned an empty text response.")
        return text

    return cached_model_response(
        "gemini",
        {"model": model_id, "request": body},
        request_model,
    )
