"""Persistent cache for model responses keyed by exact request inputs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Callable


CACHE_ROOT = Path(
    os.environ.get(
        "DASHCAM_CACHE_DIR",
        str(Path(__file__).resolve().parents[2] / "outputs"),
    )
).expanduser()
CACHE_DIR = CACHE_ROOT / "model_cache"
CACHE_SCHEMA_VERSION = 1
_KEY_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_KEY_LOCKS_GUARD = threading.Lock()


def _cache_enabled() -> bool:
    return os.environ.get("DASHCAM_DISABLE_MODEL_CACHE", "0").strip().lower() not in {
        "1", "true", "yes", "on"
    }


def _request_digest(namespace: str, request: dict) -> str:
    canonical = json.dumps(
        {
            "schema_version": CACHE_SCHEMA_VERSION,
            "namespace": namespace,
            "request": request,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _read_cache(path: Path) -> str | None:
    try:
        with path.open("r", encoding="utf-8") as cache_file:
            entry = json.load(cache_file)
        response = entry.get("response")
        return response if isinstance(response, str) else None
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def _write_cache(path: Path, response: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as cache_file:
            json.dump({"response": response}, cache_file, ensure_ascii=False)
            temp_path = cache_file.name
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def cached_model_response(
    namespace: str,
    request: dict,
    compute: Callable[[], str],
) -> str:
    """Return a cached response or compute and persist it for this exact request."""
    if not _cache_enabled():
        print(f"[Cache] Disabled; requesting {namespace}")
        return compute()

    digest = _request_digest(namespace, request)
    cache_path = CACHE_DIR / namespace / f"{digest}.json"
    lock_key = (namespace, digest)
    with _KEY_LOCKS_GUARD:
        key_lock = _KEY_LOCKS.setdefault(lock_key, threading.Lock())

    with key_lock:
        response = _read_cache(cache_path)
        if response is not None:
            print(f"[Cache] Hit: {namespace} {digest[:12]}")
            return response

        print(f"[Cache] Miss: {namespace} {digest[:12]}")
        response = compute()
        if not isinstance(response, str):
            raise TypeError("Cached model responses must be strings.")

        try:
            _write_cache(cache_path, response)
        except OSError as exc:
            print(f"[Cache] Could not save {namespace} response: {exc}")
        return response


def clear_model_response_cache() -> str:
    """Remove saved model responses from the project-local cache directory."""
    if not CACHE_DIR.exists():
        return "Model response cache is already empty."

    try:
        shutil.rmtree(CACHE_DIR)
    except OSError as exc:
        return f"Could not clear model response cache: {exc}"
    return "Cleared saved model responses. The next analysis will query the models again."
