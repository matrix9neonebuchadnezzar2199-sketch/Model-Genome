"""Stream downloads from Hugging Face (models + datasets) without extra dependencies."""
from __future__ import annotations

import logging
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

_CHUNK = 1024 * 1024


def hf_resolve_url(repo: str, path: str, *, dataset: bool = False) -> str:
    segment = path.split("/")
    encoded = "/".join(urllib.request.quote(part, safe="") for part in segment)
    if dataset:
        return f"https://huggingface.co/datasets/{repo}/resolve/main/{encoded}"
    return f"https://huggingface.co/{repo}/resolve/main/{encoded}"


def download_file(
    url: str,
    dest: Path,
    *,
    on_progress: Callable[[int, int | None], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> None:
    """Download ``url`` to ``dest`` atomically (``.part`` then rename)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Model-Genome/theta-installer"})
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=120) as resp:
            total = resp.headers.get("Content-Length")
            total_i = int(total) if total and total.isdigit() else None
            received = 0
            with part.open("wb") as out:
                while True:
                    if cancel_check and cancel_check():
                        raise InterruptedError("download cancelled")
                    chunk = resp.read(_CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    received += len(chunk)
                    if on_progress:
                        on_progress(received, total_i)
    except Exception:
        if part.is_file():
            try:
                part.unlink()
            except OSError:
                logger.warning("could not remove partial download: %s", part, exc_info=True)
        raise
    if cancel_check and cancel_check():
        raise InterruptedError("download cancelled")
    part.replace(dest)