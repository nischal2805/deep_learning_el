"""Misuse-mitigation helpers: visible watermark, provenance metadata, local provenance log."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

import cv2
import numpy as np

import modules.globals

# Local, append-only; nothing is transmitted anywhere.
PROVENANCE_LOG = os.path.join(os.path.expanduser("~"), ".deep-live-cam", "provenance.jsonl")


def apply_watermark(frame: np.ndarray, text: str = "AI-GENERATED") -> np.ndarray:
    """Draw a semi-transparent label bottom-right. Modifies frame in place; only the ROI is blended."""
    h, w = frame.shape[:2]
    scale = max(0.25, min(w, h) / 900.0)
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = max(2, int(8 * scale))
    x1, y1 = w, h
    x0, y0 = max(0, x1 - tw - 2 * pad), max(0, y1 - th - base - 2 * pad)
    roi = frame[y0:y1, x0:x1]
    box = np.zeros_like(roi)  # small ROI-sized allocation only
    cv2.putText(box, text, (pad, pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    # darken ROI to 25% brightness, then paint text white where the mask is set
    dark = (roi >> 2) if roi.size else roi  # 25% of original brightness
    mask = box.max(axis=2, keepdims=True) > 0 if roi.size else None
    frame[y0:y1, x0:x1] = dark if mask is None else np.where(mask, 255, dark)
    return frame


def watermark_file(path: str) -> None:
    """Watermark an image file on disk in place (used for temp video frames)."""
    from modules import imread_unicode, imwrite_unicode
    img = imread_unicode(path)
    if img is not None:
        imwrite_unicode(path, apply_watermark(img))


def provenance_comment() -> str:
    return "Synthetic media generated with Deep-Live-Cam (face swap). Not authentic footage."


def metadata_args() -> list:
    """ffmpeg args embedding the provenance comment, when watermarking is enabled."""
    if getattr(modules.globals, "watermark_output", False):
        return ["-metadata", f"comment={provenance_comment()}"]
    return []


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log_provenance(source_path: str, target_path: str, output_path: str) -> None:
    """Append one JSON line to PROVENANCE_LOG. Never raises."""
    try:
        from modules import metadata
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": _sha256(source_path),
            "target_sha256": _sha256(target_path),
            "output_path": output_path,
            "app": f"{metadata.name} {metadata.version}",
        }
        os.makedirs(os.path.dirname(PROVENANCE_LOG), exist_ok=True)
        with open(PROVENANCE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        print(f"Provenance logging failed: {e}")
