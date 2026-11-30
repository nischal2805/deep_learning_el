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


# --- Invisible watermark: keyed spread-spectrum, fixed-period tile -------------------------------
# A 128x128 px tile of +-1 PN cells (4x4 px each) is tiled over the frame and added to all channels
# at +-AMP levels. Fixed pixel period (not frame-size relative) so the detector can fold the image
# onto one tile and FFT-correlate, which also tolerates crops with offset.
_KEY = 0x44_4C_43_5F  # fixed project key
_TILE, _CELL, _AMP = 128, 4, 2
_Z_THRESHOLD = 6.0
_cache: dict = {}


def _tile_pattern() -> np.ndarray:
    if "tile" not in _cache:
        rng = np.random.default_rng(_KEY)
        cells = rng.integers(0, 2, (_TILE // _CELL, _TILE // _CELL)) * 2 - 1
        _cache["tile"] = np.kron(cells, np.ones((_CELL, _CELL))).astype(np.float32)
    return _cache["tile"]


def _frame_patterns(h: int, w: int, c: int):
    key = (h, w, c)
    if key not in _cache:
        if len(_cache) > 8:
            _cache.clear()
        t = _tile_pattern()
        full = np.tile(t, (-(-h // _TILE), -(-w // _TILE)))[:h, :w]
        pos = np.repeat((full > 0)[..., None] * _AMP, c, axis=2).astype(np.uint8)
        neg = np.repeat((full < 0)[..., None] * _AMP, c, axis=2).astype(np.uint8)
        _cache[key] = (np.ascontiguousarray(pos), np.ascontiguousarray(neg))
    return _cache[key]


def apply_invisible_watermark(frame: np.ndarray) -> np.ndarray:
    """Add the keyed pattern (+-2 levels, saturating) in place; returns frame. ~1 ms at 1080p."""
    h, w = frame.shape[:2]
    c = 1 if frame.ndim == 2 else frame.shape[2]
    pos, neg = _frame_patterns(h, w, c)
    if frame.ndim == 2:
        pos, neg = pos[..., 0], neg[..., 0]
    cv2.add(frame, pos, dst=frame)
    cv2.subtract(frame, neg, dst=frame)
    return frame


def detect_invisible_watermark(frame_or_path) -> dict:
    """Blind detection. Returns {"detected", "score" (peak z), "offset" (crop shift found)}."""
    img = frame_or_path
    if isinstance(img, (str, os.PathLike)):
        from modules import imread_unicode
        img = imread_unicode(str(img))
    if img is None:
        return {"detected": False, "score": 0.0, "offset": (0, 0)}
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = g.astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 3)
    h, w = hp.shape
    if h < _TILE or w < _TILE:
        hp = np.pad(hp, ((0, max(0, _TILE - h)), (0, max(0, _TILE - w))))
        h, w = hp.shape
    ph, pw = -(-h // _TILE) * _TILE, -(-w // _TILE) * _TILE
    padded = np.zeros((ph, pw), np.float32)
    padded[:h, :w] = hp
    cnt = np.zeros((ph, pw), np.float32)
    cnt[:h, :w] = 1
    fold = padded.reshape(ph // _TILE, _TILE, pw // _TILE, _TILE).sum((0, 2))
    n = cnt.reshape(ph // _TILE, _TILE, pw // _TILE, _TILE).sum((0, 2))
    fold /= np.maximum(n, 1)
    # circular cross-correlation with the tile via FFT; score = peak z against the correlation map
    corr = np.fft.irfft2(np.fft.rfft2(fold) * np.conj(np.fft.rfft2(_tile_pattern())), s=fold.shape)
    z = float((corr.max() - corr.mean()) / (corr.std() + 1e-9))
    dy, dx = np.unravel_index(int(corr.argmax()), corr.shape)
    return {"detected": z > _Z_THRESHOLD, "score": z, "offset": (int(dy), int(dx))}


def watermark_file(path: str) -> None:
    """Watermark an image file on disk in place (used for temp video frames).

    Invisible mark first, then the visible label (if enabled)."""
    from modules import imread_unicode, imwrite_unicode
    img = imread_unicode(path)
    if img is not None:
        if getattr(modules.globals, "invisible_watermark", False):
            apply_invisible_watermark(img)
        if getattr(modules.globals, "watermark_output", False):
            apply_watermark(img)
        imwrite_unicode(path, img)


def _main(argv) -> int:
    if len(argv) != 3 or argv[1] != "detect":
        print("usage: python -m modules.safety detect <image_or_video>")
        return 2
    path = argv[2]
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 1:
        votes = []
        for i in np.linspace(0, n - 1, min(10, n)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok:
                r = detect_invisible_watermark(fr)
                votes.append(r["detected"])
                print(f"frame {i}: z={r['score']:.1f} detected={r['detected']}")
        verdict = bool(votes) and sum(votes) > len(votes) / 2
    else:
        r = detect_invisible_watermark(path)
        print(f"z={r['score']:.1f} offset={r['offset']}")
        verdict = r["detected"]
    print("VERDICT:", "watermark DETECTED" if verdict else "no watermark detected")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(_main(__import__("sys").argv))


def provenance_comment() -> str:
    inv = "on" if getattr(modules.globals, "invisible_watermark", False) else "off"
    return f"Synthetic media generated with Deep-Live-Cam (face swap). Not authentic footage. [invisible_watermark: {inv}]"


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
            "visible_watermark": bool(getattr(modules.globals, "watermark_output", False)),
            "invisible_watermark": bool(getattr(modules.globals, "invisible_watermark", False)),
        }
        os.makedirs(os.path.dirname(PROVENANCE_LOG), exist_ok=True)
        with open(PROVENANCE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        print(f"Provenance logging failed: {e}")
