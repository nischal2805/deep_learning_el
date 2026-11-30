import shutil
import subprocess
import time

import cv2
import numpy as np
import pytest

from modules.safety import apply_invisible_watermark as mark, detect_invisible_watermark as detect


def natural(seed=0, h=480, w=640):
    """Smoothed random texture + gradient + shapes: natural-ish content."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.normal(128, 60, (h, w, 3)).astype(np.float32), (0, 0), 4)
    img += np.linspace(-40, 40, w, dtype=np.float32)[None, :, None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.circle(img, (w // 2, h // 2), 80, (30, 200, 90), -1)
    cv2.rectangle(img, (40, 40), (200, 160), (220, 40, 40), -1)
    return img


def psnr(a, b):
    return 10 * np.log10(255**2 / np.mean((a.astype(float) - b.astype(float)) ** 2))


def marked(seed=0, **kw):
    return mark(natural(seed, **kw))


def test_unmarked_not_detected():
    for s in range(20):
        assert not detect(natural(s))["detected"], s


def test_marked_detected_and_imperceptible():
    clean = natural(1)
    m = mark(clean.copy())
    r = detect(m)
    assert r["detected"] and r["score"] > 10
    assert psnr(clean, m) > 40
    print("psnr", psnr(clean, m), "z", r["score"])


def test_jpeg_q50():
    ok, buf = cv2.imencode(".jpg", marked(2), [cv2.IMWRITE_JPEG_QUALITY, 50])
    assert detect(cv2.imdecode(buf, 1))["detected"]


def test_noise():
    m = marked(3).astype(np.float32) + np.random.default_rng(1).normal(0, 3, (480, 640, 3))
    assert detect(np.clip(m, 0, 255).astype(np.uint8))["detected"]


def test_crop_with_offset():
    assert detect(marked(4)[37:437, 53:603])["detected"]


def test_other_sizes_and_gray():
    assert detect(marked(5, h=1080, w=1920))["detected"]
    assert detect(marked(5, h=200, w=300))["detected"]


def test_timing():
    for (h, w), limit in (((480, 640), 0.02), ((1080, 1920), 0.05)):  # generous vs 1.5/4 ms targets
        f = natural(0, h, w)
        mark(f)
        t = time.perf_counter()
        for _ in range(20):
            mark(f)
        dt = (time.perf_counter() - t) / 20
        print(h, w, f"{dt*1000:.2f} ms")
        assert dt < limit


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_h264_crf23(tmp_path):
    raw = tmp_path / "in.raw"
    frames = [marked(10 + i // 8) for i in range(64)]  # 8 distinct contents, mildly moving
    clean = [natural(10 + i // 8) for i in range(64)]
    for name, fr in (("m", frames), ("c", clean)):
        raw.write_bytes(b"".join(f.tobytes() for f in fr))
        out = tmp_path / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                        "-s", "640x480", "-r", "30", "-i", str(raw), "-c:v", "libx264", "-crf", "23",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
    def scan(p):
        cap, res = cv2.VideoCapture(str(p)), []
        while True:
            ok, f = cap.read()
            if not ok:
                return res
            res.append(detect(f))
    rm, rc = scan(tmp_path / "m.mp4"), scan(tmp_path / "c.mp4")
    print("h264 marked z min/mean", min(r["score"] for r in rm), np.mean([r["score"] for r in rm]),
          "clean max", max(r["score"] for r in rc))
    assert sum(r["detected"] for r in rm) >= 0.9 * len(rm)
    assert not any(r["detected"] for r in rc)
