"""Thread-safe live-preview metrics: latency/FPS window, identity similarity, GPU poll."""
from __future__ import annotations

import csv
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Callable, Optional

import numpy as np

WINDOW = 300
SIM_EVERY_N = 15


class LiveMetrics:
    def __init__(self, window: int = WINDOW):
        self._lock = threading.Lock()
        self._rows: deque = deque(maxlen=window)  # each row: [timestamp, latency_ms, id_sim|None]
        self.face_detected: Optional[bool] = None
        self.last_similarity: Optional[float] = None

    def record_frame(self, latency_ms: float, timestamp: Optional[float] = None) -> list:
        """Add a frame; returns its row so a late similarity can be attached."""
        row = [time.time() if timestamp is None else timestamp, float(latency_ms), None]
        with self._lock:
            self._rows.append(row)
        return row

    def set_similarity(self, row: list, value: Optional[float]) -> None:
        with self._lock:  # row may already be evicted from the window; harmless
            row[2] = value
            if value is not None:
                self.last_similarity = value

    def snapshot(self) -> dict:
        with self._lock:
            rows = [tuple(r) for r in self._rows]
            last_sim = self.last_similarity
        out = {"fps": 0.0, "p50": None, "p95": None, "sim_last": last_sim,
               "sim_mean": None, "frames": len(rows)}
        if len(rows) >= 2 and rows[-1][0] > rows[0][0]:
            out["fps"] = (len(rows) - 1) / (rows[-1][0] - rows[0][0])
        if rows:
            lat = np.array([r[1] for r in rows])
            out["p50"], out["p95"] = (float(v) for v in np.percentile(lat, [50, 95]))
        sims = [r[2] for r in rows if r[2] is not None]
        if sims:
            out["sim_mean"] = float(np.mean(sims))
        return out

    def export_csv(self, path: str) -> int:
        with self._lock:
            rows = [tuple(r) for r in self._rows]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "latency_ms", "fps", "id_similarity"])
            prev = None
            for ts, lat, sim in rows:
                fps = "" if prev is None or ts <= prev else f"{1.0 / (ts - prev):.2f}"
                w.writerow([f"{ts:.6f}", f"{lat:.3f}", fps, "" if sim is None else f"{sim:.4f}"])
                prev = ts
        return len(rows)


def cosine(a, b) -> Optional[float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / n) if n > 0 else None


class SimilaritySampler:
    """Every Nth frame, embeds the swapped output on a background thread.

    1-slot queue: submit() never blocks and drops the sample if the thread is busy.
    """

    def __init__(self, metrics: LiveMetrics, analyse: Optional[Callable] = None,
                 every_n: int = SIM_EVERY_N):
        self._metrics = metrics
        self._analyse = analyse or self._default_analyse
        self._every_n = every_n
        self._count = 0
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="id-sim")
        self._thread.start()

    @staticmethod
    def _default_analyse(frame):
        from modules.face_analyser import get_one_face
        return get_one_face(frame)

    def maybe_submit(self, frame, row: list, source_embedding) -> bool:
        self._count += 1
        if source_embedding is None or self._count % self._every_n:
            return False
        try:
            self._q.put_nowait((frame.copy(), row, source_embedding))
            return True
        except queue.Full:
            return False

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame, row, src = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            sim = None
            try:
                face = self._analyse(frame)
                emb = getattr(face, "normed_embedding", None) if face is not None else None
                if emb is not None:
                    sim = cosine(src, emb)
            except Exception:
                sim = None
            self._metrics.set_similarity(row, sim)

    def close(self) -> None:
        self._stop.set()


class GpuPoller:
    """Polls nvidia-smi every `interval` s; gives up (available=False) on first failure."""

    CMD = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
           "--format=csv,noheader,nounits"]

    def __init__(self, interval: float = 2.0):
        self.util: Optional[float] = None
        self.mem_used: Optional[float] = None
        self.mem_total: Optional[float] = None
        self.available = True
        self._interval = interval
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="gpu-poll").start()

    @staticmethod
    def parse(text: str):
        u, mu, mt = (float(x) for x in text.strip().splitlines()[0].split(","))
        return u, mu, mt

    def _run(self) -> None:
        kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}  # CREATE_NO_WINDOW
        while not self._stop.is_set():
            try:
                res = subprocess.run(self.CMD, capture_output=True, text=True, timeout=2,
                                     check=True, **kw)
                self.util, self.mem_used, self.mem_total = self.parse(res.stdout)
            except Exception:
                self.available = False
                return
            self._stop.wait(self._interval)

    def close(self) -> None:
        self._stop.set()
