import json
from unittest import mock

import numpy as np

import modules.globals
from modules import safety


def test_watermark_roi_only_and_shape():
    f = np.full((480, 640, 3), 200, np.uint8)
    ref = f.copy()
    out = safety.apply_watermark(f)
    assert out.shape == ref.shape and out.dtype == np.uint8
    diff = np.argwhere((out != ref).any(axis=2))
    assert len(diff) > 0
    assert diff[:, 0].min() > 480 // 2 and diff[:, 1].min() > 640 // 2  # bottom-right only
    assert (out[:240] == ref[:240]).all()


def test_watermark_tiny_frame():
    f = np.full((32, 32, 3), 100, np.uint8)
    assert safety.apply_watermark(f).shape == (32, 32, 3)


def test_log_provenance(tmp_path):
    src, tgt = tmp_path / "s.bin", tmp_path / "t.bin"
    src.write_bytes(b"a"); tgt.write_bytes(b"b")
    log = tmp_path / "log" / "p.jsonl"
    with mock.patch.object(safety, "PROVENANCE_LOG", str(log)):
        safety.log_provenance(str(src), str(tgt), "out.mp4")
        safety.log_provenance("missing", "missing", "x")  # must not raise
    lines = log.read_text().splitlines()
    assert len(lines) == 1
    e = json.loads(lines[0])
    assert len(e["source_sha256"]) == 64 and e["output_path"] == "out.mp4"


def test_metadata_args_follow_flag():
    with mock.patch.object(modules.globals, "watermark_output", True, create=True):
        args = safety.metadata_args()
    assert args == ["-metadata", f"comment={safety.provenance_comment()}"]
    with mock.patch.object(modules.globals, "watermark_output", False, create=True):
        assert safety.metadata_args() == []


def test_create_video_passes_metadata(tmp_path):
    from modules import utilities
    calls = []
    with mock.patch.object(modules.globals, "watermark_output", True, create=True), \
         mock.patch.object(utilities, "run_ffmpeg", side_effect=lambda a: calls.append(a) or True), \
         mock.patch("os.path.isfile", return_value=True):
        utilities.create_video(str(tmp_path / "t.mp4"), 30.0)
    assert any(f"comment={safety.provenance_comment()}" in c for c in calls)


def _run_pipe(flag):
    import io
    from modules.processors.frame import core as fcore

    w, h = 4, 4
    size = w * h * 3

    class Proc:
        def __init__(self, data, out=None):
            self.stdout = io.BytesIO(data)
            self.stdin = out
            self.stderr = io.BytesIO()
            self.returncode = 0

        def wait(self):
            pass

        def kill(self):
            pass

    sink = mock.MagicMock()
    procs = iter([Proc(bytes(size)), Proc(b"", sink)])
    fp = mock.Mock(process_frame=lambda _s, f, **_k: f)
    with mock.patch.object(modules.globals, "watermark_output", flag), \
            mock.patch.object(modules.globals, "many_faces", True), \
            mock.patch.object(fcore.subprocess, "Popen", lambda *a, **k: next(procs)), \
            mock.patch.object(fcore, "tqdm", mock.MagicMock()), \
            mock.patch.object(fcore.os.path, "isfile", return_value=True), \
            mock.patch.object(fcore, "apply_watermark", side_effect=lambda f: f) as wm:
        assert fcore._run_pipe_pipeline("t", "o", 30, None, [fp], w, h, size, 1, "libx264", [])
    return wm


def test_pipe_pipeline_watermarks_only_when_enabled():
    assert _run_pipe(True).call_count == 1
    assert _run_pipe(False).call_count == 0
