# Real-Time One-Shot Face Swapping: A Responsible, Instrumented Deep-Live-Cam

<p align="center">
  <img src="media/demo.gif" alt="Demo GIF" width="720">
</p>

> Academic Deep Learning project. For research and education only. Read [Ethics & responsible use](#2-ethics--responsible-use) before running anything.

## Abstract

Real-time face swapping is now possible on a consumer laptop from a single source photograph. This project studies and extends an open-source implementation of such a system. We keep the underlying pipeline (SCRFD face detection, ArcFace identity embedding, the one-shot `inswapper_128` generator, mask-based paste-back and optional GFPGAN/GPEN face restoration) and add three things: (1) a redesigned PySide6 interface with a guided four-step flow and a real, smoothed FPS and per-frame latency readout; (2) a set of misuse-mitigation features (visible AI-generated watermark, container metadata, a local provenance log, a consent dialog and a fail-closed NSFW filter); and (3) a documented research proposal for training-free acceleration (keyframe propagation and identity-frozen quantized engines). Performance numbers are intentionally not reported here: they are listed as "to be measured" in [Section 7](#7-evaluation-methodology).

## Built on Deep-Live-Cam

This repository is a derivative work of **[Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam)** by hacksider and its contributors, released under the **GNU AGPL-3.0**. The face-swap pipeline, model loading, CLI and most processing code are theirs. All credit for the original system goes to those authors. Our changes are listed above and in the commit history. Because of the AGPL-3.0, this derivative is also AGPL-3.0; see [LICENSE](LICENSE).

Other components we depend on:

- **[insightface](https://github.com/deepinsight/insightface)**: SCRFD detection, ArcFace recognition, the `buffalo_l` model pack and the `inswapper_128` swapper. These models are licensed for **non-commercial research use only**; commercial use requires a separate licence from the insightface authors.
- **[GFPGAN](https://github.com/TencentARC/GFPGAN)** (Tencent ARC) and **GPEN** (face restoration) for the optional enhancement stage. ONNX conversions are hosted by the Deep-Live-Cam author on Hugging Face.
- ONNX Runtime, OpenCV, PySide6, and opennsfw2 (optional NSFW filter).

---

## 2. Ethics & responsible use

Face swapping can be used to harass people, commit fraud and spread misinformation. This project is published for **research and education**.

- **Consent.** Only use a face you own or have explicit, informed consent to use. Never use a real person's likeness to deceive, impersonate, harass or embarrass them.
- **Disclosure.** Label every output as synthetic when you share it.
- **Intended use.** Studying real-time generative pipelines, benchmarking, and developing detection or mitigation methods.
- **Law.** You are responsible for complying with the laws that apply to you. The authors accept no responsibility for misuse.

Safety features in this fork (details, threat model and honest limits in **[docs/SAFETY.md](docs/SAFETY.md)**):

| Feature | Summary |
|---|---|
| Visible watermark | "AI-GENERATED" label on image outputs and every video frame. On by default; disable with `--no-watermark` or the Safety tab. |
| Container metadata | Video outputs carry a `comment=` tag stating the content is synthetic. |
| Provenance log | `~/.deep-live-cam/provenance.jsonl`: timestamp, SHA-256 of source and target, output path, app version. Local only, never transmitted. |
| Consent dialog | First-launch responsible-use notice that must be accepted. |
| NSFW filter | Optional (`--nsfw-filter`). If enabled but the classifier cannot run, the target is **refused** (fails closed). |

These are friction and attribution aids, not enforcement: a watermark can be cropped, metadata is stripped on re-encode, and a user who edits the code can remove all of it.

---

## 3. Introduction and related work

**Motivation.** One-shot swappers need no per-identity training, so impersonation costs a webcam and one photo. Understanding how cheaply these systems run, where their per-frame time goes, and how they can be made accountable is relevant to both efficiency research and deepfake defence.

**Related work (brief).** Identity-conditioned one-shot swapping builds on SimSwap (Chen et al., ACM MM 2020, arXiv:2106.06340), with later work such as BlendFace (Shiohara et al., ICCV 2023, arXiv:2307.10854) and the lightweight MobileFaceSwap (Xu et al., AAAI 2022, arXiv:2201.03808). Video-oriented approaches include LivingSwap (arXiv:2512.07951) and StreamingSwap (arXiv:2610.26681), which need trained video models. Our proposed acceleration is inspired by keyframe feature propagation for video recognition (Deep Feature Flow, Zhu et al., CVPR 2017, arXiv:1611.07715) and adaptive keyframe scheduling (Li, Shi and Lin, CVPR 2018, arXiv:1804.00389). The survey and the full reference list are in [docs/research/optimization_proposal.md](docs/research/optimization_proposal.md).

---

## 4. System architecture

```mermaid
flowchart LR
    A[Source photo] --> D[SCRFD detection]
    B[Target image / video / webcam] --> D2[SCRFD detection]
    D --> E[ArcFace embedding<br/>identity latent]
    E --> G
    D2 --> F[Align face crop 128x128]
    F --> G[inswapper_128<br/>one-shot generator]
    G --> H[Mask and paste-back<br/>optional mouth mask]
    H --> I[Optional enhancer<br/>GFPGAN / GPEN]
    I --> J[AI-GENERATED watermark]
    J --> K[Output: file, preview or live window]
    K -.-> L[Provenance log + metadata]
```

| Stage | What it does | File |
|---|---|---|
| Entry point and CLI | Parses flags, selects execution providers, runs image/video/live modes | `run.py`, `modules/core.py` |
| Face analysis | insightface `buffalo_l`: SCRFD detection, ArcFace embedding, 2d106 landmarks; a detection-only fast path is used in live mode | `modules/face_analyser.py` |
| Face swapper | Loads `inswapper_128`, swaps the aligned crop, pastes back with a feathered mask; async live swap | `modules/processors/frame/face_swapper.py` |
| Mouth mask | Keeps the target's real mouth region | `modules/processors/frame/face_masking.py` |
| Enhancers | GFPGAN-1024, GPEN-BFR-256 / 512 ONNX restorers | `modules/processors/frame/face_enhancer.py`, `face_enhancer_gpen256.py`, `face_enhancer_gpen512.py`, `_onnx_enhancer.py` |
| Frame pipeline | Chains processors over frames; video I/O with ffmpeg | `modules/processors/frame/core.py`, `modules/utilities.py` |
| Safety | Watermark, ffmpeg metadata args, provenance log | `modules/safety.py` |
| NSFW filter | opennsfw2 classifier on target | `modules/predicter.py` |
| Model download | Fetches required models from Hugging Face with size checks | `modules/model_downloader.py` |
| GUI | PySide6 window, live loop, FPS badge, consent dialog | `modules/ui.py` |
| Benchmark | Standalone per-stage timing script | `benchmark_pipeline.py` |

---

## 5. Installation

### Prerequisites

- Python 3.11 to 3.14 (3.14 recommended), pip, git
- [ffmpeg](https://ffmpeg.org/) on your `PATH`
- Windows: [Visual Studio 2022 runtimes](https://visualstudio.microsoft.com/visual-cpp-build-tools/)

### Clone and install

```bash
git clone https://github.com/nischal2805/deep_learning_el.git
cd deep_learning_el
python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/macOS:  source venv/bin/activate
pip install -r requirements.txt
```

macOS (Apple Silicon): `brew install python@3.14 python-tk@3.14`, then create the venv with `python3.14` and install as above.

### Required models

Download into the `models/` folder. Links use `https://huggingface.co/hacksider/deep-live-cam/resolve/main/<file>`.

| File | Size | Required? | Purpose |
|---|---|---|---|
| [`inswapper_128_fp16.onnx`](https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx) | ~278 MB | **Yes** | Face swap generator |
| [`gfpgan-1024.onnx`](https://huggingface.co/hacksider/deep-live-cam/resolve/main/gfpgan-1024.onnx) | ~366 MB | Optional | High-quality face enhancement |
| [`GPEN-BFR-256.onnx`](https://huggingface.co/hacksider/deep-live-cam/resolve/main/GPEN-BFR-256.onnx) | ~76 MB | Optional | Faster enhancer, better for live use |
| `buffalo_l` pack | ~340 MB | Automatic | Downloaded on first run (detection, recognition, landmarks) |

The rest of that Hugging Face repository (~100 GB) is **not** needed. `benchmark_pipeline.py` additionally expects the FP32 `models/inswapper_128.onnx` (~554 MB, same repository).

### Execution providers

**CPU** (works everywhere, slowest): `python run.py`. First run downloads models.

**CUDA (NVIDIA)**

1. Install [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive).
2. Install [cuDNN](https://developer.nvidia.com/rdp/cudnn-archive) for CUDA 12.x (v8.9.7 per upstream) and put its `bin` directory on `PATH`.
3. Install the GPU packages:

```bash
pip install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip uninstall onnxruntime onnxruntime-gpu
pip install onnxruntime-gpu==1.26.0
python run.py --execution-provider cuda
```

**DirectML (Windows, any GPU)**

```bash
pip uninstall onnxruntime onnxruntime-directml
pip install onnxruntime-directml==1.21.0
python run.py --execution-provider dml
```

**CoreML (Apple Silicon)**: no extra install; `requirements.txt` pulls the official `onnxruntime` with CoreML. Remove `onnxruntime-silicon` if present.

```bash
python3.14 run.py --execution-provider coreml
```

OpenVINO (Intel) is also supported by the code; see the upstream README for version pairing.

### Recommended setup for an RTX 4060 Laptop (8 GB)

- Provider: CUDA (`--execution-provider cuda`, or `run-cuda.bat` on Windows).
- Camera: 640x480 capture (the default; set in the Live tab). Higher resolutions add CPU decode and post-processing cost without improving the 128 px swap.
- Enhancer: **off**, or GPEN-256 (`--frame-processor face_swapper face_enhancer_gpen256`) for live use. GFPGAN-1024 is better suited to offline video.
- Keep the laptop on AC power and in a high-performance power plan before measuring anything.

---

## 6. Usage

### GUI

```bash
python run.py
```

On first launch you must accept the responsible-use dialog. The window follows four steps:

1. **Source face**: pick the photo of the (consenting) person whose face will be applied.
2. **Target**: pick a target image or video, or choose a camera for Live.
3. **Options** (tabs): *Face swap*, *Enhancement*, *Mouth mask*, *Output*, *Live*, *Safety*.
4. **Run**: **Start** (process the target to a file), **Preview** (show processed output), **Live** (real-time webcam swap). Buttons enable only when their inputs are valid, and the status bar says what is missing. **Destroy** stops and closes the app.

**Live mode.** Select a source face and press Live. The preview window opens after the models warm up (this can take 10 to 30 seconds). Use a capture tool such as OBS to stream the window. Choose a new source image to change the face.

**FPS badge.** A badge at the top left of the live preview shows the smoothed frame rate (exponential moving average, alpha 0.2) and the per-frame processing time, e.g. `27.4 FPS | 31 ms`. It is shown by default and can be toggled ("Show FPS"). The colour indicates:

| Colour | FPS |
|---|---|
| Green | 24 or above |
| Yellow | 15 to 24 |
| Red | below 15 |

### Command line

Passing `-s/--source` runs in CLI mode (no window).

| Example | Purpose |
|---|---|
| `python run.py -s face.jpg -t video.mp4 -o out.mp4` | Swap a face into a video |
| `python run.py -s face.jpg -t photo.jpg -o out.jpg` | Swap into an image |
| `python run.py -s face.jpg -t video.mp4 -o out.mp4 --execution-provider cuda` | Run on the GPU |
| `python run.py -s face.jpg -t video.mp4 -o out.mp4 --frame-processor face_swapper face_enhancer` | Add GFPGAN enhancement |
| `python run.py -s face.jpg -t video.mp4 -o out.mp4 --frame-processor face_swapper face_enhancer_gpen256` | Add the faster GPEN-256 enhancer |
| `python run.py -s face.jpg -t group.mp4 -o out.mp4 --many-faces` | Swap every detected face |
| `python run.py -s face.jpg -t video.mp4 -o out.mp4 --map-faces` | Map specific source faces to specific target faces |
| `python run.py -s face.jpg -t video.mp4 -o out.mp4 --mouth-mask` | Keep the target's original mouth |
| `python run.py -s face.jpg -t video.mp4 -o out.mp4 --keep-fps --video-encoder libx265 --video-quality 23` | Keep source FPS; choose encoder and quality (0 to 51, default 18) |
| `python run.py -s face.jpg -t video.mp4 -o out.mp4 --nsfw-filter` | Enable the NSFW filter (fails closed) |
| `python run.py -s face.jpg -t video.mp4 -o out.mp4 --no-watermark` | Disable the watermark and provenance metadata (not recommended; see Ethics) |
| `python run.py --det-size 320 --execution-provider cuda` | Smaller detector input (160, 320 or 640) for speed |

Other flags: `--keep-audio` (default on), `--keep-frames`, `--live-mirror`, `--live-resizable`, `--max-memory GB`, `--execution-threads N`, `-l/--lang`, `-v/--version`. Run `python run.py --help` for the authoritative list.

Note: with the watermark enabled, video runs use the slower disk-based frame pipeline (see docs/SAFETY.md).

---

## 7. Evaluation methodology

**No results are reported in this README.** Every number below is "to be measured".

### Benchmarking the pipeline

`benchmark_pipeline.py` is a standalone, webcam-only script (no UI, no arguments):

```bash
python benchmark_pipeline.py
```

It opens the default camera at 1080p60 MJPEG, takes a source face from a warm-up frame, then runs 200 frames through detection, swap and paste-back, printing per-stage average/min/max in ms, effective FPS, and FPS excluding camera wait. Caveats: it loads the FP32 `models/inswapper_128.onnx` without the app's FP16 selection or CUDA-graph path, detects every 3rd frame, and does not report percentiles. The research proposal (Section 5.5) lists planned extensions: video replay input, the app's own model loaders, p50/p95/p99 timers, and CSV output.

### Metrics

| Metric | Definition | Status |
|---|---|---|
| Throughput FPS | Frames processed per second, steady state after warm-up | to be measured |
| Latency p50 / p95 | Per-frame time from capture to display-ready frame | to be measured |
| Identity similarity | Cosine similarity between ArcFace embeddings of the swapped output and the source face (ideally also with an independent recognizer) | to be measured |

Measurement hygiene: fixed capture resolution, AC power, locked clocks where possible, and discard of warm-up frames. Report hardware, driver, CUDA and onnxruntime versions with every result.

| Configuration (RTX 4060 Laptop, 640x480) | FPS | p50 / p95 (ms) | ID cosine |
|---|---|---|---|
| Swap only | to be measured | to be measured | to be measured |
| Swap + GPEN-256 | to be measured | to be measured | to be measured |
| Swap + GFPGAN-1024 | to be measured | to be measured | to be measured |

---

## 8. Future work

The full proposal is in **[docs/research/optimization_proposal.md](docs/research/optimization_proposal.md)**. It is a proposal: no code for it exists yet, and its latency figures are estimates. In summary:

- **KeySwap (training-free keyframe propagation).** Run the generator (and enhancer) only on keyframes. For in-between frames, estimate small residual flow in the aligned-face space and warp the keyframe output, with an error-triggered scheduler and special handling for mouth and eye disocclusion. Hypothesis: 2 to 4x fewer generator calls with small identity drift and less flicker.
- **Identity-frozen, quantized engines.** Since the source identity is fixed per session, fold the identity latent into the graph, then apply TensorRT FP16 and INT8/FP8 post-training quantization with identity-aware calibration.
- **Engineering baselines** done first so gains are not inflated: landmark tracking between detections, ROI-limited blending, faster Poisson blending, TensorRT for the detector and enhancers.
- **Safety:** C2PA content credentials, robust invisible watermarking, and detector self-checks (see docs/SAFETY.md).

---

## 9. Project structure

```
.
├── run.py                      # entry point
├── benchmark_pipeline.py       # webcam pipeline benchmark
├── requirements.txt
├── run-cuda.bat / run-directml.bat
├── docs/
│   ├── SAFETY.md               # threat model and mitigations
│   └── research/optimization_proposal.md
├── media/                      # demo GIFs and images
├── models/                     # ONNX models (downloaded)
├── locales/                    # UI translations
├── modules/
│   ├── core.py                 # CLI args, run modes
│   ├── ui.py                   # PySide6 GUI, live loop, FPS badge
│   ├── safety.py               # watermark, metadata, provenance
│   ├── face_analyser.py        # detection / embedding
│   ├── model_downloader.py
│   ├── predicter.py            # NSFW filter
│   ├── globals.py, utilities.py, ...
│   └── processors/frame/
│       ├── core.py             # frame pipeline
│       ├── face_swapper.py
│       ├── face_masking.py
│       ├── face_enhancer*.py   # GFPGAN, GPEN-256/512
│       └── _onnx_enhancer.py
└── tests/                      # pytest suite (incl. test_safety.py, test_ui_fps_badge.py)
```

## Citation

```bibtex
@misc{deep_learning_el,
  author       = {<Your Name>},
  title        = {Real-Time One-Shot Face Swapping: A Responsible, Instrumented Deep-Live-Cam},
  year         = {2026},
  howpublished = {\url{https://github.com/nischal2805/deep_learning_el}},
  note         = {Derivative of Deep-Live-Cam (https://github.com/hacksider/Deep-Live-Cam), AGPL-3.0}
}
```

Please also cite or acknowledge the upstream Deep-Live-Cam project and insightface.

## Licence

GNU Affero General Public License v3.0, inherited from Deep-Live-Cam. See [LICENSE](LICENSE). Model weights carry their own terms: the insightface models (`buffalo_l`, `inswapper_128`) are for non-commercial research use only.

## Acknowledgements

- [hacksider and the Deep-Live-Cam contributors](https://github.com/hacksider/Deep-Live-Cam) for the original system.
- The [insightface](https://github.com/deepinsight/insightface) team for SCRFD, ArcFace and inswapper.
- Tencent ARC ([GFPGAN](https://github.com/TencentARC/GFPGAN)) and the GPEN authors for face restoration.
- The ONNX Runtime, OpenCV and Qt for Python projects.
