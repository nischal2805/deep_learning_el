# Training-free acceleration of Deep-Live-Cam: proposal for engineering work and a paper

Status: research proposal. No code has been changed. Every latency figure below is an **estimate** made by reading the code, model sizes and public hardware numbers. No figure was measured on the target RTX 4060 Laptop GPU (8 GB). The inswapper model was not present in the worktree, so its graph could not be inspected. Treat claims about its internal structure as **unverified** until someone opens it in Netron.

---

## 1. Baseline pipeline: what already exists

### 1.1 Live loop (`modules/ui.py`, `_ProcessingWorker.run`)

1. `_CaptureWorker` reads MJPEG frames into a queue that holds two frames and drops the oldest when full. The default capture size is 640x480 (`globals.capture_resolution`). `benchmark_pipeline.py` uses 1080p60.
2. `gpu_flip` mirrors the frame. On the default build this is a CPU flip, because the OpenCV-CUDA helpers in `modules/gpu_processing.py` are off unless `OPENCV_CUDA_PROCESSING=1`.
3. **Detection skipping:** `det_interval = max(1, round(fps*0.08))`, which is 2 at 30 fps and 5 at 60 fps. `detect_one_face_fast` / `detect_many_faces_fast` (`modules/face_analyser.py`) run SCRFD only and skip recognition and landmarks. Between detections, `cached_target_face` is reused **unchanged**: a zero-order hold on bbox and 5-point kps, with no tracking.
4. `ensure_landmarks` runs 2d106 only when mouth mask is on.
5. Swap: `face_swapper.swap_face` calls `INSwapper.get(paste_back=False)` and then `paste_swapped_face`. Alternatively, `AsyncLiveSwapper` (commit 08896a5) runs the model on a background thread and pastes the **latest stale aligned output with the current frame's affine `M`**. In effect this is a zero-order hold in aligned-face space.
6. Enhancer (optional). GFPGAN (`face_enhancer.enhance_face`) runs inference every `_ENH_INTERVAL=2` frames and in between re-pastes the cached face **with the cached affine**, which is a zero-order hold in image space. GPEN-256/512 (`_onnx_enhancer.enhance_face_onnx`) runs every frame.
7. `apply_post_processing`: optional sharpening and frame interpolation (EMA). The display path then runs `fit_image_to_size`, `cvtColor`, and `QPixmap`.

### 1.2 Optimizations already in place (do not re-propose)

| Area | Implementation |
|---|---|
| FP16 inswapper on Turing+ | `get_face_swapper` selects `inswapper_128_fp16.onnx` when torch CUDA is present |
| CUDA-graph replay + IO binding for the swapper | `_init_cuda_graph_session`, `_CudaGraphSessionAdapter`, `_cuda_graph_swap_inference` (bypassed on the async thread because of ORT CUDA error 900) |
| IO binding for enhancers | `_onnx_enhancer.run_inference` (a new binding and output allocation on every call) |
| ROI-only paste-back with a cached feathered elliptical alpha | `_fast_paste_back`, `_get_soft_alpha`. The GFPGAN `_paste_back` is also ROI-only |
| Poisson mask derived from the swap affine rather than landmarks | `_apply_poisson_blend` |
| Detection-only fast path; landmark only on demand | `face_analyser.detect_*_fast`, `ensure_landmarks`, `_needs_landmark` |
| Detection skipping, enhancer temporal caching, async swap | listed in 1.1 |
| CoreML graph surgery (Shape/Gather folding, reflect-pad, Split, scalar Gather) | `modules/onnx_optimize.py` (Apple only) |
| Det-size selection (640/320/160) | `globals.det_size`, `reset_face_analyser` |

Not present anywhere in the code: TensorRT EP, INT8/FP8 quantization, tracking between detections, motion compensation of cached results, CUDA graphs for the detector and enhancers, batched multi-face swap, GPU-resident frames, and multi-stream overlap.

### 1.3 Estimated per-frame latency, RTX 4060 Laptop (ORT 1.26 CUDA EP), single face

**ESTIMATES.** They come from model FLOPs/size, the in-code comments (for example "~10ms vs ~16ms for full get_one_face() at 1080p"), and typical ORT overheads. All of them must be replaced with measurements (Section 5).

| Stage (file:function) | 640x480 | 1080p | Notes |
|---|---|---|---|
| MJPEG decode (capture thread) | 1–2 ms | 5–8 ms | Parallel thread, but contends for the GIL |
| SCRFD det_10g @640 (`detect_one_face_fast`) | 6–9 ms | 8–11 ms | CPU resize/blob plus numpy anchor decode/NMS add about 2 ms. Amortized ÷`det_interval` |
| ArcFace w600k_r50 | 0 per frame | 0 | Source face only (once); `map_faces` path only |
| 2d106 landmarks | ~1 ms | ~1 ms | Only with mouth mask |
| Swap pre (norm_crop2, blobFromImage, `emb·emap` 512x512 GEMV) | ~0.3 ms | ~0.3 ms | The emap projection is recomputed every frame inside insightface |
| **inswapper_128 FP16 + CUDA graph** | **5–9 ms** | **5–9 ms** | Resolution-independent. ~138 M params (554 MB FP32) |
| `_fast_paste_back` | 0.3–1 ms | 1–3 ms | The torch-CUDA blend branch uploads 3 crops and downloads 1. For small crops it is likely **slower** than the cv2 SIMD branch (unmeasured) |
| Mouth mask (`create_face_mask`) | 2–4 ms | 6–12 ms | **Full-frame** `np.zeros` plus a 31x31 Gaussian blur over the whole frame |
| Poisson blend (`cv2.seamlessClone`) | 5–15 ms | 15–40 ms | CPU, with a full-frame mask allocation |
| GFPGAN (512 in) | 25–40 ms (÷2) | same | Cached every other frame |
| GPEN-512 / GPEN-256 (`enhance_face_onnx`) | 20–35 / 5–9 ms + **6–15 ms** blend | + 15–30 ms blend | Warps to the **full frame** twice and does a float32 full-frame blend |
| Display (resize, cvtColor, QPixmap) | 1–2 ms | 3–6 ms | Qt thread |

The main conclusion: in the **default swap-only** configuration, frame time is dominated by inswapper (5–9 ms) plus detection amortized at about 3–5 ms. That gives roughly 60–90 FPS of compute, so live use is camera-bound. Once **any quality feature is enabled** (enhancer, Poisson, mouth mask), CPU post-processing and the enhancer dominate at 20–60 ms per frame. The remaining headroom is therefore in (a) **not running heavy generators on every frame** and (b) **making the generators themselves cheaper**. Those two directions are the two paper ideas below.

---

## 2. Ranked candidate optimizations

Retraining column: none, calib (post-training calibration only), or distill (light distillation). Speedups are estimates relative to the stage they apply to, with the end-to-end effect in parentheses. Novelty is judged against the prior work in Section 7.

| # | Optimization | Retrain | Expected speedup | Quality risk | Effort | Novelty |
|---|---|---|---|---|---|---|
| 1 | **Flow-guided keyframe propagation in aligned-face space** for swap+enhance output, with error-triggered keyframes (Idea A) | none | Generator calls ÷2–4. **1.8–3x end-to-end** with an enhancer on | Med: disocclusion (mouth/teeth, blinks), lighting change | M (2–3 wk) | **High** for face swap (DFF-style idea, new domain and new output-space formulation) |
| 2 | **Identity-frozen, PTQ-quantized engines** (TensorRT FP16 → INT8/FP8 with explicit QDQ, identity-aware calibration, mixed precision) for inswapper and GFPGAN/GPEN (Idea B) | calib | Swap 1.3–2.5x. Enhancer 1.5–2.5x | Med: GAN PTQ is known to be fragile | M | Medium: no published PTQ study on one-shot face-swap generators was found |
| 3 | Landmark/kps tracking between detections (pyramidal LK on 5 kps plus a similarity fit), and ROI re-detection with SCRFD at 160–224 on a crop around the last bbox | none | Det cost ÷4–10. **Removes stale-kps misregistration** at `det_interval`>1 | Low | S | Low (standard tracking-by-detection) |
| 4 | Size-adaptive enhancement: skip the enhancer when the face height is ≤ ~1.2×128 px; GPEN-256 for mid sizes; GFPGAN only for large faces | none | Enhancer often fully skipped at 640x480 | Low | S | Low–Med (a good ablation inside Idea A) |
| 5 | ROI-limit the GPEN paste-back and the `create_face_mask` blur, and use uint8 SIMD blends (as GFPGAN `_paste_back` already does) | none | 6–30 ms saved at 1080p | None | XS | None (bug-level engineering) |
| 6 | Replace `seamlessClone` with a ROI Laplacian-pyramid blend or a GPU Poisson (Jacobi/FFT) solve | none | 5–30x on that stage | Low | S | Low |
| 7 | TensorRT EP (FP16) for SCRFD, ArcFace and enhancers. CUDA graphs for the detector (static `det_size`) and enhancers. Reuse one IO binding per session | none | 1.2–2x per model | None | S | None |
| 8 | GPU-resident pipeline: nvJPEG/NVDEC decode, warp/blend in CUDA (torch/CuPy), one D2H copy for display, separate CUDA streams for det and swap (overlap) | none | Removes 3–10 ms CPU at 1080p. Also helps the GIL | None | L | Low (systems) |
| 9 | Batched multi-face swap (N×3×128×128 with N latents) | none | Many-faces mode ~N× fewer launches | None | S | None |
| 10 | Cache `normalize(emb·emap)` per source | none | ~0.05 ms | None | XS | None |
| 11 | Enhancer distillation (GFPGAN → 256-px student) or a tiny SR head on the inswapper output | distill | 3–8x on the enhancer | Med | L | Low (MobileFaceSwap / KD literature) |
| 12 | DeltaCNN-style sparse delta inference on inswapper | none* | Probably small: an aligned crop has few static pixels | — | XL (custom kernels) | Rejected as a fit |

Items 3, 5, 6, 7, 9 and 10 are "do them anyway" engineering work. They should go into the paper's **strong baseline** so that reviewers cannot attribute the gains of A/B to a weak starting point.

---

## 3. Paper-worthy idea A (primary): KeySwap

### 3.1 Thesis

> *A one-shot identity-swap generator needs to be evaluated only on sparse, error-selected keyframes. Warping its output in the canonical aligned-face space by the target's own inter-frame motion reproduces per-frame swapping within ΔID-cosine ≤ 0.01 and LPIPS ≤ 0.03, while cutting generator invocations 2–4x. It also improves temporal stability (lower warping error/tLP), with no retraining.*

The specific numbers (0.01 and 0.03) are hypotheses to test, not results.

### 3.2 Method

Let `A_t = warp(I_t, M_t)` be the 128-px aligned target crop (the existing `norm_crop2`). Let `G(A, z)` be inswapper with source latent `z`, optionally followed by the enhancer `E` in its own aligned space.

1. **Keyframe k:** compute `S_k = G(A_k, z)` (and `E(S_k)`), and keep `A_k`.
2. **Non-key frame t:** estimate dense flow `F_{t←k}` between `A_t` and `A_k` **in aligned space** with DIS or Farnebäck on 128x128 grayscale. On CPU this costs well under 1 ms, against roughly 15–30 ms for full-frame flow. On Ada GPUs, NVOFA could be used for the 512-px enhancer space. Global head motion has already been removed by `M_t`, so the residual flow is small and mostly non-rigid (expression, jaw).
3. **Propagate:** `Ŝ_t = warp(S_k, F_{t←k})`. Optionally add an appearance residual that transfers low-frequency illumination change, `Ŝ_t += blur(A_t) − blur(warp(A_k, F))`. Paste with the **current** `M_t` through the existing `_fast_paste_back`.
4. **Error-triggered scheduling:** compute the masked photometric residual `r_t = ‖mask ⊙ (A_t − warp(A_k, F_{t←k}))‖₁` and a flow-confidence / forward-backward consistency term. Declare a new keyframe when `r_t > τ`, the occluded fraction is above `ρ`, `t−k ≥ K_max`, or the identity changes (existing `_is_new_target`). τ is the single knob trading speed for quality. This follows the adaptive-scheduling idea of Li et al. (CVPR 2018), adapted to a cheap, training-free proxy.
5. **Disocclusion handling:** the main failure is mouth opening (teeth/tongue appear) and blinks. Mitigations, all training-free: (a) exclude a mouth/eye ROI from `r_t` and force a keyframe when the inner-mouth area changes by more than x%, using 2d106 landmarks only when needed; (b) reuse the existing mouth-mask compositing (`apply_mouth_area`) so the target's real mouth fills disoccluded interior pixels.
6. **Compose with asynchrony:** in `AsyncLiveSwapper` mode, keyframes come from the background thread and propagation runs on the live thread. This turns the current zero-order hold (stale expression) into a **motion-compensated hold**. It is the most visible user-facing quality gain on slow hardware (CPU, Apple, older GPUs).
7. **Enhancer:** propagate `E(S_k)` in the 512-px enhancer space with the flow upsampled from 128 px. That also replaces the current GFPGAN cache, which re-pastes with a stale **affine**.

### 3.3 Why no retraining is needed

Everything runs at inference time on outputs of the frozen models. Flow comes from classical estimators or fixed hardware. Scheduling uses a hand-set threshold, with τ swept on a validation split. That is a hyperparameter sweep, not training.

### 3.4 Novelty relative to cited work

- **Deep Feature Flow** (Zhu et al., CVPR 2017, arXiv:1611.07715) warps *intermediate features* between keyframes for *recognition*. Its accuracy loss is offset by end-to-end flow training. KeySwap instead warps the *generated output* of an identity-conditioned *generator* in a canonical (aligned) coordinate frame, with no training at all. The task-specific error is identity drift, not mIoU.
- **Low-Latency Video Semantic Segmentation** (Li, Shi, Lin, CVPR 2018, arXiv:1804.00389) and **DVSNet** (arXiv:1804.00931) use learned keyframe schedulers. KeySwap uses a training-free photometric/occlusion proxy that is specific to faces.
- **DeltaCNN** (Parger et al., CVPR 2022, arXiv:2203.03996) is training-free sparse delta computation. It assumes static content, which aligned face crops violate. Its follow-up MotionDeltaCNN (arXiv:2210.09887) targets moving cameras.
- **Video face swapping:** LivingSwap (CVPR 2026, arXiv:2512.07951) uses keyframes as *conditioning for quality* and is offline/slow. StreamingSwap (arXiv:2610.26681, Oct 2026) reaches real time (20 FPS on an RTX 4090) but needs a **trained** flow-matching model and 1,000 h of data. VFace (arXiv:2602.07835) uses flow warping inside diffusion attention for *flicker reduction* and is not real-time. MobileFaceSwap (AAAI 2022, arXiv:2201.03808) gets speed from a **trained** lightweight network.
- **Temporal consistency:** KEEP (ECCV 2024, arXiv:2408.05205) propagates features for video face SR inside a trained model. Lai et al. (ECCV 2018, arXiv:1808.00449) post-process for consistency.

No work was found (searches done Nov 2026) that does **training-free, output-space, aligned-frame propagation with error-triggered keyframes for a one-shot face-swap generator on consumer GPUs**. That said, the core trick is well known in video recognition. The contribution is the formulation in canonical face space, the face-specific scheduler and disocclusion handling, and a careful speed/identity/temporal trade-off study.

---

## 4. Paper-worthy idea B (secondary): Identity-frozen quantized swap engines

### 4.1 Thesis

> *Because the source identity is fixed for a whole session, the face-swap generator can be specialized to it. Freezing the identity latent as a constant, folding the identity-injection MLPs, and calibrating INT8/FP8 per identity with an identity-aware objective gives 1.5–2.5x lower generator latency than FP16 on Ada laptop GPUs, at ΔID-cosine ≤ 0.01. Naive MSE-calibrated PTQ does not achieve this.*

These figures are hypotheses.

### 4.2 Method

1. **Specialization:** replace the `source` input (1×512) with an initializer holding `normalize(emb·emap)`, then run ORT/onnx-simplifier constant folding. If inswapper follows SimSwap's ID-injection design (unverified; ReSwapper's README says the two are "extremely similar"), the per-block style Gemms collapse to constants. The latent input then disappears, and the static-shape engine becomes CUDA-graph and TensorRT friendly.
2. **TensorRT FP16 baseline:** use the ORT TensorRT EP with an engine cache, or native TRT. This gives the honest "already optimized" baseline.
3. **Explicit-QDQ PTQ:** NVIDIA marks implicit quantization deprecated in favor of explicit QDQ through TensorRT Model Optimizer. Calibrate on about 256–1024 aligned crops of *target-like* faces. Compare objectives: (i) min-max/entropy (the standard ones); (ii) **identity-aware**, choosing per-layer scales and the FP16 fallback set to minimize `1 − cos(ArcFace(G_q), ArcFace(G_fp16))` plus LPIPS on the calibration set, found by greedy layer-sensitivity search (no weight updates).
4. Apply the same recipe to GFPGAN and GPEN, which are larger and more costly per call. Q-Diffusion (ICCV 2023, arXiv:2302.04304) shows that generator PTQ needs task-aware calibration. Andreev et al. (arXiv:2108.13996) found that GAN PTQ lags QAT. Recovering quality through identity-aware calibration is therefore the research question.
5. **Forensics side study:** does quantization change the detectability of the fakes (detector AUC on FF++-style detectors)? This is useful for the ethics section and is rarely reported.

### 4.3 Novelty and risk

Novelty is medium. No paper on PTQ of one-shot face-swap generators was found, and commercial tools claim inswapper INT8 TensorRT without methodology (unverified). The risk is that INT8 costs too much identity fidelity and FP8 (Ada supports it) is needed, which shrinks the gain. **B is strongest as a section of the KeySwap paper**: keyframe scheduling reduces how often the generator runs, and quantization reduces what each run costs, so the two speedups multiply. On its own, B is workshop material.

---

## 5. Experimental protocol

### 5.1 Data (check licenses before use; all are non-commercial or research-only)

- **FaceForensics++ original sequences** (Rössler et al., arXiv:1901.08971): 1,000 YouTube videos used as *targets*. Covered by the FF++ Terms of Use: non-commercial research/education only, access by signed agreement. The standard ID-retrieval protocol from SimSwap/FaceShifter is computed on FF++.
- **VoxCeleb2 test**: talking heads with strong expression and pose, the stress test for propagation. CC BY 4.0 according to the KAIST mirror and the license text; one catalog says CC BY-SA. **Verify on the Oxford VGG page.** Video copyright stays with the original owners.
- **CelebA-HQ / FFHQ** as *source* identities (non-commercial research licenses; FFHQ terms not re-verified here).
- **Consented in-house webcam set**: 10–20 participants with signed consent, used only for live latency and motion-to-photon tests, with speech, head turns, occlusion by hands and lighting changes.
- **Model licenses:** InsightFace says inswapper and buffalo_l are for non-commercial research and that commercial licensing goes through contact@insightface.ai. State this in the paper.

### 5.2 Metrics

- **Speed:** throughput FPS; end-to-end latency p50/p95/p99 from the capture timestamp to the frame handed to display; generator calls per second; GPU/CPU utilization; VRAM; energy (nvidia-smi power × time). Lock GPU clocks (`nvidia-smi -lgc`), keep the laptop on AC power, set the max-performance power plan, and discard 100 warmup frames.
- **Approximation error vs per-frame swapping** (the central metric for A): LPIPS and PSNR between the propagated and per-frame outputs on the face ROI. Also ΔID: the ArcFace cosine to the source, propagated vs per-frame.
- **Identity:** cosine similarity and ID retrieval top-1. Use an **independent** recognizer for evaluation (e.g., AdaFace or CosFace) in addition to ArcFace, because the swapper was conditioned on ArcFace.
- **Attribute preservation:** pose error (6DRepNet or HopeNet) and expression error (3DMM expression coefficients, e.g., Deep3DFaceRecon/EMOCA) against the target.
- **Realism:** FID and FVD on face crops (FVD optional).
- **Temporal stability:** warping error (Lai et al. 2018), and tLP and tOF (TecoGAN, arXiv:1811.09393).
- **For B:** the same metrics plus a layer-sensitivity table and detector AUC.

### 5.3 Ablations

- A: fixed K vs adaptive τ; zero-order hold (the current async and GFPGAN cache) vs global-affine-only update vs dense flow; aligned-space vs full-frame flow; with and without the appearance residual; with and without mouth-ROI forcing and mouth compositing; DIS vs Farnebäck vs NVOFA; propagating the swap only vs swap+enhancer; the effect of `det_interval` combined with kps tracking (item 3).
- B: FP16 / INT8 min-max / INT8 entropy / INT8 identity-aware / FP8; with and without identity freezing; calibration-set size (64–1024); same-identity vs cross-identity calibration.
- A×B combined, plotted as a Pareto chart (ΔID vs FPS).

### 5.4 Hardware matrix

Required: RTX 4060 Laptop 8 GB (CUDA and TensorRT). Strongly recommended: one desktop GPU (RTX 3060 or 4090), one CPU-only run (OpenVINO or CPU EP), and one Apple M-series (CoreML). A is hardware-agnostic and helps most where the generator is slow. B is NVIDIA-specific for INT8/FP8; on other platforms report FP16 only.

### 5.5 Harness: extending `benchmark_pipeline.py`

The current script is webcam-only and non-deterministic. It loads the **FP32** `models/inswapper_128.onnx` without the app's CUDA graph or FP16 selection, detects every 3rd frame, and reports only mean/min/max. Proposed extensions for when code changes are allowed:

1. `--input video.mp4` gives deterministic replay (seeded, all frames, no drops), alongside `--camera` for live latency.
2. Load models through the app's own `get_face_swapper()` / `get_face_analyser()` so the benchmark measures the real configuration (FP16, CUDA graph).
3. Per-stage timers with p50/p95/p99, written to CSV/JSON; record ORT/CUDA/driver versions, clocks and power.
4. Flags for `--det-interval`, `--track`, `--keyframe {off,fixed:K,adaptive:τ}`, `--precision {fp32,fp16,int8,fp8}`, `--ep {cuda,trt}`, and `--enhancer`.
5. `--dump-dir` writes per-frame outputs and face ROIs for offline quality metrics, together with a per-frame `is_keyframe` log. A separate `eval/` script computes the ID, LPIPS, tLP and warping-error metrics so that the timing loop stays clean.

---

## 6. Paper outline

**Title options**
1. *KeySwap: Training-Free Keyframe Propagation for Real-Time One-Shot Face Swapping*
2. *Swap Less, See More: Flow-Guided Temporal Reuse for Face-Swap Generators on Laptop GPUs*
3. *Real-Time Face Swapping on 8 GB: Keyframe Propagation and Identity-Frozen Quantization without Retraining*

**Abstract draft (~150 words)**
> One-shot face-swap generators such as inswapper run every frame, so real-time use on consumer GPUs forces a trade-off between frame rate and quality add-ons like face restoration. We observe that, once frames are mapped to a canonical aligned-face space, consecutive swap outputs differ mostly by small non-rigid motion of the target. We propose KeySwap, a training-free scheme that evaluates the generator (and restorer) only on keyframes and propagates their outputs to intermediate frames by dense flow computed in aligned space. Keyframes are scheduled by a photometric/occlusion error proxy with face-specific handling of mouth and eye disocclusion. Combined with identity-frozen, identity-aware post-training quantization, KeySwap reduces generator invocations by [X]× and end-to-end latency by [Y]× on an RTX 4060 Laptop GPU, with ΔID-cosine below [Z] and *lower* temporal flicker than per-frame swapping on FaceForensics++ and VoxCeleb2. We release a benchmark harness and discuss responsible-use safeguards.

**Sections:** 1 Introduction. 2 Related work (one-shot swapping; video swapping; keyframe/feature propagation; sparse/delta inference; generator quantization; temporal consistency). 3 Baseline system and profiling. 4 KeySwap (aligned-space propagation, scheduler, disocclusion, async integration, enhancer propagation). 5 Identity-frozen quantization. 6 Experiments (setup, main results, Pareto, ablations, hardware matrix, user-perceived latency). 7 Limitations. 8 Ethics and broader impact. Appendix: per-stage timings and the license table.

### 6.1 Execution plan (6 weeks; the 4-week variant drops B to FP16-TRT plus one INT8 point)

| Week | Work |
|---|---|
| 1 | Harness extensions (5.5); measure the real baseline on the 4060L, which replaces the §1.3 estimates; apply engineering items 3, 5, 6, 7, 10 to build the strong baseline; request FF++ access on day 1 |
| 2 | KeySwap v0: fixed-K propagation in aligned space (DIS), wired into the async and sync paths behind a flag; offline evaluation on 20 FF++ / 20 VoxCeleb2 clips |
| 3 | Adaptive scheduler, mouth/eye handling, enhancer-space propagation; τ sweep; first Pareto plot |
| 4 | Idea B: identity freezing, TRT FP16, INT8 min-max vs identity-aware; layer sensitivity |
| 5 | Full evaluation (all metrics, ablations, hardware matrix); consented live study for p95 latency |
| 6 | Writing, figures, ethics statement, artifact/harness release |

---

## 7. Honest assessment

- **Incremental (not publishable on its own):** items 3–12. TensorRT/FP16, ROI blending, CUDA graphs, and tracking-by-detection are standard engineering. They are valuable to the project and necessary as a strong baseline.
- **Publishable:** A, with B as a supporting section. A's core mechanism, keyframe propagation, comes from video recognition (2017–2018). Novelty rests on the face-swap-specific formulation and a rigorous trade-off study. Reviewers will ask "why not just run faster hardware or a smaller trained model (MobileFaceSwap / StreamingSwap)?" The answer has to be training-free, model-agnostic gains that also apply to newer swappers and restorers. **Showing it on at least two swappers** (inswapper plus SimSwap or BlendFace-based models, which are public) strengthens that claim considerably.
- **Realistic venue tier:** a CVPR/ICCV/ECCV **workshop** (efficient CV, or media-forensics/responsible-AI workshops) or **WACV** (applications track) is realistic with clean results. ACM MM or a journal (IEEE Access, *J. Real-Time Image Processing*) is a reasonable fallback. A main CVPR/ICCV paper is **unlikely** unless A shows a surprising result, such as propagation that is strictly better than per-frame swapping on identity and temporal metrics across several generators.
- **Risks:** inswapper's license (non-commercial, research use) and the difficulty of matching FF++ protocols; deepfake papers draw extra ethics scrutiny; INT8 may fail on GANs.
- **Ethics statement requirements:** CVPR/ICCV/NeurIPS-style ethics reviews will expect the following. (1) A dual-use discussion: this work lowers the hardware cost of real-time impersonation. (2) Consent for every identifiable person in the live study, and use of public datasets under their terms only. (3) No release of identity-specific engines or of fakes of real non-consenting people. (4) Safeguards: the repo's visible "AI-generated" watermark (`globals.watermark_output`, `modules/safety.py`) plus the consent gate; recommend C2PA/invisible watermarking. (5) A forensics contribution: release the generated keyframe/propagated/quantized fakes so detectors can train on them, and report detector AUC (Idea B side study). (6) Limitations across demographics: report ID-metric deltas by skin tone/gender subsets if the data supports it.

---

## 8. References

All references below were found and checked via web search in Nov 2026, unless marked otherwise.

- Zhu et al., *Deep Feature Flow for Video Recognition*, CVPR 2017, arXiv:1611.07715.
- Li, Shi, Lin, *Low-Latency Video Semantic Segmentation*, CVPR 2018, arXiv:1804.00389. Xu et al., *Dynamic Video Segmentation Network*, CVPR 2018, arXiv:1804.00931.
- Parger et al., *DeltaCNN*, CVPR 2022, arXiv:2203.03996. *MotionDeltaCNN*, arXiv:2210.09887.
- Chen et al., *SimSwap*, ACM MM 2020, arXiv:2106.06340. Groshev et al., *GHOST*, IEEE Access 10, 2022, doi:10.1109/ACCESS.2022.3196668.
- Shiohara et al., *BlendFace*, ICCV 2023, arXiv:2307.10854. *E4S*, CVPR 2023, arXiv:2211.14068 (author list not re-checked).
- Xu et al., *MobileFaceSwap*, AAAI 2022, arXiv:2201.03808.
- *LivingSwap / Preserving Source Video Realism*, CVPR 2026, arXiv:2512.07951. Luo et al., *StreamingSwap*, arXiv:2610.26681 (preprint, Oct 2026). *VFace*, arXiv:2602.07835 (venue not checked).
- Feng, Li, Loy, *KEEP*, ECCV 2024, arXiv:2408.05205.
- Lai et al., *Learning Blind Video Temporal Consistency*, ECCV 2018, arXiv:1808.00449. Chu et al., *TecoGAN*, arXiv:1811.09393 (tLP/tOF).
- Li et al., *Q-Diffusion*, ICCV 2023, arXiv:2302.04304. *Quantization of GANs for Efficient Inference*, arXiv:2108.13996 (authors not re-checked).
- Rössler et al., *FaceForensics++*, ICCV 2019, arXiv:1901.08971 (the venue comes from memory; the arXiv ID was verified).
- NVIDIA Optical Flow SDK 5.0 docs: Ada NVOFA at about 536 FPS at 1080p in a 4x4-grid indicative benchmark (vendor figure). NVIDIA TensorRT docs on deprecating implicit quantization.
- Not verified: the exact inswapper internal architecture; whether Skip-Convolutions (Habibian et al., CVPR 2021) applies, since search did not confirm its details; FFHQ license wording.
