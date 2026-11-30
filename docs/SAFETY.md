# Safety and Misuse Mitigation

## Threat model

Real-time face swapping lowers the cost of three classes of harm:

1. **Non-consensual imagery** - placing a person's face in sexual or degrading content.
2. **Impersonation and fraud** - live swaps during video calls to defeat identity checks or deceive a victim.
3. **Misinformation** - fabricated footage of public figures presented as authentic.

No local, open-source mitigation stops a determined adversary who can edit the code. The measures below are friction and attribution aids, not enforcement.

## Existing safeguards (audit)

| Feature | Where | Behaviour |
|---|---|---|
| NSFW filter (opennsfw2) | `modules/predicter.py`, `modules/core.py`, `modules/ui.py` | Off by default (`nsfw_filter = False`, `--nsfw-filter` enables). Threshold `MAX_PROBABILITY = 0.85`. Images: `predict_image`; videos: `predict_video` samples every 100th frame; UI single-frame preview and live frames use `predict_frame`. On detection the run is aborted ("Processing ignored!"). |

Limitations:

- The classifier inspects only the **target**, never the source face or the output of the swap; it is also blind to non-sexual harms (fraud, misinformation).
- Video sampling (every 100th frame) misses short segments; classifier false negatives are routine.
- It depends on `opennsfw2` plus a Keras backend (torch, tensorflow or jax). If the import or model download fails, the import error propagated uncaught out of `check_and_ignore_nsfw` (`ui.py:418`, lazy import).
- Disabled by default, and trivially disabled by users.

## Safeguards added in this work

- **Visible watermark** (`modules/safety.py: apply_watermark`): "AI-GENERATED" label, bottom-right, applied to image outputs and to every video frame before encoding. Enabled by default; `--no-watermark` or the UI toggle (`watermark_output`) disables it. Because the in-memory video pipeline (`modules/processors/frame/core.py`) writes frames directly to the encoder, watermarked runs use the slower disk-based pipeline. Live preview watermarking is left to the UI layer, which can call `apply_watermark` per frame (cheap: ROI-only blending).
- **Container metadata**: video outputs carry `comment=Synthetic media generated with Deep-Live-Cam (face swap). Not authentic footage.` via ffmpeg (`create_video`, `restore_audio`). PNG text chunks are not written (would require re-encoding through PIL; skipped).
- **Local provenance log**: `~/.deep-live-cam/provenance.jsonl`, one JSON line per successful image/video run: UTC timestamp, SHA-256 of source and target files, output path, app name/version. Nothing is transmitted. Logging errors never abort processing.
- **NSFW fail-closed**: if the filter is enabled but the classifier cannot be imported or run, the target is refused with a status message instead of crashing or silently skipping. The default stays off: enabling it requires a heavy optional dependency and a model download, and it would change behaviour for all users.
- **First-launch consent dialog** (UI): persisted through `modules.globals.consent_acknowledged`.

Honest limits: the watermark can be cropped or inpainted; metadata is lost on re-encode or platform upload; the provenance log is local, unsigned and user-editable.

## Feasible next, not built

- **C2PA content credentials**: embed signed manifests (c2pa-python). Moderate effort; needs key management and a new dependency, and credentials are stripped by most platforms.
- **Invisible robust watermarking** (DCT/DWT frequency-domain, or learned encoders such as StegaStamp): survives re-encoding and mild crops. Moderate-to-high effort; learned models need training and weights, and robustness against adversarial removal is limited.
- **Face-consent verification**: require the source face to match a live, liveness-checked capture of the same person. Feasible with the existing face embeddings; liveness detection is the hard part and is spoofable.
- **Deepfake-detector self-check**: run a detector on outputs and refuse or flag. Low integration cost, but detectors generalise poorly to new generators and add latency.

### Invisible watermark

`modules/safety.py: apply_invisible_watermark / detect_invisible_watermark`; on by default (`invisible_watermark`), independent of the visible label; `--no-invisible-watermark` disables it. Applied before the visible label at every call site (disk path, image output, video pipe).

- **Method**: a keyed (fixed project seed) 128x128 px tile of +-1 PN cells (4x4 px each) is tiled over the frame and added to all BGR channels at +-2 levels with saturating uint8 add (cached per frame size; presence bit only, no payload).
- **Detection** (blind): luma minus Gaussian blur, fold the image onto one 128x128 tile, FFT cross-correlate with the key tile; score = peak z against the correlation map, threshold 6. The peak position gives the crop offset. CLI: `python -m modules.safety detect <image_or_video>` (video: 10 sampled frames, majority verdict).
- **Measured** (640x480 natural-ish synthetic content): PSNR 42.1 dB; embed 0.08 ms @640x480, 0.55 ms @1080p; z about 36 clean marked, unmarked frames z <= 3.8.

| Attack | Result |
|---|---|
| JPEG quality 50 | detected |
| Gaussian noise sigma 3 | detected |
| Crop with offset (37,53) | detected |
| H.264 CRF 23 (64 frames) | all detected, z about 26-27 |
| Resize / heavy scaling, rotation | NOT tested to survive; the fixed pixel period breaks, expect failure |
| Adversarial removal (blur, denoise, re-synthesis, averaging many frames) | not resistant |

Limitations: a single bit of provenance ("made by this tool"), not a per-user ID; the key is in the source, so anyone can detect or strip it; strong low-pass filtering or downscaling removes it.
