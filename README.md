<div align="center">

# TaoMate-RefVSR

### Reference-Based Two-Step Video Super-Resolution

**Authors**<br>
[Xinyang Li](mailto:lyon.lxy@taobao.com), [Zeran Xu](mailto:xuzeran.xzr@taobao.com), Bihan Li, Qiaonan Li, Qijun Gan, Chenwei Zhang, [Meiguang Jin](mailto:meiguang.jmg@taobao.com), Junfeng Ma

**Email** · [lyon.lxy@taobao.com](mailto:lyon.lxy@taobao.com) · [xuzeran.xzr@taobao.com](mailto:xuzeran.xzr@taobao.com) · [meiguang.jmg@taobao.com](mailto:meiguang.jmg@taobao.com)

**2K in two steps.**

Built on H3-Ref2VA for reference-based video super-resolution.

[![Project Page & Demos](https://img.shields.io/badge/Project%20Page-Demos-blue)](https://taoliveaigc.github.io/TaoMate-RefVSR/)
[![Inference Code](https://img.shields.io/badge/Code-Inference-181717?logo=github&logoColor=white)](#inference)
[![arXiv: Coming soon](https://img.shields.io/badge/arXiv-Coming%20soon-red)](#paper-arxiv)
[![Model Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-yellow)](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR)

[![TaoMate-RefVSR overview](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/teaser/teaser-research-desktop.jpg)](https://taoliveaigc.github.io/TaoMate-RefVSR/)

</div>

## News

- **December 10, 2026:** Released full-clip inference code and the **TaoMate-RefVSR adapter + paired latent upsampler** on [Hugging Face](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR).
- **December 4, 2026:** Updated the effect demos and released the [interactive project page](https://taoliveaigc.github.io/TaoMate-RefVSR/).

## Overview

TaoMate-RefVSR uses optional reference images to guide two-step video super-resolution to 2K. A learned latent upsampler restores the spatial resolution, followed by a RAW generator adapter on the H3-Ref2VA backbone.

Our latent upsampler is based on **[LBH-123-AI's 3D latent upsampler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)**, adapted for TaoMate-RefVSR and released with its paired generator adapter. See [third-party notices](THIRD_PARTY_NOTICES.md) for the architectural adaptations and MIT attribution.

The public runner processes the **entire input clip in each denoising step**. It does not split generation into three-second windows, carry generated frames between windows, or truncate the input to a fixed duration. Native VAE alignment padding is removed from the final video. Longer clips require more GPU memory; there is no automatic windowed fallback.

## Demos

Visit the [interactive gallery](https://taoliveaigc.github.io/TaoMate-RefVSR/#collection) to play videos and drag the comparison divider. Each case also links to its input and restored video. The gallery includes experimental variants; it is not a byte-exact regression suite for this full-clip release.

- **[`main`](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/main):** inference code and documentation.
- **[`demo`](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/demo):** project website, images, and fonts, served by GitHub Pages.
- **[Demo videos](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/releases/tag/demo-2026-12-04):** original-quality MP4 files hosted in this repository's GitHub Releases.

## Installation

Use Linux, Python 3.10+, NVIDIA GPUs, and a CUDA-enabled PyTorch installation. Install **FFmpeg and FFprobe** and make both available on `PATH`.

```bash
git clone https://github.com/TaoLiveAIGC/TaoMate-RefVSR.git
cd TaoMate-RefVSR
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

The default launch uses one node with **8 GPUs** (`--tp 4 --ulysses 2`). `--tp` controls tensor parallelism; `--ulysses` controls sequence parallelism. The required GPU count is their product. Memory usage depends on the complete clip's duration, resolution, and reference images.

## Model Weights

| Component | Download | Local location |
| --- | --- | --- |
| H3-Ref2VA backbone, text encoder, video/audio VAEs | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | `weights/MiniMax-H3/Ref2VA/` |
| TaoMate-RefVSR adapter | [Download](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/resolve/main/adapter.safetensors) | `weights/TaoMate-RefVSR/adapter.safetensors` |
| Paired latent upsampler | [Download](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/resolve/main/upsampler.safetensors) | `weights/TaoMate-RefVSR/upsampler.safetensors` |
| Release configuration | [config.json](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/resolve/main/config.json) | `weights/TaoMate-RefVSR/config.json` |

```bash
# Obtain the base components directly from their original publisher.
hf download MiniMaxAI/MiniMax-H3 \
  --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include 'Ref2VA/*' --local-dir weights/MiniMax-H3

# Download our adapter, paired upsampler, and configuration from Hugging Face.
hf download TaoLiveAIGC/TaoMate-RefVSR \
  --include adapter.safetensors upsampler.safetensors config.json \
  --local-dir weights/TaoMate-RefVSR
```

The adapter and upsampler are released as a matched pair and retain their original FP32 tensors. Hugging Face provides the adapter as one complete file. The generator uses **RAW, not EMA**, weights with LoRA rank/alpha 128. The base model is not bundled. No training code, optimizer state, or datasets are included.

## Inference

**For better visual quality, we recommend upscaling to 2K.** Choose `--scale` based on the input resolution. For example, `--scale 2` takes a 1280 × 720 video to 2560 × 1440, or a 720 × 1280 portrait video to 1440 × 2560.

Prepare a detailed `prompt.txt` and a clear reference image using the [usage recommendations](#usage-recommendations) below.

```bash
python infer.py \
  --input /path/to/input.mp4 \
  --output /path/to/restored.mp4 \
  --model-root /path/to/weights \
  --weights /path/to/weights \
  --prompt-file /path/to/prompt.txt \
  --ref /path/to/reference.png \
  --scale 2 --tight-align
```

For reference-free inference using precomputed prompt embeddings (`/path/to/weights/prompt_embeds.pt` generated once via `python cache_prompt.py`), `--prompt` and `--prompt-file` can be omitted:

```bash
python infer.py \
  --input /path/to/input.mp4 \
  --output /path/to/restored.mp4 \
  --model-root /path/to/weights \
  --weights /path/to/weights \
  --scale 2 --steps 1 --tight-align --encoder libx264
```

`--ref` is optional and repeatable. Supply references in the same order as the `<Picture 1>`, `<Picture 2>`, … references in your prompt. Use `--prompt-file prompt.txt` for a longer UTF-8 prompt. If a matching high-resolution opening frame is available, add `--hd-reference opening_frame.png`; it is a read-only prefix, not generated-frame feedback.

| Option | Default | Meaning |
| --- | --- | --- |
| `--scale` | `2` | Spatial scale: `2`, `3`, or `4` |
| `--size` | Input size × scale | Optional final center-crop size, e.g. `1440x2560` |
| `--steps` | `2` | Full-clip Euler steps; `1` is also supported |
| `--sigma` | `0.5` | Initial noise strength |
| `--seed` | `42` | Noise seed |
| `--tp`, `--ulysses` | `1`, `1` | Single-node parallel topology (set `>1` for multi-GPU `torchrun`) |
| `--tight-align` | `False` | Align canvas to `16px`/`32px` instead of `128px` with zero pixel shift |
| `--color-fix` / `--no-color-fix` | `True` | Low-frequency color/luminance alignment with source video + VUI color tags |
| `--encoder` | `libx264` | Video encoder for single-pass MP4 export (`libx264` or `nvenc`) |
| `--dit-offload` / `--no-dit-offload` | Auto | Block-level DiT CPU offload (enabled by default when `tp * ulysses == 1`) |
| `--dit-prefetch-blocks` | `2` | Max DiT blocks to async-prefetch ahead onto GPU |
| `--vram-reserve-gb` | `3.0` | VRAM headroom in GiB for prefetch and single-GPU allocator budget |
| `--prompt-embeds` | `/path/to/weights/prompt_embeds.pt` | Precomputed prompt embeddings `.pt` file |
| `--work-dir` | System temporary directory | Location for decoded frames and intermediate media |

The video is sampled at **24 fps** over its full duration. The final output retains that duration to the nearest 24-fps frame and preserves the source audio content (AAC re-encoded). Inputs without audio remain silent. Output paths must be new files.

The input is edge-padded to the native spatial grid, encoded once, upsampled, denoised as one full sequence, decoded, and cropped back to the requested size. Codec spatial tiling and convolution tiling are memory optimizations; they do not create independently generated video windows.

## Usage Recommendations

For reference-guided restoration, we recommend **a detailed, content-specific prompt together with clear, high-quality reference images**.

- **Describe the actual video content.** Include the subject, clothing or objects, material textures, scene, lighting, motion, and details you want to recover. Keep the description consistent with the input video and references.
- **Choose clear, relevant references.** Use high-resolution images of the same person or object, with the relevant face, garment, or texture clearly visible. Avoid blurred, heavily compressed, or overexposed images.
- **Explain each reference's role.** Mention `<Picture 1>`, `<Picture 2>`, and so on in the prompt, and pass `--ref` images in that same order. State which appearance or texture each image should guide.
- **Use an HD opening frame only when it matches the video.** `--hd-reference` is for the corresponding high-resolution opening frame; use `--ref` for other appearance or detail references.

Example `prompt.txt` for a portrait clip with one matching reference image—adapt the subject, clothing, scene, and motion to your own inputs:

```text
A person with short dark hair is speaking and gently turning their head,
wearing a navy quilted jacket with a front zipper in a softly lit indoor scene.
Use <Picture 1> as the appearance reference for the person's face and hair,
and as the detail reference for the jacket's fabric, quilting, seams, and zipper.
Restore fine hair strands, natural skin texture, fabric grain, stitching,
and clean garment edges. Preserve the input video's facial expressions,
lip movements, head motion, body pose, framing, and camera movement.
Keep the original lighting, colors, and background consistent across frames.
Produce natural, temporally consistent detail without exaggerated sharpening.
```

## Single-GPU Optimizations & Benchmarks

This fork includes single-GPU (24 GB VRAM + 128 GB RAM) optimizations and serving utilities (`cache_prompt.py`, `batch_infer.py`, `serve.py`, `gradio_app.py`):

- **Prompt Embedding Cache**: Precompute fixed text embeddings (`cache_prompt.py`) to skip loading the 62 GB text encoder during reference-free runs.
- **2-Slot Ping-Pong DiT Offload & LoRA Merge**: Overlaps CPU-to-GPU block prefetching with compute and merges LoRA weights during shard loading (serial shard loading on Windows).
- **Zero-Copy Attention & Adaptive Head Grouping**: Eliminates redundant Q/K/V/O copies and accumulator buffers, and automatically splits attention heads into exact groups when sequences exceed single-group VRAM budgets (supporting up to 5s 4K output).
- **Tight Alignment & Streaming Export**: `--tight-align` cuts wasted edge-padding tokens; GPU-side `decode_and_mux` overlaps 2D-optimized ViT3D decoding (~1.56× faster) with single-pass `libx264` encoding and low-frequency color alignment (`--color-fix`).

### Before vs. After Optimization (`1344x768`, `5.04s` / `121 frames`, `2x -> 2688x1536`, RTX 4090 D 24 GB)

| Version | Steps | Total Time | Peak VRAM (Alloc / Reserved) | Peak Host RAM |
| --- | --- | --- | --- | --- |
| Baseline single-GPU port | 2 | 20m 37s | 16.26 GiB / 18.63 GiB | 78.98 GiB |
| Optimized (persistent session) | 2 | 12m 11s | 14.77 GiB / 17.08 GiB | 89.16 GiB |
| Optimized (persistent session) | 1 | 6m 50s | 14.77 GiB / 17.08 GiB | 89.16 GiB |
| Optimized (CLI cold start + color fix) | 1 | 9m 29s | 14.74 GiB / 17.03 GiB | 81.61 GiB |

### Multi-Resolution Benchmarks (Optimized, `--scale 2 --tight-align`, RTX 4090 D 24 GB)

| Input Resolution | Output Resolution | Duration (Frames) | 1-Step Time | 2-Step Time | Peak VRAM (Alloc) |
| --- | --- | --- | --- | --- | --- |
| `1024x576` | `2048x1152` | `4.00s` (96) | 2m 30s | 3m 49s | 10.12 GiB |
| `1024x576` | `2048x1152` | `10.04s` (241) | 8m 03s | 14m 20s | 15.82 GiB |
| `720x1280` | `1440x2560` | `3.92s` (94) | 4m 46s | 8m 04s | 12.68 GiB |
| `1280x720` | `2560x1440` | `12.00s` (288) | 23m 23s | 42m 18s | 17.99 GiB |
| `1920x1080` | `3840x2160` | `2.00s` (48) | 6m 08s | 10m 55s | 14.11 GiB |
| `1920x1080` | `3840x2160` | `4.71s` (113) | 21m 36s | 39m 37s | 17.41 GiB |
| `1920x1080` (`--hd-reference`) | `3840x2160` | `4.71s` (113) | 26m 42s | — | 18.70 GiB |
| `2048x1080` | `4096x2160` | `3.92s` (94) | 18m 47s | 34m 34s | 17.49 GiB |

## Tests

```bash
python -m unittest discover -s tests -v
```

CPU tests check full-clip forward counts, reference/audio immutability, prefix time alignment, and media duration/padding. They do not measure restoration quality or replace a CUDA end-to-end run.

End-to-end smoke tests passed on **8× RTX PRO 5000 72 GB** with the documented dependency versions: a 1-second clip without references and a 6-second clip with reference-image and HD-prefix conditioning, at 2× scale (256×256 output). The outputs retained 24/144 frames and audio, passed full decoding, and used exactly two full-clip forwards each. These are execution checks, not a 2K quality benchmark.

## Paper / arXiv

<a name="paper-arxiv"></a>Coming soon.

## Related Projects

[TaoMate](https://github.com/TaoLiveAIGC/TaoMate) · [TaoMate-FVSR](https://github.com/TaoLiveAIGC/TaoMate-FVSR) · [TaoMate-HD](https://github.com/TaoLiveAIGC/TaoMate-HD)

## Acknowledgements and License

We thank [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) for the Ref2VA foundation and [LBH-123-AI](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) for the MIT-licensed 3D latent upsampler on which our upsampler is based.

The H3 model and model derivatives are subject to the [MiniMax H3 Community License](third_party/MiniMax-H3-Community-License.txt), including its territorial and use terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for software licenses and attribution.

**MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.**

## Usage Notice

For academic research and demonstration purposes only. No commercial use. All brands and materials belong to their respective rights holders. If you believe any content infringes your rights, please contact us for removal.
