# flowhmr-macos-support

**Unofficial macOS / Apple Silicon (MPS) support for [FlowHMR](https://github.com/flowhmr/flowhmr).**

This repository adapts FlowHMR so the video-to-motion (V2M) pipeline can run on macOS with PyTorch MPS, instead of requiring an NVIDIA CUDA GPU.

> Upstream project: **[FlowHMR](https://github.com/flowhmr/flowhmr)** — see the [official README](https://github.com/flowhmr/flowhmr/blob/main/README.md) for model details, training, evaluation, and the CUDA-based workflow.  
> Project page: [flowhmr.github.io](https://flowhmr.github.io/) · Paper: [arXiv:2610.03691](https://arxiv.org/abs/2610.03691)

## What this fork adds

All macOS-specific logic lives under [`macos_support/`](macos_support/):

- Runtime MPS patches for CUDA-only call sites (device selection, attention, SAM / Pi4 / YOLO helpers, and related fallbacks)
- A macOS-oriented dependency list (`macos_support/requirements-macos.txt`)
- Optional post-install helpers and a side-by-side compare-video utility

Upstream FlowHMR sources and `third_party/` submodules stay as close to stock as possible. On Darwin, the CLI (`run_v2m_demo_generation.py`) and web entrypoint (`app.py`) activate `macos_support` automatically.

For setup, assets, env vars, and run commands, see **[macos_support/README.md](macos_support/README.md)**.

## Quick start (macOS)

```bash
# From repository root
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r macos_support/requirements-macos.txt
source .venv/bin/activate

# After placing required checkpoints / body models (see macos_support/README.md):
python run_v2m_demo_generation.py path/to/video.mp4   # --device defaults to mps
# or
python app.py --port 8080
```

Outputs go to `output/<video_stem>/` (CLI) or `output/web_jobs/<job_id>/` (Web).

## Relationship to upstream

| | Official FlowHMR | This repository |
|---|---|---|
| Target platform | CUDA GPU (Linux / similar) | macOS Apple Silicon via MPS |
| Primary docs | [Official README](https://github.com/flowhmr/flowhmr/blob/main/README.md) | This file + [`macos_support/README.md`](macos_support/README.md) |
| Scope | Full project (inference, training, physics, demos) | Inference-focused macOS enablement on top of FlowHMR |

If you are not on macOS, use the [official repository](https://github.com/flowhmr/flowhmr).

## License & credit

FlowHMR and its dependencies remain under their original licenses (see [`LICENSE`](LICENSE)). This fork only adds macOS / MPS support scaffolding; credit for the core method belongs to the FlowHMR authors.
