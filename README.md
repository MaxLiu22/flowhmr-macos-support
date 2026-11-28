<div align="center">
<a href="https://github.com/MaxLiu22/flowhmr-macos-support"><img src="assets/FlowHMR-logo-macos-support.jpg" alt="FlowHMR — Unofficial macOS Support" width="880"></a>
</div>

# flowhmr-macos-support

**Unofficial macOS / Apple Silicon (MPS) support for [FlowHMR](https://github.com/flowhmr/flowhmr).**

This repository adapts FlowHMR so the video-to-motion (V2M) pipeline can run on macOS with PyTorch MPS, instead of requiring an NVIDIA CUDA GPU.

> Upstream project: **[FlowHMR](https://github.com/flowhmr/flowhmr)** — see the [official README](https://github.com/flowhmr/flowhmr/blob/main/README.md) for model details, training, evaluation, and the CUDA-based workflow.  
> Project page: [flowhmr.github.io](https://flowhmr.github.io/) · Paper: [arXiv:2610.03691](https://arxiv.org/abs/2610.03691)  
> When this repository was forked, the latest upstream commit was [`269e76c`](https://github.com/flowhmr/flowhmr/commit/269e76caad020bd0c02ac6f4eec82ea7a5f3f985) (`Show ModelScope logo on model badge`).

## What this fork adds

All macOS-specific logic lives under [`macos_support/`](macos_support/):

- Runtime MPS patches for CUDA-only call sites (device selection, attention, SAM / Pi4 / YOLO helpers, and related fallbacks)
- A macOS-oriented dependency list (`macos_support/requirements-macos.txt`)
- Optional post-install helpers and a side-by-side compare-video utility

Upstream FlowHMR sources and `third_party/` submodules stay as close to stock as possible. On Darwin, the CLI (`run_v2m_demo_generation.py`) and web entrypoint (`app.py`) activate `macos_support` automatically.

For setup, assets, env vars, and run commands, see **[macos_support/README.md](macos_support/README.md)**.

## Demo

https://github.com/user-attachments/assets/12efd33c-6227-4deb-a140-271639f65a94


This compare video is **not** produced by the official FlowHMR pipeline. Upstream FlowHMR exports motion artifacts such as NPZ; the left/right preview is produced by this fork’s macOS support utility ([`macos_support/make_compare_video.py`](macos_support/make_compare_video.py)) for local visual checking.

**Runtime note:** on the [Tested on](#tested-on) machine, this demo’s input is under 30 seconds long, but the full macOS / MPS path (FlowHMR pose extraction through compare-video generation) took about **30–40 minutes**. Expect similar wall time for short clips; MPS is workable, but currently much slower than a CUDA GPU setup.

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

## Tested on

Verified on a **MacBook Pro (Apple M5 Pro, 48 GB)** running **macOS 26.5** (build 25F71), using PyTorch MPS.

## Relationship to upstream

| | Official FlowHMR | This repository |
|---|---|---|
| Target platform | CUDA GPU (Linux / similar) | macOS Apple Silicon via MPS |
| Primary docs | [Official README](https://github.com/flowhmr/flowhmr/blob/main/README.md) | This file + [`macos_support/README.md`](macos_support/README.md) |
| Scope | Full project (inference, training, physics, demos) | Inference-focused macOS enablement on top of FlowHMR |
| Upstream at fork time | — | [`269e76c`](https://github.com/flowhmr/flowhmr/commit/269e76caad020bd0c02ac6f4eec82ea7a5f3f985) |

If you are not on macOS, use the [official repository](https://github.com/flowhmr/flowhmr).

## Contact / Collaboration

Questions, collaboration ideas, and commercial inquiries are welcome. If you need help with commercial software deployment, integration, or technical support—whether related to this project or similar work—feel free to reach out:

**Email:** [maxliu2022sz@gmail.com](mailto:maxliu2022sz@gmail.com)

## License & credit

This repository is released under the [MIT License](LICENSE).

Upstream [FlowHMR](https://github.com/flowhmr/flowhmr) remains under its original [Apache License 2.0](https://github.com/flowhmr/flowhmr/blob/main/LICENSE); third-party dependencies keep their own licenses. Credit for the core method belongs to the FlowHMR authors.
