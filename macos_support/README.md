# macOS / Apple Silicon (MPS) Support for FlowHMR

All macOS-specific adaptations live in this folder. Upstream FlowHMR sources and
`third_party/` submodules stay unmodified (except two 2-line entry hooks in
`run_v2m_demo_generation.py` and `app.py` that activate this package on Darwin).

## What is patched at runtime

When `enable_mps_support()` runs (automatic on macOS via the CLI / Web entrypoints):

| Component | Adaptation |
|---|---|
| FlowHMR MMDiT | Device detection returns the real module device (MPS); inference attention is query-batched (chunk 256) |
| SAM GPU preprocess | float64 affine math on CPU → gather on MPS |
| SAM backbone dtype | Skip CUDA capability query; keep BF16 weights in FP32 on MPS |
| SAM `mhr_model.pt` | Keep TorchScript MHR pinned on CPU (internal `.double()`) |
| SAM `get_ray_condition` | Replace hardcoded `.cuda()` with input-tensor device |
| VGGT-Omega | Device-aware autocast (`mps` + BF16 by default on this PyTorch) |
| Pi4 CameraHead | `torch.det` / SVD on CPU for `(N,3,3)` pose orthogonalization |
| YOLOX postprocess | Move NMS to CPU when detector tensors are on MPS |
| Web demo | Redirect `torch.cuda.empty_cache()` → `torch.mps.empty_cache()` |

## Environment setup (repo-local only)

```bash
# From repository root
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r macos_support/requirements-macos.txt
source .venv/bin/activate
```

Optional post-processing (builds Kimodo without touching `third_party/`):

```bash
# Requires cmake + a C++17 compiler (e.g. `brew install cmake`)
python macos_support/install_postprocess.py
```

On Apple Silicon the installer copies Kimodo to a temp dir and applies CPU-only
arm64 patches (drop x86 ISA flags, Clang `FORCE_INLINE`, sse2neon, portable
`Swizzle`). Correction itself runs on CPU — it does not use MPS/CUDA.

Three-panel compare (input | raw FlowHMR | correction v9 + foot-lock discs):

```bash
python macos_support/make_compare_video.py \
  --npz output/<stem>/flowhmr_latest.npz \
  --video output/<stem>/<stem>_30fps.mp4 \
  --out output/<stem>/compare_input_raw_corrected.mp4 \
  --corrected-npz output/<stem>/flowhmr_latest_corrected.npz
```

## Required assets inside this repository

Download everything into this repo (do not symlink external projects):

```bash
# Public
curl -fL -o assets/body_models/smpl_neutral_J_regressor.pt \
  https://raw.githubusercontent.com/zju3dv/GVHMR/main/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt
hf download Ultralytics/YOLO26 yolo26m.pt --local-dir ckpts/yolo26m
hf download fafsaf1/flowhmr-0.46B --include "flowhmr_latest/*" "config.json" --local-dir checkpoints
hf download yyfz233/Pi4 model.safetensors --local-dir ckpts/pi4

# Gated: accept the license at https://huggingface.co/facebook/sam-3d-body-dinov3
hf download facebook/sam-3d-body-dinov3 --local-dir ckpts/sam-3d-body-dinov3

# Manual: register at https://mano.is.tue.mpg.de/ and place
#   assets/body_models/smplh/neutral/model.npz
```

Optional VGGT camera backend:

```bash
# Gated: https://huggingface.co/facebook/VGGT-Omega
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --local-dir ckpts/vggt-omega
```

## Run

```bash
source .venv/bin/activate
python run_v2m_demo_generation.py assets/example/example.mp4   # --device defaults to mps
python app.py --port 8080                                      # --device defaults to mps
```

Outputs land in `output/<video_stem>/` (CLI) or `output/web_jobs/<job_id>/` (Web).

## Optional env vars

- `FLOWHMR_MPS_SAM_DTYPE` — `fp32` (default) / `fp16` / `bf16`
- `FLOWHMR_MPS_VGGT_DTYPE` — `bf16` (default on PyTorch 2.5.1 MPS) / `fp16` / `fp32`
- `PYTORCH_ENABLE_MPS_FALLBACK=1` — allow PyTorch CPU fallback for unimplemented MPS ops
