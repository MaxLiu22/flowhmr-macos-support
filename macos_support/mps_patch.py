"""Runtime MPS compatibility patches for FlowHMR on macOS Apple Silicon.

Activating this module via ``enable_mps_support()`` adapts the CUDA-specific
and float64-specific code paths in FlowHMR and its third-party submodules
(SAM-3D-Body, VGGT-Omega, Pi4, YOLOX, Web server) to run on Apple MPS without
modifying any third-party submodule source files.
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ENABLED = False
_SAM3D_PATCHED = False
_VGGT_PATCHED = False
_PI4_PATCHED = False


def is_mps_available() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def default_device() -> str:
    """Choose the default inference device for the current platform."""
    if torch.cuda.is_available():
        return "cuda"
    if sys.platform == "darwin" and is_mps_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _move_tree(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device) for k, v in obj.items()}
    return obj


def _find_first_device(args: tuple, kwargs: dict) -> torch.device | None:
    def _scan(obj: Any) -> torch.device | None:
        if torch.is_tensor(obj):
            return obj.device
        if isinstance(obj, (list, tuple)):
            for item in obj:
                dev = _scan(item)
                if dev is not None:
                    return dev
        elif isinstance(obj, dict):
            for item in obj.values():
                dev = _scan(item)
                if dev is not None:
                    return dev
        return None

    return _scan(args) or _scan(kwargs)


class CpuPinnedModule(nn.Module):
    """Wrap a TorchScript/nn.Module so it stays on CPU even when parent.to('mps') runs.

    Needed for SAM-3D-Body's serialized ``mhr_model.pt``, whose TorchScript graph
    invokes ``.double()`` (float64), which Apple MPS does not support.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module.to("cpu")

    def _apply(self, fn, recurse=True):
        # Prevent parent `.to("mps")` from moving the wrapped CPU-only module.
        return self

    def forward(self, *args, **kwargs):
        src_device = _find_first_device(args, kwargs)
        cpu = torch.device("cpu")
        cpu_args = _move_tree(args, cpu)
        cpu_kwargs = _move_tree(kwargs, cpu)
        out = self.module(*cpu_args, **cpu_kwargs)
        if src_device is not None and src_device.type != "cpu":
            out = _move_tree(out, src_device)
        return out


# ---------------------------------------------------------------------------
# 1. FlowHMR core: type_converter.get_module_device
# ---------------------------------------------------------------------------

def _get_module_device_mps(module: nn.Module) -> torch.device:
    try:
        param = next(module.parameters())
    except StopIteration as exc:
        raise ValueError("The input module should contain parameters.") from exc
    return param.device


def _patch_type_converter() -> None:
    import flowhmr.core.framework.type_converter as tc

    tc.get_module_device = _get_module_device_mps
    mmdit_mod = sys.modules.get("flowhmr.network.hymotion_mmdit_for_v2m")
    if mmdit_mod is not None and hasattr(mmdit_mod, "get_module_device"):
        mmdit_mod.get_module_device = _get_module_device_mps


# ---------------------------------------------------------------------------
# 2. SAM GPU preprocess: float64 affine coordinate math on CPU -> MPS gather
# ---------------------------------------------------------------------------

def _patch_sam_gpu_preprocess() -> None:
    import flowhmr.utils.sam_gpu_preprocess as sgp

    orig_warp = sgp._warp_affine_rgb

    def _warp_affine_rgb_mps(image, matrices, size):
        if image.device.type != "mps":
            return orig_warp(image, matrices, size)

        out_width, out_height = size
        inverse = np.stack([cv2.invertAffineTransform(matrix) for matrix in matrices])
        # Compute OpenCV-exact float64 fixed-point coordinates on CPU (MPS lacks float64),
        # then move integer indices/weights to MPS for fast pixel gathering.
        inverse_t = torch.as_tensor(inverse, dtype=torch.float64, device="cpu")
        columns = torch.arange(out_width, dtype=torch.float64, device="cpu")
        rows = torch.arange(out_height, dtype=torch.float64, device="cpu")

        coordinates = []
        for axis in range(2):
            horizontal = torch.round(inverse_t[:, axis, 0, None] * columns * 1024)
            vertical = torch.round(
                (inverse_t[:, axis, 1, None] * rows + inverse_t[:, axis, 2, None]) * 1024
            )
            coordinates.append(
                (horizontal.long()[:, None, :] + vertical.long()[:, :, None] + 16) >> 5
            )
        source_x, source_y = coordinates
        x0 = (source_x >> 5).to(image.device)
        y0 = (source_y >> 5).to(image.device)
        fraction_x = (source_x & 31).to(image.device)
        fraction_y = (source_y & 31).to(image.device)

        source_height, source_width = image.shape[:2]
        source_pixels = image.reshape(-1, 3)
        accumulated = torch.zeros(
            (*source_x.shape, 3), dtype=torch.int32, device=image.device
        )
        for dy in (0, 1):
            y = y0 + dy
            weight_y = fraction_y if dy else 32 - fraction_y
            for dx in (0, 1):
                x = x0 + dx
                inside = (x >= 0) & (x < source_width) & (y >= 0) & (y < source_height)
                indices = y.clamp(0, source_height - 1) * source_width
                indices = indices + x.clamp(0, source_width - 1)
                weights = weight_y * (fraction_x if dx else 32 - fraction_x) * inside
                accumulated.add_(source_pixels[indices].int() * weights[..., None].int())

        crops = ((accumulated + 512) >> 10).to(torch.uint8)
        return crops.permute(0, 3, 1, 2).contiguous().float().div_(255.0)

    sgp._warp_affine_rgb = _warp_affine_rgb_mps


# ---------------------------------------------------------------------------
# 3 & 4. SAM-3D-Body: backbone dtype check, get_ray_condition, CPU-pinned MHR
# ---------------------------------------------------------------------------

def _patch_sam3d_body_modules() -> None:
    global _SAM3D_PATCHED
    if _SAM3D_PATCHED:
        return
    _SAM3D_PATCHED = True

    from sam_3d_body.models.heads.mhr_head import MHRHead
    from sam_3d_body.models.meta_arch.sam3d_body import SAM3DBody

    # 4a. Keep mhr_model.pt pinned on CPU so `.to("mps")` doesn't trigger float64 crash
    orig_mhr_init = MHRHead.__init__

    @functools.wraps(orig_mhr_init)
    def _mhr_init_mps(self, *args, **kwargs):
        orig_mhr_init(self, *args, **kwargs)
        if not torch.cuda.is_available() and not isinstance(self.mhr, CpuPinnedModule):
            self.mhr = CpuPinnedModule(self.mhr)

    MHRHead.__init__ = _mhr_init_mps

    # 4b. Replace hardcoded `.cuda()` in SAM3DBody.get_ray_condition
    def _get_ray_condition_mps(self, batch):
        B, N, _, H, W = batch["img"].shape
        device = batch["img"].device
        meshgrid_xy = (
            torch.stack(
                torch.meshgrid(
                    torch.arange(H, device=device),
                    torch.arange(W, device=device),
                    indexing="xy",
                ),
                dim=2,
            )[None, None, :, :, :]
            .repeat(B, N, 1, 1, 1)
        )  # B x N x H x W x 2
        meshgrid_xy = (
            meshgrid_xy / batch["affine_trans"][:, :, None, None, [0, 1], [0, 1]]
        )
        meshgrid_xy = (
            meshgrid_xy
            - batch["affine_trans"][:, :, None, None, [0, 1], [2, 2]]
            / batch["affine_trans"][:, :, None, None, [0, 1], [0, 1]]
        )
        meshgrid_xy = (
            meshgrid_xy - batch["cam_int"][:, None, None, None, [0, 1], [2, 2]]
        )
        meshgrid_xy = (
            meshgrid_xy / batch["cam_int"][:, None, None, None, [0, 1], [0, 1]]
        )
        return meshgrid_xy.permute(0, 1, 4, 2, 3).to(batch["img"].dtype)

    SAM3DBody.get_ray_condition = _get_ray_condition_mps


def _patch_runtime_sam_features() -> None:
    import flowhmr.utils.runtime_sam_features as rsf

    orig_convert = rsf._maybe_convert_backbone_to_fp16
    orig_build = rsf.build_sam3d_extractor

    def _maybe_convert_backbone_mps(sam_model, device: torch.device) -> None:
        dev = torch.device(device)
        if dev.type == "cuda":
            return orig_convert(sam_model, dev)
        if dev.type != "mps" or sam_model.backbone_dtype != torch.bfloat16:
            return

        # FP16 features are close in cosine to a correct SAM run but FlowHMR
        # decodes them as a static stand. FP32 matches the working extraction.
        pref = os.environ.get("FLOWHMR_MPS_SAM_DTYPE", "fp32").strip().lower()
        if pref in ("bf16", "bfloat16"):
            return
        target_dtype = torch.float32 if pref in ("fp32", "float32") else torch.float16
        print(f" [macos_support/sam3d] Converting SAM backbone from BF16 to {target_dtype} on MPS")
        for p in sam_model.backbone.parameters():
            if p.dtype == torch.bfloat16:
                p.data = p.data.to(target_dtype)
        for buf in sam_model.backbone.buffers():
            if buf.dtype == torch.bfloat16:
                buf.data = buf.data.to(target_dtype)
        sam_model.backbone_dtype = target_dtype

    @functools.wraps(orig_build)
    def _build_sam3d_extractor_mps(device: torch.device, *args, **kwargs):
        _patch_sam3d_body_modules()
        # DINOv3 is already in the torch hub cache. Don't hit GitHub on every load.
        if not getattr(torch.hub.load, "_flowhmr_local_dinov3", False):
            orig_hub_load = torch.hub.load

            def _hub_load(repo_or_dir, *hub_args, **hub_kwargs):
                if repo_or_dir == "facebookresearch/dinov3":
                    local = os.path.expanduser(
                        "~/.cache/torch/hub/facebookresearch_dinov3_main"
                    )
                    if os.path.isdir(local):
                        repo_or_dir = local
                        hub_kwargs["source"] = "local"
                        hub_kwargs["skip_validation"] = True
                return orig_hub_load(repo_or_dir, *hub_args, **hub_kwargs)

            _hub_load._flowhmr_local_dinov3 = True
            torch.hub.load = _hub_load
        return orig_build(device, *args, **kwargs)

    rsf._maybe_convert_backbone_to_fp16 = _maybe_convert_backbone_mps
    rsf.build_sam3d_extractor = _build_sam3d_extractor_mps


# ---------------------------------------------------------------------------
# 5. VGGT-Omega: device-aware autocast
# ---------------------------------------------------------------------------

def _patch_vggt_omega_class() -> None:
    global _VGGT_PATCHED
    if _VGGT_PATCHED:
        return
    _VGGT_PATCHED = True

    from vggt_omega.models.vggt_omega import VGGTOmega

    def _vggt_forward_mps(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        device_type = images.device.type
        if self.autocast and device_type == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            aggregator_context = torch.autocast(device_type="cuda", dtype=amp_dtype)
            head_context = torch.autocast(device_type="cuda", enabled=False)
        elif self.autocast and device_type == "mps":
            pref = os.environ.get("FLOWHMR_MPS_VGGT_DTYPE", "bf16").strip().lower()
            if pref in ("fp32", "float32", "none", "off"):
                aggregator_context = contextlib.nullcontext()
            elif pref in ("fp16", "float16"):
                aggregator_context = torch.autocast(device_type="mps", dtype=torch.float16)
            else:
                aggregator_context = torch.autocast(device_type="mps", dtype=torch.bfloat16)
            head_context = torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=False)
        else:
            aggregator_context = contextlib.nullcontext()
            head_context = contextlib.nullcontext()

        with aggregator_context:
            aggregated_tokens_list, patch_token_start = self.aggregator(images)

        final_tokens = aggregated_tokens_list[-1]
        if final_tokens is None:
            raise ValueError("Aggregator did not cache the final layer, which VGGTOmega needs.")

        predictions = {
            "camera_and_register_tokens": final_tokens[:, :, :patch_token_start].contiguous(),
        }
        with head_context:
            if self.camera_head is not None:
                predictions["pose_enc"] = self.camera_head(
                    aggregated_tokens_list,
                    patch_token_start=patch_token_start,
                )
            if self.dense_head is not None:
                depth, depth_conf = self.dense_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_token_start=patch_token_start,
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf
            if self.text_alignment_head is not None:
                predictions.update(
                    self.text_alignment_head(
                        aggregated_tokens_list,
                        patch_token_start=patch_token_start,
                    )
                )

        if not self.training:
            predictions["images"] = images
        return predictions

    VGGTOmega.forward = _vggt_forward_mps


def _patch_runtime_vggt_camera() -> None:
    import flowhmr.utils.runtime_vggt_camera as rvc

    orig_load = rvc._load_vggt_model

    @functools.wraps(orig_load)
    def _load_vggt_model_mps(*args, **kwargs):
        _patch_vggt_omega_class()
        return orig_load(*args, **kwargs)

    rvc._load_vggt_model = _load_vggt_model_mps


# ---------------------------------------------------------------------------
# 6. Pi4 Camera: CPU fallback for (N, 3, 3) svd/det + replicate-pad safety
# ---------------------------------------------------------------------------

def _mps_supports_replicate_pad2d() -> bool:
    if not is_mps_available():
        return True
    try:
        x = torch.zeros(1, 1, 4, 4, device="mps")
        F.pad(x, (1, 1, 1, 1), mode="replicate")
        return True
    except Exception:
        return False


def _patch_pi4_modules() -> None:
    global _PI4_PATCHED
    if _PI4_PATCHED:
        return
    _PI4_PATCHED = True

    from third_party.pi4_camera.heads.camera import CameraHead

    def _camera_head_forward_mps(self, tokens, positions):
        features = self.projects(tokens.float())
        for block in self.blocks:
            features = block(features, positions)
        features = self.linear_out(features)[:, 5:]
        for block in self.res_conv:
            features = block(features)
        features = self.more_mlps(features.mean(dim=1))
        raw_pose = self.pose(features.float())
        rotation = raw_pose[:, 3:].reshape(-1, 3, 3)

        # torch.svd and torch.det are not natively implemented on MPS; run on CPU
        # for this tiny (N, 3, 3) batch and move back to the target device.
        if tokens.device.type == "mps":
            rot_cpu = F.normalize(rotation, dim=-1).transpose(-2, -1).cpu()
            left, _, right = torch.svd(rot_cpu)
            determinant = torch.det(right @ left.transpose(-2, -1))
            rot_orth = (
                torch.cat(
                    (right[:, :, :-1], right[:, :, -1:] * determinant[:, None, None]),
                    dim=-1,
                )
                @ left.transpose(-2, -1)
            ).to(tokens.device)
        else:
            left, _, right = torch.svd(F.normalize(rotation, dim=-1).transpose(-2, -1))
            determinant = torch.det(right @ left.transpose(-2, -1))
            rot_orth = (
                torch.cat(
                    (right[:, :, :-1], right[:, :, -1:] * determinant[:, None, None]),
                    dim=-1,
                )
                @ left.transpose(-2, -1)
            )

        pose = torch.zeros(
            raw_pose.shape[0], 4, 4, device=tokens.device, dtype=torch.float32
        )
        pose[:, :3, :3] = rot_orth
        pose[:, :3, 3] = raw_pose[:, :3]
        pose[:, 3, 3] = 1
        return pose

    CameraHead.forward = _camera_head_forward_mps

    if not _mps_supports_replicate_pad2d():
        import third_party.pi4_camera.layers as pi4_layers

        def _conv2d_replicate_safe(in_ch, out_ch, k, padding=1):
            class _RepConv2d(nn.Conv2d):
                def forward(self, x):
                    if x.device.type == "mps" and self.padding_mode == "replicate":
                        p = self._reversed_padding_repeated_twice
                        # Replicate pad via edge clamping on MPS
                        pad_l, pad_r, pad_t, pad_b = p
                        if pad_t or pad_b:
                            top = x[:, :, :1, :].expand(-1, -1, pad_t, -1)
                            bot = x[:, :, -1:, :].expand(-1, -1, pad_b, -1)
                            x = torch.cat([top, x, bot], dim=2)
                        if pad_l or pad_r:
                            left = x[:, :, :, :1].expand(-1, -1, -1, pad_l)
                            right = x[:, :, :, -1:].expand(-1, -1, -1, pad_r)
                            x = torch.cat([left, x, right], dim=3)
                        return F.conv2d(
                            x, self.weight, self.bias, self.stride,
                            (0, 0), self.dilation, self.groups,
                        )
                    return super().forward(x)

            return _RepConv2d(in_ch, out_ch, k, padding=padding, padding_mode="replicate")

        orig_conv_res_init = pi4_layers.ConvResidual.__init__

        def _conv_res_init_mps(self, channels):
            nn.Module.__init__(self)
            self.layers = nn.Sequential(
                nn.GroupNorm(1, channels),
                nn.ReLU(),
                _conv2d_replicate_safe(channels, channels, 3, padding=1),
                nn.GroupNorm(channels // 32, channels),
                nn.ReLU(),
                _conv2d_replicate_safe(channels, channels, 3, padding=1),
            )

        def _upsample_block_mps(input_channels, output_channels):
            return nn.Sequential(
                _conv2d_replicate_safe(input_channels, output_channels * 4, 3, padding=1),
                nn.PixelShuffle(2),
                _conv2d_replicate_safe(output_channels, output_channels, 3, padding=1),
            )

        pi4_layers.ConvResidual.__init__ = _conv_res_init_mps
        pi4_layers.upsample_block = _upsample_block_mps


def _patch_runtime_camera_backends() -> None:
    import flowhmr.utils.runtime_camera_backends as rcb

    # Cap Pi4 global-attention frames on MPS. Global SDPA is O(N^2) across
    # frames and can request >100 GB with ~70 sampled frames of a vertical video.
    _PI4_MPS_MAX_FRAMES = int(os.environ.get("FLOWHMR_MPS_PI4_MAX_FRAMES", "24"))

    @torch.inference_mode()
    def _pi4_mps(frames, hw, device):
        from pathlib import Path
        from PIL import Image
        from safetensors import safe_open

        from flowhmr.utils.perception_options import CAMERA_WEIGHTS
        from flowhmr.utils.runtime_camera_backends import _fit_ray_intrinsics
        from third_party.pi4_camera.encoder import Encoder
        from third_party.pi4_camera.decoder import GeometryDecoder
        from third_party.pi4_camera.heads.camera import CameraHead
        from third_party.pi4_camera.heads.metric import MetricHead
        from third_party.pi4_camera.layers import ConvPyramid, feature_pyramid, patch_positions

        _patch_pi4_modules()

        checkpoint = Path(__file__).resolve().parents[1] / CAMERA_WEIGHTS["pi4"]
        with torch.device("meta"):
            point_head = torch.nn.ModuleDict({"points": ConvPyramid((512, 256, 128, 64, 32), 2)})
            model = torch.nn.ModuleDict(dict(
                encoder=Encoder(),
                geometry_decoder=GeometryDecoder(),
                camera_head=CameraHead(),
                metric_head=MetricHead(),
                point_head=point_head,
            ))
        with safe_open(str(checkpoint), framework="pt", device="cpu") as weights:
            state = {}
            for key in model.state_dict():
                if key.startswith("point_head.points.output."):
                    state[key] = weights.get_slice(key)[:2]
                else:
                    state[key] = weights.get_tensor(key)
            model.load_state_dict(state, strict=True, assign=True)
        del state
        model.eval().to(device)

        height, width = hw
        ratio = 512 / max(hw)
        size = tuple(max(16, round(n * ratio / 16) * 16) for n in (width, height))
        images = [
            np.asarray(
                Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize(
                    size, Image.Resampling.LANCZOS
                )
            )
            for f in frames
        ]
        rgb = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float().div_(255)
        rgb.sub_(rgb.new_tensor([0.485, 0.456, 0.406])[:, None, None])
        rgb.div_(rgb.new_tensor([0.229, 0.224, 0.225])[:, None, None])
        count = len(rgb)
        if device.type == "mps" and count > _PI4_MPS_MAX_FRAMES:
            raise RuntimeError(
                f"Pi4 on MPS cannot run global attention over {count} sampled frames "
                f"(limit={_PI4_MPS_MAX_FRAMES}). Increase --camera_interval "
                f"(try 30–60 for long vertical videos) or use --static_camera / "
                f"--camera vggt. Override with FLOWHMR_MPS_PI4_MAX_FRAMES."
            )

        positions = patch_positions(count, size[1] // 16, size[0] // 16, rgb.device)
        # Official code only enables autocast on CUDA; MPS needs BF16 to keep
        # the global-attention working set under unified-memory limits.
        use_amp = device.type in ("cuda", "mps")
        amp_dtype = torch.bfloat16
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            tokens = model.encoder(rgb)
            geometry, initial = model.geometry_decoder(tokens, positions, 1, count)
        del initial, tokens, rgb
        if device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

        with torch.autocast(device.type, enabled=False):
            cameras = model.camera_head(geometry.float(), positions).reshape(count, 4, 4)
            scale = model.metric_head(geometry[:, 5:].float(), positions[:, 5:], 1)
            grid = np.moveaxis(np.indices(size[::-1])[::-1], 0, -1)[4:-4:4, 4:-4:4]
            pixels = (grid + 0.5) * (np.array([width, height]) / size) - 0.5
            intrinsics = []
            for frame_tokens in geometry[:, 5:].split(1):
                pyramid = feature_pyramid(frame_tokens.float(), size[1], size[0], 5)
                rays, _ = model.point_head.points(pyramid)
                sampled = rays[0, :, 4:-4:4, 4:-4:4].permute(1, 2, 0).cpu().numpy()
                intrinsics.append(_fit_ray_intrinsics(sampled, pixels))
        cameras[:, :3, 3] *= scale.item()
        world_to_camera = torch.linalg.inv(cameras) @ cameras[0]
        return world_to_camera.cpu(), np.stack(intrinsics)

    rcb._pi4 = _pi4_mps


# ---------------------------------------------------------------------------
# 7. YOLOX NMS on MPS
# ---------------------------------------------------------------------------

def _patch_yolox_detector() -> None:
    import flowhmr.utils.runtime_video_processing as rvp

    orig_init = rvp.YOLOXHumanDetector.__init__

    @functools.wraps(orig_init)
    def _yolox_init_mps(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        orig_post = self._postprocess

        def _postprocess_mps(prediction, *p_args, **p_kwargs):
            if torch.is_tensor(prediction) and prediction.device.type == "mps":
                return orig_post(prediction.cpu(), *p_args, **p_kwargs)
            return orig_post(prediction, *p_args, **p_kwargs)

        self._postprocess = _postprocess_mps

    rvp.YOLOXHumanDetector.__init__ = _yolox_init_mps


# ---------------------------------------------------------------------------
# 8. Web server & generic torch.cuda.empty_cache redirection on macOS MPS
# ---------------------------------------------------------------------------

def _patch_cuda_empty_cache() -> None:
    if not torch.cuda.is_available() and is_mps_available():
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.cuda.empty_cache = torch.mps.empty_cache


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------

def enable_mps_support(*, force: bool = False, verbose: bool = True) -> bool:
    """Install all macOS / MPS compatibility patches.

    No-op on non-macOS systems unless ``force=True``. Safe to call multiple times.
    """
    global _ENABLED
    if _ENABLED:
        return True
    if not force and sys.platform != "darwin":
        return False

    # The previous working extraction used query-batched FP32 attention.
    # The default full-sequence SDPA mask is built for short clips (<=240)
    # and collapses a 703-frame dance to a near-static stand on MPS.
    os.environ.setdefault("FLOWHMR_ATTENTION_BACKEND", "query_batched")
    os.environ.setdefault("FLOWHMR_ATTENTION_QUERY_CHUNK_SIZE", "256")

    _patch_cuda_empty_cache()
    _patch_type_converter()
    _patch_sam_gpu_preprocess()
    _patch_runtime_sam_features()
    _patch_runtime_vggt_camera()
    _patch_runtime_camera_backends()
    _patch_yolox_detector()

    _ENABLED = True
    if verbose:
        dev = default_device()
        print(f"[macos_support] MPS compatibility layer enabled (default_device={dev})")
    return True
