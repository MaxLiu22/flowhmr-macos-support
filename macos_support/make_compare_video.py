"""Side-by-side: input video | SMPL-H mesh driven by FlowHMR npz poses.

Renders a solid shaded body (z-ordered triangles) so the reconstructed motion
is actually readable. FlowHMR exports SMPL-H (not SMPL-X).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

SMPLH_CHAINS = [
    [0, 1, 4, 7, 10],
    [0, 2, 5, 8, 11],
    [0, 3, 6, 9, 12, 15],
    [9, 13, 16, 18, 20],
    [9, 14, 17, 19, 21],
]


def front_camera_w2c(verts: np.ndarray, joints: np.ndarray | None = None, prefer_forward=None):
    """Build an OpenCV w2c looking at the body from the front."""
    center = verts.mean(axis=0).astype(np.float32)
    up = np.array([0.0, 1.0, 0.0], np.float32)
    if joints is not None and len(joints) > 17:
        # Shoulder axis defines "right"; face direction is up × right.
        right = joints[17] - joints[16]
        right[1] = 0.0
        right = right / (np.linalg.norm(right) + 1e-8)
        forward = np.cross(up, right)
        forward = forward / (np.linalg.norm(forward) + 1e-8)
        if prefer_forward is not None and float(np.dot(forward, prefer_forward)) < 0.0:
            forward = -forward
    else:
        xy = verts - center
        cov = xy[:, [0, 2]].T @ xy[:, [0, 2]] / max(len(verts), 1)
        forward_xz = np.linalg.eigh(cov)[1][:, 0]
        forward = np.array([forward_xz[0], 0.0, forward_xz[1]], np.float32)
        forward /= np.linalg.norm(forward) + 1e-8
    extent = float(np.linalg.norm(verts.max(0) - verts.min(0)))
    # `forward` points out of the face. Sit the camera on that side so the
    # body faces the lens, matching a person looking into the input camera.
    eye = center + forward * max(2.6, extent * 1.85) + up * (0.08 * extent)
    z_axis = (center - eye).astype(np.float32)
    z_axis /= np.linalg.norm(z_axis) + 1e-8
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis) + 1e-8
    y_axis = np.cross(z_axis, x_axis)
    w2c = np.eye(4, dtype=np.float32)
    w2c[0, :3] = x_axis
    w2c[1, :3] = y_axis
    w2c[2, :3] = z_axis
    w2c[:3, 3] = -(w2c[:3, :3] @ eye)
    return w2c, eye, center


def project(xyz: np.ndarray, w2c: np.ndarray, fx, fy, cx, cy):
    homo = np.concatenate([xyz, np.ones((len(xyz), 1), np.float32)], 1)
    cam = (w2c @ homo.T).T[:, :3]
    z = np.maximum(cam[:, 2], 1e-4)
    uv = np.empty((len(xyz), 2), np.float32)
    uv[:, 0] = fx * (cam[:, 0] / z) + cx
    uv[:, 1] = fy * (cam[:, 1] / z) + cy
    return uv, cam


def fit_uv(uv_list, width, height, margin=0.08):
    all_uv = np.concatenate(uv_list, 0)
    mins, maxs = all_uv.min(0), all_uv.max(0)
    span = np.maximum(maxs - mins, 1e-3)
    scale = (1.0 - 2 * margin) * min(width / span[0], height / span[1])
    offset = np.array([width, height], np.float32) * 0.5 - scale * (mins + maxs) * 0.5
    return [scale * uv + offset for uv in uv_list]


def render_solid_mesh(verts_uv, verts_cam, faces, joints_uv, width, height):
    """Painter's-algorithm shaded mesh + skeleton overlay."""
    canvas = np.full((height, width, 3), 32, dtype=np.uint8)
    for gy in range(0, height, 48):
        cv2.line(canvas, (0, gy), (width, gy), (42, 42, 42), 1)
    for gx in range(0, width, 48):
        cv2.line(canvas, (gx, 0), (gx, height), (42, 42, 42), 1)

    v0 = verts_cam[faces[:, 0]]
    v1 = verts_cam[faces[:, 1]]
    v2 = verts_cam[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    # Two-sided lighting from camera direction (0,0,-1) and a key light.
    cam_dir = np.array([0.0, 0.0, -1.0], np.float32)
    key = np.array([0.35, -0.55, -0.75], np.float32)
    key /= np.linalg.norm(key)
    ndot = 0.65 * np.abs(normals @ cam_dir) + 0.35 * np.abs(normals @ key)
    depth = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    base = np.array([80.0, 165.0, 235.0], np.float32)  # BGR warm skin
    ambient = 0.35
    colors = np.clip(base * (ambient + (1.0 - ambient) * ndot[:, None]), 0, 255).astype(np.uint8)

    order = np.argsort(-depth)
    tris = np.round(verts_uv[faces]).astype(np.int32)
    for fi in order:
        tri = tris[fi]
        if (
            (tri[:, 0] < -2).all()
            or (tri[:, 0] > width + 2).all()
            or (tri[:, 1] < -2).all()
            or (tri[:, 1] > height + 2).all()
        ):
            continue
        cv2.fillConvexPoly(canvas, tri, tuple(int(c) for c in colors[fi]), lineType=cv2.LINE_AA)

    j2d = np.round(joints_uv).astype(np.int32)
    for chain in SMPLH_CHAINS:
        for a, b in zip(chain[:-1], chain[1:]):
            if a >= len(j2d) or b >= len(j2d):
                continue
            pa, pb = tuple(j2d[a]), tuple(j2d[b])
            cv2.line(canvas, pa, pb, (40, 230, 90), 2, cv2.LINE_AA)
    for j in range(min(22, len(j2d))):
        p = tuple(j2d[j])
        if 0 <= p[0] < width and 0 <= p[1] < height:
            cv2.circle(canvas, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
    return canvas


def encode_h264(src: Path, dst: Path, audio: Path | None = None):
    tmp = dst.with_suffix(".h264tmp.mp4")
    cmd = ["ffmpeg", "-y", "-i", str(src)]
    if audio is not None and audio.is_file():
        cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart", str(tmp),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp.replace(dst)


def main():
    parser = argparse.ArgumentParser(
        description="Side-by-side preview: input video | SMPL-H mesh from a FlowHMR npz.",
    )
    parser.add_argument("--npz", required=True, help="FlowHMR motion npz (poses/trans/betas)")
    parser.add_argument("--video", required=True, help="Left-panel source video (usually the 30fps working copy)")
    parser.add_argument("--out", required=True, help="Output compare mp4 path")
    parser.add_argument(
        "--audio",
        default=None,
        help="Optional audio source (e.g. the original input mp4); omitted = silent",
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    if sys.platform == "darwin":
        from macos_support import enable_mps_support
        enable_mps_support(verbose=False)

    from flowhmr.core.bodymodels.smpl_skeleton import SMPLMesh, SMPLSkeleton

    data = np.load(args.npz)
    poses = np.asarray(data["poses"], np.float32)
    trans = np.asarray(data["trans"], np.float32)
    betas = np.asarray(data["betas"], np.float32).reshape(1, -1)
    fps = int(np.asarray(data["mocap_framerate"])) if "mocap_framerate" in data.files else 30
    T = poses.shape[0] if args.max_frames <= 0 else min(poses.shape[0], args.max_frames)
    poses, trans = poses[:T], trans[:T]

    device = torch.device(
        args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    )
    mesh = SMPLMesh().to(device).eval()
    skeleton = SMPLSkeleton().to(device).eval()
    faces = np.asarray(mesh.faces, np.int32)
    betas_t = torch.from_numpy(betas[:, : mesh.shapedirs.shape[-1]]).to(device)

    print(f"[compare] driving SMPL-H with {args.npz} ({T} frames)")
    verts_all, joints_all = [], []
    with torch.no_grad():
        for s in range(0, T, 24):
            e = min(T, s + 24)
            batch = {
                "poses": torch.from_numpy(poses[s:e]).to(device),
                "shapes": betas_t.expand(e - s, -1),
                "trans": torch.from_numpy(trans[s:e]).to(device),
            }
            verts_all.append(mesh(batch)["vertices"].float().cpu().numpy())
            joints_all.append(skeleton(batch)["keypoints3d"].float().cpu().numpy())
    verts_all = np.concatenate(verts_all, 0)
    joints_all = np.concatenate(joints_all, 0)

    # One fixed viewing direction for the whole clip, so root turns stay
    # visible. The direction is the average chest-front, which removes the
    # constant yaw bias of locking the camera to a single turned frame.
    face_sum = np.zeros(3, np.float32)
    prev_face = None
    for i in range(T):
        _, eye_i, center_i = front_camera_w2c(verts_all[i], joints_all[i], prefer_forward=prev_face)
        face_i = eye_i - center_i
        face_i[1] = 0.0
        face_i /= np.linalg.norm(face_i) + 1e-8
        face_sum += face_i
        prev_face = face_i
    face_forward = face_sum / (np.linalg.norm(face_sum) + 1e-8)
    extent = float(np.linalg.norm(verts_all[0].max(0) - verts_all[0].min(0)))
    cam_dist = max(2.6, extent * 1.85)
    # Camera looks back along face_forward, so the chest stays toward the lens.
    up = np.array([0.0, 1.0, 0.0], np.float32)
    z_axis = -face_forward
    z_axis /= np.linalg.norm(z_axis) + 1e-8
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis) + 1e-8
    y_axis = np.cross(z_axis, x_axis)
    w2c_ref = np.eye(4, dtype=np.float32)
    w2c_ref[0, :3] = x_axis
    w2c_ref[1, :3] = y_axis
    w2c_ref[2, :3] = z_axis

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    panel_h = 960 if src_h >= src_w else 720
    panel_w = int(round(src_w * (panel_h / float(src_h))))
    out_fps = float(src_fps) / max(args.stride, 1)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    raw_out = Path(args.out).with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(
        str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (panel_w * 2, panel_h)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open writer: {raw_out}")

    fx = fy = 1.35 * panel_h
    cx, cy = panel_w / 2.0, panel_h / 2.0
    font = cv2.FONT_HERSHEY_SIMPLEX
    written = 0
    frame_idx = 0
    while frame_idx < T:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % max(args.stride, 1) != 0:
            frame_idx += 1
            continue

        left = cv2.resize(frame, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        cv2.putText(left, "Input video", (16, 40), font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        # Fixed orientation, follow the body center. Turning stays in the motion.
        center = verts_all[frame_idx].mean(0).astype(np.float32)
        eye = center + face_forward * max(cam_dist, 2.6)
        w2c_f = w2c_ref.copy()
        w2c_f[:3, 3] = -(w2c_f[:3, :3] @ eye)
        v_uv, v_cam = project(verts_all[frame_idx], w2c_f, fx, fy, cx, cy)
        j_uv, _ = project(joints_all[frame_idx], w2c_f, fx, fy, cx, cy)
        v_uv, j_uv = fit_uv([v_uv, j_uv], panel_w, panel_h, margin=0.07)
        right = render_solid_mesh(v_uv, v_cam, faces, j_uv, panel_w, panel_h)
        cv2.putText(right, "Result from FlowHMR on macOS", (16, 40), font, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            right, f"frame {frame_idx}/{T - 1}", (16, 78), font, 0.7, (200, 200, 200), 2, cv2.LINE_AA
        )

        writer.write(np.concatenate([left, right], axis=1))
        written += 1
        if written % 30 == 0:
            print(f"  wrote {written}/{T}")
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"[compare] encoding H.264 -> {args.out}")
    encode_h264(raw_out, Path(args.out), audio=Path(args.audio) if args.audio else None)
    raw_out.unlink(missing_ok=True)
    print(f"[compare] done: {written} frames -> {args.out}")


if __name__ == "__main__":
    main()
