"""Three-panel preview: input | FlowHMR (raw) | Correction v9 with foot-lock discs.

Renders a solid shaded SMPL-H body. The right panel applies RGB MoCap
correction v9 (CPU / Kimodo anatomical IK) and draws ToysXYZ-style lock discs
under active foot contacts.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

SMPLH_CHAINS = [
    [0, 1, 4, 7, 10],
    [0, 2, 5, 8, 11],
    [0, 3, 6, 9, 12, 15],
    [9, 13, 16, 18, 20],
    [9, 14, 17, 19, 21],
]

# Preview chrome + studio palette (OpenCV BGR), matched to the reference layout.
ACCENT_ORANGE_BGR = (74, 107, 255)       # progress / skeleton / foot lock
PAGE_BG_BGR = (245, 240, 236)            # light lavender page
PANEL_GAP = 10
PROGRESS_H = 10
FOOTER_H = 56
MARGIN_X = 28
MARGIN_Y = 18
FOOT_LOCK_BGR = (ACCENT_ORANGE_BGR, ACCENT_ORANGE_BGR)
FOOT_LOCK_RADIUS_M = 0.14
MESH_BASE_BGR = np.array([168.0, 168.0, 172.0], np.float32)
SKELETON_BGR = ACCENT_ORANGE_BGR
JOINT_BGR = (255, 255, 255)
FLOOR_BGR = (228, 222, 218)
FLOOR_GRID_BGR = (198, 190, 186)
SKY_TOP_BGR = np.array([248.0, 244.0, 240.0], np.float32)
SKY_BOT_BGR = np.array([236.0, 230.0, 226.0], np.float32)
TEXT_DARK_BGR = (48, 48, 52)
TEXT_MUTED_BGR = (96, 96, 102)
PROGRESS_TRACK_BGR = (226, 218, 214)


def front_camera_w2c(verts: np.ndarray, joints: np.ndarray | None = None, prefer_forward=None):
    """Build an OpenCV w2c looking at the body from the front."""
    center = verts.mean(axis=0).astype(np.float32)
    up = np.array([0.0, 1.0, 0.0], np.float32)
    if joints is not None and len(joints) > 17:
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
    return [scale * uv + offset for uv in uv_list], float(scale), offset.astype(np.float32)


def studio_backdrop(width, height):
    """Soft lavender studio sky."""
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    col = SKY_TOP_BGR[None, :] * (1.0 - t) + SKY_BOT_BGR[None, :] * t
    return np.repeat(col[:, None, :], width, axis=1).astype(np.uint8)


def ground_grid_points(center_xz, floor_y, half=4.0, step=0.35):
    """World-space points for a large studio floor + grid around the body."""
    xs = np.arange(-half, half + 1e-6, step, dtype=np.float32) + center_xz[0]
    zs = np.arange(-half, half + 1e-6, step, dtype=np.float32) + center_xz[1]
    corners = np.array(
        [
            [center_xz[0] - half, floor_y, center_xz[1] - half],
            [center_xz[0] + half, floor_y, center_xz[1] - half],
            [center_xz[0] + half, floor_y, center_xz[1] + half],
            [center_xz[0] - half, floor_y, center_xz[1] + half],
        ],
        np.float32,
    )
    lines = []
    for x in xs:
        lines.append([[x, floor_y, center_xz[1] - half], [x, floor_y, center_xz[1] + half]])
    for z in zs:
        lines.append([[center_xz[0] - half, floor_y, z], [center_xz[0] + half, floor_y, z]])
    return corners, np.asarray(lines, np.float32)


def draw_ground_plane(canvas, corners_uv, lines_uv):
    """Fill a lavender studio floor (plus screen below its near edge) + grid."""
    height, width = canvas.shape[:2]
    pts = np.round(corners_uv).astype(np.int32)
    near_y = int(np.clip(pts[:, 1].min(), 0, height - 1))
    canvas[near_y:, :] = FLOOR_BGR
    cv2.fillConvexPoly(canvas, pts, FLOOR_BGR, lineType=cv2.LINE_AA)
    for seg in lines_uv:
        a, b = np.round(seg[0]).astype(int), np.round(seg[1]).astype(int)
        cv2.line(canvas, tuple(a), tuple(b), FLOOR_GRID_BGR, 1, cv2.LINE_AA)


def draw_contact_shadow(canvas, joints, floor_y, w2c, fx, fy, cx, cy, uv_scale, uv_offset):
    """Soft elliptical shadow under the body on the floor plane."""
    if len(joints) < 12:
        return
    feet = joints[[7, 8, 10, 11]]
    mid = feet.mean(0).astype(np.float32)
    mid[1] = float(floor_y) + 0.001
    # Shadow elongated opposite a key light (approx +X).
    angles = np.arange(48, dtype=np.float32) * (2.0 * math.pi / 48.0)
    rx, rz = 0.38, 0.22
    ring = np.column_stack(
        (mid[0] + rx * np.cos(angles) + 0.08, np.full(48, mid[1], np.float32), mid[2] + rz * np.sin(angles))
    )
    uv, _ = project(ring, w2c, fx, fy, cx, cy)
    uv = uv_scale * uv + uv_offset
    pts = np.round(uv).astype(np.int32)
    overlay = canvas.copy()
    cv2.fillConvexPoly(overlay, pts, (160, 150, 146), lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, dst=canvas)


def draw_mesh_and_skeleton(canvas, verts_uv, verts_cam, faces, joints_uv):
    """Painter's-algorithm grey mesh + orange skeleton overlay."""
    height, width = canvas.shape[:2]
    v0 = verts_cam[faces[:, 0]]
    v1 = verts_cam[faces[:, 1]]
    v2 = verts_cam[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    cam_dir = np.array([0.0, 0.0, -1.0], np.float32)
    key = np.array([0.35, -0.55, -0.75], np.float32)
    key /= np.linalg.norm(key)
    ndot = 0.65 * np.abs(normals @ cam_dir) + 0.35 * np.abs(normals @ key)
    depth = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    ambient = 0.42
    colors = np.clip(MESH_BASE_BGR * (ambient + (1.0 - ambient) * ndot[:, None]), 0, 255).astype(np.uint8)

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
            cv2.line(canvas, pa, pb, SKELETON_BGR, 2, cv2.LINE_AA)
    for j in range(min(22, len(j2d))):
        p = tuple(j2d[j])
        if 0 <= p[0] < width and 0 <= p[1] < height:
            cv2.circle(canvas, p, 3, JOINT_BGR, -1, cv2.LINE_AA)


def draw_foot_lock_discs(canvas, joints, active, floor_y, w2c, fx, fy, cx, cy, uv_scale, uv_offset):
    """Ground contact pad under locked feet (ToysXYZ-style disc, sole-front clipped)."""
    angles = np.arange(64, dtype=np.float32) * (2.0 * math.pi / 64.0)
    unit = np.column_stack((np.cos(angles), np.zeros(64, np.float32), np.sin(angles)))
    height = canvas.shape[0]
    for foot, locked in enumerate(active[:2]):
        if not locked:
            continue
        ankle, toe = 7 + foot, 10 + foot
        if ankle >= len(joints) or toe >= len(joints):
            continue
        # Midpoint like ToysXYZ, placed on the display floor.
        mid = 0.5 * (joints[ankle] + joints[toe])
        center = np.array([float(mid[0]), float(floor_y) + 0.002, float(mid[2])], np.float32)
        if not np.all(np.isfinite(center)):
            continue
        ring = unit * FOOT_LOCK_RADIUS_M + center
        uv, _ = project(ring, w2c, fx, fy, cx, cy)
        uv = uv_scale * uv + uv_offset
        pts = np.round(uv).astype(np.int32)
        toe_uv = (uv_scale * project(joints[toe][None, :], w2c, fx, fy, cx, cy)[0] + uv_offset)[0]
        # Keep only the sole-front / floor side so the foot is not ringed like a hoop.
        clip_y = int(np.clip(round(float(toe_uv[1]) - 2), 0, height - 1))

        layer = np.zeros_like(canvas)
        color = FOOT_LOCK_BGR[foot]
        cv2.fillConvexPoly(layer, pts, color, lineType=cv2.LINE_AA)
        cv2.polylines(layer, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
        layer[:clip_y, :] = 0
        mask = layer.any(axis=2)
        if not mask.any():
            continue
        out = canvas.copy()
        out[mask] = (0.35 * canvas[mask].astype(np.float32) + 0.65 * layer[mask].astype(np.float32)).astype(
            np.uint8
        )
        canvas[:] = out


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


def _rotate_y180(poses_aa: np.ndarray, trans: np.ndarray):
    """Apply (or undo — Y180 is involutive) the save_fbx Y-axis flip."""
    r_y180 = R.from_euler("y", 180, degrees=True)
    root = R.from_rotvec(poses_aa[:, 0, :])
    poses_aa = poses_aa.copy()
    trans = trans.copy()
    poses_aa[:, 0, :] = (r_y180 * root).as_rotvec().astype(poses_aa.dtype)
    trans[:] = r_y180.apply(trans).astype(trans.dtype)
    return poses_aa, trans


def _active_from_ranges(ranges, n_frames: int) -> np.ndarray:
    active = np.zeros((n_frames, 2), dtype=bool)
    for foot, intervals in enumerate(ranges[:2]):
        for start, end in intervals:
            s, e = int(start), int(end)
            if e > s:
                active[max(0, s) : min(n_frames, e), foot] = True
    return active


def run_correction_v9(poses_aa, trans, betas, foot_contacts, fps, body_model, smpl_mesh):
    """Undo export Y180, run PostprocessPipeline, re-apply Y180. Returns poses/trans/report."""
    from flowhmr.core.math.geometry import (
        angle_axis_to_rotation_matrix,
        rotation_matrix_to_angle_axis,
        rotation_matrix_to_rot6d,
    )
    from flowhmr.utils.runtime_v2m_postprocess_simple import PostprocessPipeline

    internal_poses, internal_trans = _rotate_y180(poses_aa, trans)
    poses_t = torch.from_numpy(internal_poses).float()
    rot6d = rotation_matrix_to_rot6d(angle_axis_to_rotation_matrix(poses_t))
    output = {
        "rot6d": rot6d.unsqueeze(0),
        "trans": torch.from_numpy(internal_trans).float().unsqueeze(0),
        "shapes": torch.from_numpy(betas.reshape(1, 1, -1)).float()[..., :16],
        "foot_contacts": torch.from_numpy(foot_contacts).float().unsqueeze(0),
    }
    pipeline = PostprocessPipeline(body_model, smpl_mesh)
    corrected = pipeline.run(output, fps=float(fps))
    report = pipeline.last_report or {}

    from flowhmr.core.math.geometry import rot6d_to_rotation_matrix

    mats = rot6d_to_rotation_matrix(corrected["rot6d"][0])
    corr_aa = rotation_matrix_to_angle_axis(mats).cpu().numpy().astype(np.float32)
    corr_trans = corrected["trans"][0].cpu().numpy().astype(np.float32)
    corr_aa, corr_trans = _rotate_y180(corr_aa, corr_trans)
    return corr_aa, corr_trans, report


def drive_mesh(mesh, skeleton, poses, trans, betas_t, device, batch_size=24):
    T = poses.shape[0]
    verts_all, joints_all = [], []
    with torch.no_grad():
        for s in range(0, T, batch_size):
            e = min(T, s + batch_size)
            batch = {
                "poses": torch.from_numpy(poses[s:e]).to(device),
                "shapes": betas_t.expand(e - s, -1),
                "trans": torch.from_numpy(trans[s:e]).to(device),
            }
            verts_all.append(mesh(batch)["vertices"].float().cpu().numpy())
            joints_all.append(skeleton(batch)["keypoints3d"].float().cpu().numpy())
    return np.concatenate(verts_all, 0), np.concatenate(joints_all, 0)


def shared_face_forward(verts_all, joints_all):
    face_sum = np.zeros(3, np.float32)
    prev_face = None
    for i in range(len(verts_all)):
        _, eye_i, center_i = front_camera_w2c(verts_all[i], joints_all[i], prefer_forward=prev_face)
        face_i = eye_i - center_i
        face_i[1] = 0.0
        face_i /= np.linalg.norm(face_i) + 1e-8
        face_sum += face_i
        prev_face = face_i
    return face_sum / (np.linalg.norm(face_sum) + 1e-8)


def build_w2c_ref(face_forward):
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
    return w2c_ref


def load_panel_intrinsics(camera_npz: Path | None, panel_w: int, panel_h: int, src_w: int, src_h: int):
    """Scale FlowHMR camera K into the preview panel, falling back to a mild default."""
    if camera_npz is not None and camera_npz.is_file():
        data = np.load(camera_npz)
        if "K" in data.files and "image_size_hw" in data.files:
            K = np.asarray(data["K"][0], np.float32)
            img_h, img_w = [int(v) for v in np.asarray(data["image_size_hw"]).reshape(2)]
            sx = panel_w / float(max(img_w, 1))
            sy = panel_h / float(max(img_h, 1))
            fx = float(K[0, 0] * sx)
            fy = float(K[1, 1] * sy)
            cx = float(K[0, 2] * sx)
            cy = float(K[1, 2] * sy)
            print(f"[compare] using camera K from {camera_npz.name} (FOV-matched to panel)")
            return fx, fy, cx, cy
    # Mild default close to a phone portrait FOV on this panel size.
    fx = fy = 1.15 * panel_h
    return fx, fy, panel_w / 2.0, panel_h / 2.0


def resolve_camera_npz(explicit: str | None, video_path: Path, npz_path: Path) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    stem = video_path.stem.replace("_30fps", "")
    candidates = [
        npz_path.parent / f"{stem}_static_camera.npz",
        npz_path.parent / f"{stem}_camera.npz",
        video_path.with_name(f"{stem}_static_camera.npz"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def render_motion_panel(
    verts,
    joints,
    faces,
    face_forward,
    w2c_ref,
    cam_dist,
    panel_w,
    panel_h,
    fx,
    fy,
    cx,
    cy,
    title,
    subtitle=None,
    foot_active=None,
    floor_y=None,
):
    center = verts.mean(0).astype(np.float32)
    if floor_y is None:
        floor_y = float(min(joints[7][1], joints[8][1], joints[10][1], joints[11][1])) - 0.01

    # Match the input clip's low phone angle: camera near the floor looking up
    # (ceiling-visible framing), not a studio top-down.
    up = np.array([0.0, 1.0, 0.0], np.float32)
    extent = float(np.linalg.norm(verts.max(0) - verts.min(0)))
    look = center.copy()
    look[1] = center[1] + 0.18 * max(1.0, extent)  # aim toward upper chest / head
    dist = max(cam_dist, 2.6)
    eye = center + face_forward * dist
    # Roughly mid-shin height — close to a phone held low in the source clip.
    eye[1] = float(floor_y) + 0.28 * max(0.8, center[1] - float(floor_y))
    z_axis = (look - eye).astype(np.float32)
    z_axis /= np.linalg.norm(z_axis) + 1e-8
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis) + 1e-8
    y_axis = np.cross(z_axis, x_axis)
    w2c_f = np.eye(4, dtype=np.float32)
    w2c_f[0, :3] = x_axis
    w2c_f[1, :3] = y_axis
    w2c_f[2, :3] = z_axis
    w2c_f[:3, 3] = -(w2c_f[:3, :3] @ eye)

    corners, lines = ground_grid_points(np.array([center[0], center[2]], np.float32), float(floor_y))
    v_uv_raw, v_cam = project(verts, w2c_f, fx, fy, cx, cy)
    j_uv_raw, _ = project(joints, w2c_f, fx, fy, cx, cy)
    c_uv_raw, _ = project(corners, w2c_f, fx, fy, cx, cy)
    fitted, uv_scale, uv_offset = fit_uv([v_uv_raw, j_uv_raw], panel_w, panel_h, margin=0.07)
    # Nudge content slightly up so feet sit lower in-frame like the input video.
    uv_offset = uv_offset + np.array([0.0, -0.02 * panel_h], np.float32)
    v_uv = uv_scale * v_uv_raw + uv_offset
    j_uv = uv_scale * j_uv_raw + uv_offset
    c_uv = uv_scale * c_uv_raw + uv_offset

    lines_uv = []
    for seg in lines:
        seg_uv, _ = project(seg, w2c_f, fx, fy, cx, cy)
        lines_uv.append(uv_scale * seg_uv + uv_offset)

    panel = studio_backdrop(panel_w, panel_h)
    draw_ground_plane(panel, c_uv, lines_uv)
    draw_contact_shadow(panel, joints, float(floor_y), w2c_f, fx, fy, cx, cy, uv_scale, uv_offset)
    # Draw pads before the mesh so feet occlude them (looks under soles, not on top).
    if foot_active is not None:
        draw_foot_lock_discs(
            panel, joints, foot_active, float(floor_y), w2c_f, fx, fy, cx, cy, uv_scale, uv_offset
        )
    draw_mesh_and_skeleton(panel, v_uv, v_cam, faces, j_uv)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, title, (16, 40), font, 0.62, TEXT_DARK_BGR, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(panel, subtitle, (16, 78), font, 0.55, TEXT_MUTED_BGR, 2, cv2.LINE_AA)
    return panel


def _format_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:02d}:{secs:05.2f}"


def compose_preview_frame(left, mid, right, frame_idx: int, total_frames: int, fps: float):
    """Page chrome: progress bar + three panels + footer."""
    panel_h, panel_w = left.shape[:2]
    content_w = panel_w * 3 + PANEL_GAP * 2
    canvas_w = content_w + MARGIN_X * 2
    canvas_h = PROGRESS_H + MARGIN_Y + panel_h + FOOTER_H + MARGIN_Y
    page = np.full((canvas_h, canvas_w, 3), PAGE_BG_BGR, dtype=np.uint8)

    # Top progress bar (full bleed).
    page[:PROGRESS_H, :] = PROGRESS_TRACK_BGR
    progress = 0.0 if total_frames <= 1 else frame_idx / float(total_frames - 1)
    fill_w = int(round(canvas_w * np.clip(progress, 0.0, 1.0)))
    if fill_w > 0:
        page[:PROGRESS_H, :fill_w] = ACCENT_ORANGE_BGR

    y0 = PROGRESS_H + MARGIN_Y
    x = MARGIN_X
    for panel in (left, mid, right):
        page[y0 : y0 + panel_h, x : x + panel_w] = panel
        x += panel_w + PANEL_GAP

    # Footer.
    footer_y = y0 + panel_h
    font = cv2.FONT_HERSHEY_SIMPLEX
    left_label = "FlowHMR unofficial macOS support"
    cur_t = _format_timestamp(frame_idx / max(fps, 1e-6))
    tot_t = _format_timestamp((total_frames - 1) / max(fps, 1e-6))
    right_label = f"{cur_t} / {tot_t}    {frame_idx} / {total_frames - 1} frames"
    text_y = footer_y + FOOTER_H // 2 + 8
    cv2.putText(page, left_label, (MARGIN_X, text_y), font, 0.55, TEXT_MUTED_BGR, 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(right_label, font, 0.55, 1)
    cv2.putText(
        page,
        right_label,
        (canvas_w - MARGIN_X - tw, text_y),
        font,
        0.55,
        TEXT_MUTED_BGR,
        1,
        cv2.LINE_AA,
    )
    return page


def main():
    parser = argparse.ArgumentParser(
        description="Three-panel preview: input | FlowHMR raw | Correction v9 + foot locks.",
    )
    parser.add_argument("--npz", required=True, help="FlowHMR motion npz (poses/trans/betas/foot_contacts)")
    parser.add_argument("--video", required=True, help="Left-panel source video (usually the 30fps working copy)")
    parser.add_argument("--out", required=True, help="Output compare mp4 path")
    parser.add_argument(
        "--audio",
        default=None,
        help="Optional audio source (e.g. the original input mp4); omitted = silent",
    )
    parser.add_argument(
        "--corrected-npz",
        default=None,
        help="Optional path to write the correction-v9 motion npz",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help="Optional FlowHMR camera npz (K/RT). Auto-detected next to --video/--npz when omitted.",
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
    if "foot_contacts" not in data.files:
        raise RuntimeError("npz is missing foot_contacts; re-run FlowHMR generation to export them")
    foot_contacts = np.asarray(data["foot_contacts"], np.float32)
    fps = int(np.asarray(data["mocap_framerate"])) if "mocap_framerate" in data.files else 30
    T = poses.shape[0] if args.max_frames <= 0 else min(poses.shape[0], args.max_frames)
    poses, trans, foot_contacts = poses[:T], trans[:T], foot_contacts[:T]

    device = torch.device(
        args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    )
    mesh = SMPLMesh().to(device).eval()
    skeleton = SMPLSkeleton().to(device).eval()
    faces = np.asarray(mesh.faces, np.int32)
    betas_t = torch.from_numpy(betas[:, : mesh.shapedirs.shape[-1]]).to(device)

    print(f"[compare] raw SMPL-H from {args.npz} ({T} frames)")
    print("[compare] running RGB MoCap correction v9 (CPU)…")
    corr_poses, corr_trans, report = run_correction_v9(
        poses, trans, betas, foot_contacts, fps, skeleton, mesh
    )
    ranges = report.get("automatic_ranges") or [[], []]
    foot_active = _active_from_ranges(ranges, T)
    floor_y = float(report.get("floor", 0.0) if report.get("floor") is not None else 0.0)
    print(
        f"[compare] correction v{report.get('version', '?')}: "
        f"{int(foot_active[:, 0].sum())} L-lock frames, {int(foot_active[:, 1].sum())} R-lock frames, "
        f"floor={floor_y:.3f}m, contacts={report.get('contacts', 0)}"
    )
    if report.get("warning"):
        print(f"[compare] warning: {report['warning']}")

    if args.corrected_npz:
        out_npz = Path(args.corrected_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: data[k] for k in data.files}
        payload["poses"] = corr_poses
        payload["trans"] = corr_trans
        payload["Rh"] = corr_poses[:, 0, :]
        payload["correction_version"] = np.asarray(report.get("version", 9))
        payload["correction_floor"] = np.asarray(floor_y, np.float32)
        np.savez(out_npz, **payload)
        print(f"[compare] wrote corrected npz -> {out_npz}")

    print("[compare] driving meshes…")
    verts_raw, joints_raw = drive_mesh(mesh, skeleton, poses, trans, betas_t, device)
    verts_corr, joints_corr = drive_mesh(mesh, skeleton, corr_poses, corr_trans, betas_t, device)

    # Display floor under every sole so the ground + lock discs never sit above feet.
    foot_ids = [7, 8, 10, 11]
    sole_min = float(
        min(joints_raw[:, foot_ids, 1].min(), joints_corr[:, foot_ids, 1].min())
    )
    floor_y = min(floor_y, sole_min - 0.02)
    print(f"[compare] display floor={floor_y:.3f}m (below soles)")

    face_forward = shared_face_forward(verts_raw, joints_raw)
    extent = float(np.linalg.norm(verts_raw[0].max(0) - verts_raw[0].min(0)))
    cam_dist = max(2.6, extent * 1.85)
    w2c_ref = build_w2c_ref(face_forward)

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
    # Probe chrome size once so the writer gets a stable frame size.
    probe = compose_preview_frame(
        np.zeros((panel_h, panel_w, 3), np.uint8),
        np.zeros((panel_h, panel_w, 3), np.uint8),
        np.zeros((panel_h, panel_w, 3), np.uint8),
        0,
        max(T, 2),
        float(out_fps),
    )
    out_h, out_w = probe.shape[:2]
    writer = cv2.VideoWriter(
        str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open writer: {raw_out}")

    camera_npz = resolve_camera_npz(args.camera, Path(args.video), Path(args.npz))
    fx, fy, cx, cy = load_panel_intrinsics(camera_npz, panel_w, panel_h, src_w, src_h)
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

        mid = render_motion_panel(
            verts_raw[frame_idx],
            joints_raw[frame_idx],
            faces,
            face_forward,
            w2c_ref,
            cam_dist,
            panel_w,
            panel_h,
            fx,
            fy,
            cx,
            cy,
            "FlowHMR (no correction)",
            floor_y=floor_y,
        )
        right = render_motion_panel(
            verts_corr[frame_idx],
            joints_corr[frame_idx],
            faces,
            face_forward,
            w2c_ref,
            cam_dist,
            panel_w,
            panel_h,
            fx,
            fy,
            cx,
            cy,
            "toyxyz Correction v9",
            subtitle=(
                f"L : {'LOCK' if foot_active[frame_idx, 0] else '-'}    "
                f"R : {'LOCK' if foot_active[frame_idx, 1] else '-'}"
            ),
            foot_active=foot_active[frame_idx],
            floor_y=floor_y,
        )

        page = compose_preview_frame(left, mid, right, frame_idx, T, float(out_fps))
        writer.write(page)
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
