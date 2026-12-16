"""Core algorithms for separating a static semi-transparent overlay from a video.

Implements blind/semi-blind alpha-compositing separation:
    C(x, y, t) = alpha(x, y) * F(x, y) + (1 - alpha(x, y)) * B(x, y, t)

Given a moving background video B(t) and a static semi-transparent overlay (F, alpha),
this module estimates both the alpha map and premultiplied foreground W = alpha * F,
then inverts the compositing equation across all video frames while saving the
extracted overlay as an RGBA PNG.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import os
import subprocess
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class VideoInfo:
    """Metadata probed from an input video file."""

    width: int
    height: int
    fps: float
    fps_str: str
    duration: float
    nb_frames: int
    has_audio: bool
    audio_codec: Optional[str] = None


@dataclass
class OverlayEstimate:
    """Estimated static overlay components and bounding region."""

    alpha: np.ndarray  # (H, W) float32 in [0, max_alpha]
    premultiplied_fg: np.ndarray  # (H, W, 3) float32 in [0, 1] (W = alpha * F)
    foreground_rgb: np.ndarray  # (H, W, 3) float32 in [0, 1] (F)
    support_mask: np.ndarray  # (H, W) bool where overlay is active
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1) inclusive-exclusive


def _parse_fps(rate_str: Optional[str]) -> Optional[float]:
    if not rate_str or rate_str in {"0/0", "0/1", "N/A"}:
        return None
    try:
        if "/" in rate_str:
            num_s, den_s = rate_str.split("/", 1)
            num, den = float(num_s), float(den_s)
            if den <= 0 or num <= 0:
                return None
            val = num / den
        else:
            val = float(rate_str)
        if not math.isfinite(val) or val <= 0 or val > 1000.0:
            return None
        return val
    except ValueError:
        return None


def _extract_rotation(video_stream: dict) -> int:
    for sd in video_stream.get("side_data_list", []):
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"])))
            except (TypeError, ValueError):
                pass
    rot_tag = video_stream.get("tags", {}).get("rotate")
    if rot_tag is not None:
        try:
            return int(round(float(rot_tag)))
        except (TypeError, ValueError):
            pass
    return 0


def probe_video(video_path: str) -> VideoInfo:
    """Inspect video dimensions, frame rate, frame count, and audio presence via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        video_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    video_stream = None
    has_audio = False
    audio_codec = None
    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type")
        is_attached_pic = stream.get("disposition", {}).get("attached_pic") == 1
        if codec_type == "video" and not is_attached_pic and video_stream is None:
            video_stream = stream
        elif codec_type == "audio" and not has_audio:
            has_audio = True
            audio_codec = stream.get("codec_name")

    if video_stream is None:
        raise ValueError(
            f"No se encontró pista de video válida en '{video_path}' "
            "(¿es un archivo de solo audio como .m4a/.mp3?)."
        )

    width = int(video_stream["width"])
    height = int(video_stream["height"])
    rotation = _extract_rotation(video_stream)
    if abs(rotation) % 180 == 90:
        width, height = height, width

    avg_rate_str = video_stream.get("avg_frame_rate")
    r_rate_str = video_stream.get("r_frame_rate")
    avg_fps = _parse_fps(avg_rate_str)
    r_fps = _parse_fps(r_rate_str)

    if avg_fps is not None:
        fps = avg_fps
        fps_str = str(avg_rate_str)
    elif r_fps is not None:
        fps = r_fps
        fps_str = str(r_rate_str)
    else:
        fps = 30.0
        fps_str = "30/1"

    duration = float(
        video_stream.get("duration")
        or data.get("format", {}).get("duration")
        or 0.0
    )

    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit() and int(nb_frames_raw) > 0:
        nb_frames = int(nb_frames_raw)
    elif duration > 0:
        nb_frames = max(1, int(round(duration * fps)))
    else:
        # Fallback for containers like .mkv/.ts/.webm without nb_frames/duration headers
        pkt_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            video_path,
        ]
        pkt_res = subprocess.run(pkt_cmd, capture_output=True, text=True)
        pkt_txt = pkt_res.stdout.strip()
        nb_frames = int(pkt_txt) if pkt_txt.isdigit() else 0

    return VideoInfo(
        width=width,
        height=height,
        fps=fps,
        fps_str=fps_str,
        duration=duration,
        nb_frames=nb_frames,
        has_audio=has_audio,
        audio_codec=audio_codec,
    )


def sample_frames(
    video_path: str,
    info: VideoInfo,
    num_samples: int = 120,
) -> np.ndarray:
    """Sample evenly spaced frames from the video as uint8 array (N, H, W, 3)."""
    frame_bytes = info.width * info.height * 3

    cmd = ["ffmpeg", "-v", "error", "-i", video_path]
    if info.nb_frames > num_samples and num_samples > 0:
        step = max(1, info.nb_frames // num_samples)
        cmd += ["-vf", f"select=not(mod(n\\,{step}))", "-fps_mode", "vfr"]
    if num_samples > 0:
        cmd += ["-frames:v", str(num_samples)]

    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]

    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = proc.stdout
    n_read = len(raw) // frame_bytes
    if n_read < 2:
        raise ValueError(
            "El video tiene muy pocos fotogramas para estimar la superposición "
            f"(se leyeron {n_read})."
        )

    raw = raw[: n_read * frame_bytes]
    frames = np.frombuffer(raw, dtype=np.uint8).reshape((n_read, info.height, info.width, 3))
    return frames.copy()


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel


def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur for (H, W) or (H, W, C) float32 arrays."""
    if sigma <= 0.1:
        return arr.astype(np.float32, copy=True)

    kernel = _gaussian_kernel_1d(sigma)
    r = len(kernel) // 2
    out = arr.astype(np.float32, copy=False)

    # Vertical pass
    h = out.shape[0]
    pad_spec = [(r, r), (0, 0)] + ([(0, 0)] if out.ndim == 3 else [])
    padded = np.pad(out, pad_spec, mode="edge")
    acc_v = np.zeros_like(out, dtype=np.float32)
    for i, w in enumerate(kernel):
        acc_v += float(w) * padded[i : i + h]

    # Horizontal pass
    w_len = out.shape[1]
    pad_spec_h = [(0, 0), (r, r)] + ([(0, 0)] if out.ndim == 3 else [])
    padded_h = np.pad(acc_v, pad_spec_h, mode="edge")
    acc_h = np.zeros_like(out, dtype=np.float32)
    for i, w in enumerate(kernel):
        acc_h += float(w) * padded_h[:, i : i + w_len]

    return acc_h


def _sliding_extreme_2d(mask: np.ndarray, radius: int, mode: str) -> np.ndarray:
    """Separable morphological dilation (max) or erosion (min) with square structuring element."""
    if radius <= 0:
        return mask.copy()
    k = 2 * radius + 1
    pad_val = False if mode == "max" else True
    h, w = mask.shape

    padded_v = np.pad(mask, ((radius, radius), (0, 0)), constant_values=pad_val)
    temp = padded_v[0:h].copy()
    for i in range(1, k):
        if mode == "max":
            temp |= padded_v[i : i + h]
        else:
            temp &= padded_v[i : i + h]

    padded_h = np.pad(temp, ((0, 0), (radius, radius)), constant_values=pad_val)
    out = padded_h[:, 0:w].copy()
    for i in range(1, k):
        if mode == "max":
            out |= padded_h[:, i : i + w]
        else:
            out &= padded_h[:, i : i + w]
    return out


def binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    return _sliding_extreme_2d(mask.astype(bool), radius, "max")


def binary_erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return _sliding_extreme_2d(mask.astype(bool), radius, "min")


def binary_close(mask: np.ndarray, radius: int) -> np.ndarray:
    return binary_erode(binary_dilate(mask, radius), radius)


def binary_open(mask: np.ndarray, radius: int) -> np.ndarray:
    return binary_dilate(binary_erode(mask, radius), radius)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes inside boolean foreground mask via border flood-fill."""
    h, w = mask.shape
    if h == 0 or w == 0 or not np.any(mask):
        return mask.copy()

    bg = ~mask
    outside = np.zeros((h, w), dtype=bool)
    queue: deque[Tuple[int, int]] = deque()

    for x in range(w):
        if bg[0, x] and not outside[0, x]:
            outside[0, x] = True
            queue.append((0, x))
        if bg[h - 1, x] and not outside[h - 1, x]:
            outside[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(h):
        if bg[y, 0] and not outside[y, 0]:
            outside[y, 0] = True
            queue.append((y, 0))
        if bg[y, w - 1] and not outside[y, w - 1]:
            outside[y, w - 1] = True
            queue.append((y, w - 1))

    while queue:
        cy, cx = queue.popleft()
        if cy > 0 and bg[cy - 1, cx] and not outside[cy - 1, cx]:
            outside[cy - 1, cx] = True
            queue.append((cy - 1, cx))
        if cy + 1 < h and bg[cy + 1, cx] and not outside[cy + 1, cx]:
            outside[cy + 1, cx] = True
            queue.append((cy + 1, cx))
        if cx > 0 and bg[cy, cx - 1] and not outside[cy, cx - 1]:
            outside[cy, cx - 1] = True
            queue.append((cy, cx - 1))
        if cx + 1 < w and bg[cy, cx + 1] and not outside[cy, cx + 1]:
            outside[cy, cx + 1] = True
            queue.append((cy, cx + 1))

    return ~outside


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove 4-connected foreground islands smaller than min_area pixels."""
    if min_area <= 1 or not np.any(mask):
        return mask.copy()

    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    out = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(mask)

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        queue = deque([(sy, sx)])
        visited[sy, sx] = True
        component = []
        while queue:
            cy, cx = queue.popleft()
            component.append((cy, cx))
            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                queue.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                queue.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                queue.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                queue.append((cy, cx + 1))

        if len(component) >= min_area:
            for cy, cx in component:
                out[cy, cx] = True

    return out


def harmonic_inpaint(
    values: np.ndarray,
    mask: np.ndarray,
    levels: int = 4,
    iters_per_level: int = 120,
) -> np.ndarray:
    """Smoothly interpolate known values (~mask) into unknown region (mask) via multigrid Laplace."""
    if not np.any(mask):
        return values.astype(np.float32, copy=True)

    known = ~mask
    if not np.any(known):
        fill_val = np.median(values, axis=(0, 1)) if values.ndim == 3 else float(np.median(values))
        return np.broadcast_to(np.asarray(fill_val, dtype=np.float32), values.shape).copy()

    def _solve_recursive(val: np.ndarray, unk: np.ndarray, depth: int) -> np.ndarray:
        h, w = unk.shape
        if not np.any(unk):
            return val.astype(np.float32, copy=True)

        kn = ~unk
        if depth > 0 and min(h, w) >= 16:
            # Downsample by 2x using valid-pixel averaging where available
            h2, w2 = h // 2, w // 2
            v_trim = val[: 2 * h2, : 2 * w2]
            k_trim = kn[: 2 * h2, : 2 * w2].astype(np.float32)
            if val.ndim == 3:
                k_trim_exp = k_trim[..., None]
                v_sum = (
                    v_trim[0::2, 0::2] * k_trim_exp[0::2, 0::2]
                    + v_trim[1::2, 0::2] * k_trim_exp[1::2, 0::2]
                    + v_trim[0::2, 1::2] * k_trim_exp[0::2, 1::2]
                    + v_trim[1::2, 1::2] * k_trim_exp[1::2, 1::2]
                )
                k_sum = (
                    k_trim_exp[0::2, 0::2]
                    + k_trim_exp[1::2, 0::2]
                    + k_trim_exp[0::2, 1::2]
                    + k_trim_exp[1::2, 1::2]
                )
            else:
                v_sum = (
                    v_trim[0::2, 0::2] * k_trim[0::2, 0::2]
                    + v_trim[1::2, 0::2] * k_trim[1::2, 0::2]
                    + v_trim[0::2, 1::2] * k_trim[0::2, 1::2]
                    + v_trim[1::2, 1::2] * k_trim[1::2, 1::2]
                )
                k_sum = (
                    k_trim[0::2, 0::2]
                    + k_trim[1::2, 0::2]
                    + k_trim[0::2, 1::2]
                    + k_trim[1::2, 1::2]
                )
            unk_coarse = (k_sum[..., 0] if val.ndim == 3 else k_sum) < 0.5
            v_coarse = np.where(
                k_sum > 0,
                v_sum / np.maximum(k_sum, 1.0),
                v_trim[0::2, 0::2],
            )
            solved_coarse = _solve_recursive(v_coarse, unk_coarse, depth - 1)

            # Bilinear-ish upsample via repeat + 1 smoothing step
            up = np.repeat(np.repeat(solved_coarse, 2, axis=0), 2, axis=1)
            cur = val.astype(np.float32, copy=True)
            cur[: 2 * h2, : 2 * w2][unk[: 2 * h2, : 2 * w2]] = up[unk[: 2 * h2, : 2 * w2]]
            if h > 2 * h2:
                cur[-1, unk[-1]] = cur[-2, unk[-1]]
            if w > 2 * w2:
                cur[unk[:, -1], -1] = cur[unk[:, -1], -2]
        else:
            cur = val.astype(np.float32, copy=True)
            fill = np.mean(val[kn], axis=0) if np.any(kn) else 0.0
            cur[unk] = fill

        # Jacobi relaxation with edge padding
        pad_spec = [(1, 1), (1, 1)] + ([(0, 0)] if cur.ndim == 3 else [])
        n_iters = iters_per_level if depth == 0 else max(40, iters_per_level // 2)
        for _ in range(n_iters):
            p = np.pad(cur, pad_spec, mode="edge")
            avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
            cur[unk] = avg[unk]
        return cur

    return _solve_recursive(values.astype(np.float32, copy=False), mask.astype(bool), levels)


def joint_bilateral_filter(
    src: np.ndarray,
    guide: np.ndarray,
    radius: int = 4,
    sigma_s: float = 3.0,
    sigma_r: float = 0.04,
) -> np.ndarray:
    """Edge-preserving filter smoothing `src` (H, W) guided by `guide` (H, W, 3)."""
    h, w = src.shape
    pad_s = np.pad(src.astype(np.float32), radius, mode="edge")
    pad_g = np.pad(guide.astype(np.float32), ((radius, radius), (radius, radius), (0, 0)), mode="edge")

    num = np.zeros((h, w), dtype=np.float32)
    den = np.zeros((h, w), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s)
    inv_2r2 = 1.0 / (2.0 * sigma_r * sigma_r)

    g_center = guide.astype(np.float32)
    for dy in range(-radius, radius + 1):
        y0 = radius + dy
        for dx in range(-radius, radius + 1):
            x0 = radius + dx
            spatial_w = math.exp(-(dx * dx + dy * dy) * inv_2s2)
            g_nbr = pad_g[y0 : y0 + h, x0 : x0 + w]
            diff = g_nbr - g_center
            range_dist2 = np.sum(diff * diff, axis=2) / 3.0
            weight = spatial_w * np.exp(-range_dist2 * inv_2r2)
            num += weight * pad_s[y0 : y0 + h, x0 : x0 + w]
            den += weight

    return num / np.maximum(den, 1e-8)


def _compute_temporal_stats(
    frames: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute temporal mean, temporal std (RMS), median, static grad magnitude, and signed med gradients."""
    f = frames.astype(np.float32) / 255.0
    mu = np.mean(f, axis=0)
    # RMS std across R, G, B channels
    var_rgb = np.var(f, axis=0)
    sigma = np.sqrt(np.mean(var_rgb, axis=2))

    # Subsample up to 45 frames for median & median-gradient to keep RAM/CPU fast
    step = max(1, len(f) // 45)
    f_sub = f[::step]
    med = np.median(f_sub, axis=0)

    gx = np.diff(f_sub, axis=2, prepend=f_sub[:, :, :1, :])
    gy = np.diff(f_sub, axis=1, prepend=f_sub[:, :1, :, :])
    med_gx = np.median(gx, axis=0)
    med_gy = np.median(gy, axis=0)
    static_grad = np.sqrt(np.mean(med_gx * med_gx + med_gy * med_gy, axis=2))

    return mu, sigma, med, static_grad, med_gx, med_gy


def _poisson_neumann_2d(gx_bwd: np.ndarray, gy_bwd: np.ndarray) -> np.ndarray:
    """Solve 2D Poisson equation with Neumann boundary conditions via mirrored FFT.

    Args:
        gx_bwd: Backward x-difference (H, W, C) where gx_bwd[:, x] = u[:, x] - u[:, x - 1].
        gy_bwd: Backward y-difference (H, W, C) where gy_bwd[y, :] = u[y, :] - u[y - 1, :].
    Returns:
        Zero-mean reconstructed field u (H, W, C) float32.
    """
    h, w, c = gx_bwd.shape
    # Convert backward diffs (gx_bwd[:, 1:] = u[:, 1:] - u[:, :-1]) to forward diffs
    gx = gx_bwd[:, 1:, :]  # (H, W - 1, C)
    gy = gy_bwd[1:, :, :]  # (H - 1, W, C)

    div = np.zeros((h, w, c), dtype=np.float32)
    div[:, :-1, :] += gx
    div[:, 1:, :] -= gx
    div[:-1, :, :] += gy
    div[1:, :, :] -= gy

    # Symmetric mirror (2H x 2W) turns DCT-II Neumann problem into periodic FFT
    mir_y = np.concatenate([div, div[::-1, :, :]], axis=0)
    mir = np.concatenate([mir_y, mir_y[:, ::-1, :]], axis=1)  # (2H, 2W, C)

    ky = np.fft.fftfreq(2 * h)[:, None]
    kx = np.fft.rfftfreq(2 * w)[None, :]
    denom = (2.0 * np.cos(2.0 * math.pi * ky) + 2.0 * np.cos(2.0 * math.pi * kx) - 4.0).astype(
        np.float64
    )
    denom[0, 0] = 1.0

    out = np.zeros((h, w, c), dtype=np.float32)
    for ch in range(c):
        spec = np.fft.rfft2(mir[:, :, ch].astype(np.float64))
        spec /= denom
        spec[0, 0] = 0.0
        rec = np.fft.irfft2(spec, s=(2 * h, 2 * w))[:h, :w]
        out[:, :, ch] = rec.astype(np.float32)

    return out


def _coarse_local_max(arr: np.ndarray, block: int = 16, dilate_steps: int = 6) -> np.ndarray:
    """Estimate smooth local upper envelope of a 2D map via coarse max-pooling & dilation."""
    h, w = arr.shape
    gh = max(1, math.ceil(h / block))
    gw = max(1, math.ceil(w / block))
    pad_h = gh * block - h
    pad_w = gw * block - w
    padded = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge")
    grid = padded.reshape(gh, block, gw, block).max(axis=(1, 3))

    for _ in range(dilate_steps):
        p = np.pad(grid, 1, mode="edge")
        grid = np.maximum.reduce(
            [
                p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
                p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
                p[2:, :-2], p[2:, 1:-1], p[2:, 2:],
            ]
        )

    up = np.repeat(np.repeat(grid, block, axis=0), block, axis=1)[:h, :w]
    return gaussian_blur(up, sigma=float(block))


def detect_overlay_mask(
    mu: np.ndarray,
    sigma: np.ndarray,
    static_grad: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Detect pixels belonging to a static semi-transparent overlay."""
    h, w = sigma.shape

    active_pixels = sigma[sigma > 0.012]
    if active_pixels.size == 0:
        raise ValueError(
            "El fondo del video parece completamente estático (sin movimiento); "
            "no es posible separar una capa estática de un fondo estático."
        )

    # Local reference: smooth upper envelope of sigma from surrounding background
    if roi_mask is not None:
        # Use clean border around ROI as direct reference
        border = binary_dilate(roi_mask, 24) & (~roi_mask)
        if np.any(border) and np.median(sigma[border]) > 0.015:
            sigma_ref = harmonic_inpaint(sigma, roi_mask, levels=3, iters_per_level=80)
        else:
            sigma_ref = np.maximum(
                _coarse_local_max(sigma, block=16, dilate_steps=3),
                float(np.percentile(active_pixels, 80)),
            )
    else:
        local_env = _coarse_local_max(sigma, block=16, dilate_steps=3)
        global_ref = float(np.percentile(active_pixels, 92))
        sigma_ref = np.maximum(local_env, 0.68 * global_ref)

    ratio = sigma / np.maximum(sigma_ref, 1e-4)
    # Only trust variance drop where background actually has motion
    has_motion = sigma_ref > 0.015

    # Static gradient cue: persistent edges across frames (adaptive down to subtle overlays)
    noise_floor = float(np.median(static_grad))
    grad_thresh = max(0.006, noise_floor * 3.5, float(np.percentile(static_grad, 97)) * 0.25)
    static_edges = static_grad > grad_thresh

    if roi_mask is not None:
        # Inside user ROI, sigma_ref is accurately interpolated from the border
        attenuated = has_motion & (ratio < 0.93)
        raw_mask = (attenuated | static_edges) & roi_mask
    elif np.any(static_edges):
        # Anchor region detection to static edges so calm background areas (sky/walls)
        # far from any static overlay boundary are not falsely flagged.
        edge_envelope = _fill_holes(binary_close(static_edges, 10))
        # Check if edge_envelope is a clean transparent hole inside a larger frame overlay
        holes_interior = edge_envelope & (~binary_dilate(static_edges, 2))
        outer_ring = binary_dilate(edge_envelope, 16) & (~edge_envelope)
        if (
            np.any(holes_interior)
            and np.any(outer_ring)
            and float(np.mean(sigma[holes_interior])) > float(np.mean(sigma[outer_ring])) * 1.18
        ):
            clean_hole = binary_erode(edge_envelope, 2)
            hole_sigma = float(np.percentile(sigma[holes_interior], 75))
            raw_mask = (~clean_hole) & (
                static_edges | (has_motion & (sigma < hole_sigma * 0.88))
            )
        else:
            edge_zone = binary_dilate(edge_envelope, 8)
            strong_att = has_motion & (ratio < 0.52)
            attenuated = has_motion & (ratio < 0.93) & edge_zone
            raw_mask = attenuated | strong_att | static_edges
    else:
        raw_mask = has_motion & (ratio < 0.72)

    # Clean noise speckles, fill interior gaps/holes, and pad slightly for anti-aliased edges
    cleaned = binary_open(raw_mask, 1)
    cleaned = binary_close(cleaned, 3)
    cleaned = _fill_holes(cleaned)
    min_area = max(16, int(0.00015 * h * w))
    cleaned = remove_small_components(cleaned, min_area=min_area)
    cleaned = binary_dilate(cleaned, 3)

    if roi_mask is not None:
        cleaned = cleaned & binary_dilate(roi_mask, 2)

    return cleaned


def _mask_bbox(mask: np.ndarray, pad: int = 0) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return (0, 0, 0, 0)
    h, w = mask.shape
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    return (x0, y0, x1, y1)


def _estimate_full_frame(
    frames: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    med_gx: np.ndarray,
    med_gy: np.ndarray,
    max_alpha: float,
    alpha_threshold: float,
    fixed_alpha: Optional[float],
    progress_cb: Optional[Callable[[str], None]] = None,
) -> OverlayEstimate:
    """Solve full-screen semi-transparent overlay separation when no clean border exists."""
    if progress_cb:
        progress_cb("Modo pantalla completa: estimando rango dinámico y gradiente de Poisson...")

    _, h, w, _ = frames.shape
    f = frames.astype(np.float32) / 255.0
    c_low = np.percentile(f, 1.5, axis=0).astype(np.float32)
    c_high = np.percentile(f, 98.5, axis=0).astype(np.float32)
    r_max = np.max(c_high - c_low, axis=2)

    min_beta = max(0.02, 1.0 - float(max_alpha))

    if fixed_alpha is not None:
        alpha = np.full((h, w), float(np.clip(fixed_alpha, 0.0, max_alpha)), dtype=np.float32)
        beta = 1.0 - alpha
    else:
        # Global transmittance estimate from top temporal swing across the moving scene
        r98 = float(np.percentile(r_max, 98))
        beta_base = float(np.clip(r98 / 0.88, min_beta, 1.0))

        sigma_95 = float(np.percentile(sigma, 95))
        sigma_bg_est = max(sigma_95 / beta_base, 1e-4)
        beta_local_raw = np.clip(sigma / sigma_bg_est, min_beta, 1.0).astype(np.float32)
        beta_local = joint_bilateral_filter(
            beta_local_raw, mu, radius=6, sigma_s=5.0, sigma_r=0.035
        )
        # Physical lower bound: beta >= max_c(C_high - C_low) since B in [0, 1]
        beta_local = np.maximum(beta_local, np.clip(r_max, min_beta, 1.0))
        beta_spread = float(np.percentile(beta_local, 90) - np.percentile(beta_local, 10))
        # Trust local alpha variation when screen exhibits strong distinct opacity zones
        w_local = 0.80 if beta_spread > 0.22 else 0.30
        beta = np.clip((1.0 - w_local) * beta_base + w_local * beta_local, min_beta, 1.0).astype(
            np.float32
        )
        alpha = 1.0 - beta

    # Correct median gradients for any spatial variation in alpha: grad(C) ~ grad(W) - mu_B * grad(alpha)
    a_gx = np.diff(alpha, axis=1, prepend=alpha[:, :1])[..., None]
    a_gy = np.diff(alpha, axis=0, prepend=alpha[:1, :])[..., None]
    gx_corr = med_gx + 0.5 * a_gx
    gy_corr = med_gy + 0.5 * a_gy

    w_pois = _poisson_neumann_2d(gx_corr, gy_corr)

    # Pin global DC offset per RGB channel using [C_high - beta, C_low] bounds
    upper_c = np.percentile(c_low - w_pois, 2.0, axis=(0, 1))
    lower_c = np.percentile(c_high - beta[..., None] - w_pois, 98.0, axis=(0, 1))
    dc = np.where(
        lower_c <= upper_c,
        0.5 * (lower_c + upper_c),
        0.5 * (np.median(c_low - w_pois, axis=(0, 1)) + np.median(c_high - beta[..., None] - w_pois, axis=(0, 1))),
    ).astype(np.float32)

    w_est = w_pois + dc[None, None, :]

    # Per-pixel feasibility projection so recovered background stays in [0, 1]
    w_low_px = np.maximum(0.0, c_high - beta[..., None])
    w_high_px = np.minimum(alpha[..., None], c_low)
    # Softly reconcile pixels where w_est drifts outside local feasible bounds
    w_mid_px = 0.5 * (w_low_px + w_high_px)
    feasible = w_low_px <= w_high_px
    w_clamped = np.where(
        feasible,
        np.clip(w_est, w_low_px - 0.02, w_high_px + 0.02),
        w_mid_px,
    )
    w_full = np.clip(w_clamped, 0.0, alpha[..., None]).astype(np.float32)

    active = alpha >= alpha_threshold
    alpha = np.where(active, alpha, 0.0).astype(np.float32)
    w_full = np.where(active[..., None], w_full, 0.0).astype(np.float32)

    fg_full = np.zeros((h, w, 3), dtype=np.float32)
    nz = alpha > 1e-4
    fg_full[nz] = np.clip(w_full[nz] / alpha[nz, None], 0.0, 1.0)

    return OverlayEstimate(
        alpha=alpha,
        premultiplied_fg=w_full,
        foreground_rgb=fg_full,
        support_mask=active,
        bbox=_mask_bbox(active, pad=0),
    )


def estimate_overlay(
    frames: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
    user_mask: Optional[np.ndarray] = None,
    max_alpha: float = 0.92,
    alpha_threshold: float = 0.03,
    fixed_alpha: Optional[float] = None,
    full_screen: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> OverlayEstimate:
    """Estimate static overlay alpha and RGB color from sampled video frames."""
    _, h, w, _ = frames.shape
    if progress_cb:
        progress_cb("Calculando estadísticas temporales (media, varianza y gradientes)...")

    mu, sigma, med, static_grad, med_gx, med_gy = _compute_temporal_stats(frames)

    if full_screen:
        return _estimate_full_frame(
            frames=frames,
            mu=mu,
            sigma=sigma,
            med_gx=med_gx,
            med_gy=med_gy,
            max_alpha=max_alpha,
            alpha_threshold=alpha_threshold,
            fixed_alpha=fixed_alpha,
            progress_cb=progress_cb,
        )

    roi_mask = None
    if roi is not None:
        rx, ry, rw, rh = roi
        roi_mask = np.zeros((h, w), dtype=bool)
        x0 = max(0, rx)
        y0 = max(0, ry)
        x1 = min(w, rx + rw)
        y1 = min(h, ry + rh)
        roi_mask[y0:y1, x0:x1] = True
        if float(np.mean(roi_mask)) >= 0.92:
            return _estimate_full_frame(
                frames=frames,
                mu=mu,
                sigma=sigma,
                med_gx=med_gx,
                med_gy=med_gy,
                max_alpha=max_alpha,
                alpha_threshold=alpha_threshold,
                fixed_alpha=fixed_alpha,
                progress_cb=progress_cb,
            )

    if user_mask is not None:
        support_mask = user_mask.astype(bool)
        if roi_mask is not None:
            support_mask = support_mask & roi_mask
    else:
        if progress_cb:
            progress_cb("Detectando región de la superposición...")
        support_mask = detect_overlay_mask(mu, sigma, static_grad, roi_mask=roi_mask)

    if not np.any(support_mask):
        if roi_mask is not None:
            support_mask = roi_mask
        else:
            raise ValueError(
                "No se detectó ninguna superposición semi-transparente estática. "
                "Prueba especificando --roi x,y,w,h, --mask o --full-screen."
            )

    # Automatic full-frame fallback if mask covers >=95% of frame (no clean reference border)
    if float(np.mean(~support_mask)) < 0.05:
        return _estimate_full_frame(
            frames=frames,
            mu=mu,
            sigma=sigma,
            med_gx=med_gx,
            med_gy=med_gy,
            max_alpha=max_alpha,
            alpha_threshold=alpha_threshold,
            fixed_alpha=fixed_alpha,
            progress_cb=progress_cb,
        )

    # Work inside bounding box + clean margin for fast, high-precision harmonic interpolation
    bx0, by0, bx1, by1 = _mask_bbox(support_mask, pad=28)
    sub_mask = support_mask[by0:by1, bx0:bx1]
    sub_mu = mu[by0:by1, bx0:bx1]
    sub_med = med[by0:by1, bx0:bx1]
    sub_sigma = sigma[by0:by1, bx0:bx1]

    if progress_cb:
        progress_cb("Interpolando referencia del fondo limpio alrededor de la máscara...")

    mu_bg = harmonic_inpaint(sub_mu, sub_mask, levels=6, iters_per_level=180)
    sigma_bg = harmonic_inpaint(sub_sigma, sub_mask, levels=6, iters_per_level=180)

    min_beta = max(0.02, 1.0 - float(max_alpha))

    if fixed_alpha is not None:
        alpha_sub = np.where(sub_mask, float(np.clip(fixed_alpha, 0.0, max_alpha)), 0.0).astype(
            np.float32
        )
        beta_sub = 1.0 - alpha_sub
    else:
        # Raw transmittance ratio beta = sigma_C / sigma_B
        beta_raw = np.where(
            sub_mask,
            np.clip(sub_sigma / np.maximum(sigma_bg, 1e-4), min_beta, 1.0),
            1.0,
        ).astype(np.float32)

        # Edge-preserving denoising guided by temporal mean (smoother background, crisp overlay edges)
        beta_filtered = joint_bilateral_filter(
            beta_raw, sub_mu, radius=5, sigma_s=4.0, sigma_r=0.035
        )
        beta_sub = np.where(sub_mask, np.clip(beta_filtered, min_beta, 1.0), 1.0)
        alpha_sub = 1.0 - beta_sub

    # Compute premultiplied foreground W = alpha * F = mu_C - beta * mu_B
    w_raw = sub_mu - beta_sub[..., None] * mu_bg

    # Clamp W to physically valid alpha-compositing bounds [0, alpha]
    w_sub = np.where(
        sub_mask[..., None],
        np.clip(w_raw, 0.0, alpha_sub[..., None]),
        0.0,
    ).astype(np.float32)

    # Zero out negligible alpha noise so clean pixels inside padded mask stay untouched
    active_sub = sub_mask & (
        (alpha_sub >= alpha_threshold) | (np.max(w_sub, axis=2) >= alpha_threshold * 0.5)
    )
    if np.any(active_sub):
        # Smooth 1-pixel transition at mask border while keeping interior crisp
        active_soft = binary_dilate(active_sub, 1)
        alpha_sub = np.where(active_soft, alpha_sub, 0.0)
        alpha_sub = np.where(alpha_sub < alpha_threshold * 0.5, 0.0, alpha_sub)
        w_sub = np.where(alpha_sub[..., None] > 0.0, np.clip(w_sub, 0.0, alpha_sub[..., None]), 0.0)
        active_sub = alpha_sub > 0.0

    # Embed back into full resolution
    alpha_full = np.zeros((h, w), dtype=np.float32)
    w_full = np.zeros((h, w, 3), dtype=np.float32)
    fg_full = np.zeros((h, w, 3), dtype=np.float32)
    final_mask = np.zeros((h, w), dtype=bool)

    alpha_full[by0:by1, bx0:bx1] = alpha_sub
    w_full[by0:by1, bx0:bx1] = w_sub
    final_mask[by0:by1, bx0:bx1] = active_sub

    nz = alpha_full > 1e-4
    fg_full[nz] = np.clip(w_full[nz] / alpha_full[nz, None], 0.0, 1.0)

    tight_bbox = _mask_bbox(final_mask, pad=0)
    return OverlayEstimate(
        alpha=alpha_full,
        premultiplied_fg=w_full,
        foreground_rgb=fg_full,
        support_mask=final_mask,
        bbox=tight_bbox,
    )


def save_overlay_outputs(
    estimate: OverlayEstimate,
    overlay_path: str,
    cropped_overlay_path: Optional[str] = None,
    alpha_mask_path: Optional[str] = None,
) -> None:
    """Save extracted static overlay as RGBA PNG (and optional cropped/mask PNGs)."""
    rgba = np.zeros((estimate.alpha.shape[0], estimate.alpha.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = np.round(np.clip(estimate.foreground_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgba[..., 3] = np.round(np.clip(estimate.alpha, 0.0, 1.0) * 255.0).astype(np.uint8)

    img = Image.fromarray(rgba, mode="RGBA")
    img.save(overlay_path)

    if cropped_overlay_path is not None:
        x0, y0, x1, y1 = estimate.bbox
        if x1 > x0 and y1 > y0:
            img.crop((x0, y0, x1, y1)).save(cropped_overlay_path)
        else:
            img.save(cropped_overlay_path)

    if alpha_mask_path is not None:
        alpha_u8 = rgba[..., 3]
        Image.fromarray(alpha_u8, mode="L").save(alpha_mask_path)


def reconstruct_video(
    input_path: str,
    output_path: str,
    info: VideoInfo,
    estimate: OverlayEstimate,
    crf: int = 16,
    preset: str = "medium",
    chunk_frames: int = 24,
    preview_path: Optional[str] = None,
    progress_cb: Optional[Callable[[int], None]] = None,
) -> int:
    """Stream all frames through FFmpeg, invert overlay inside bbox, and encode clean video."""
    w, h = info.width, info.height
    frame_bytes = w * h * 3
    x0, y0, x1, y1 = estimate.bbox
    has_region = x1 > x0 and y1 > y0

    if has_region:
        w_roi = estimate.premultiplied_fg[y0:y1, x0:x1][None, ...]  # (1, rh, rw, 3)
        inv_beta_roi = (1.0 / np.maximum(1.0 - estimate.alpha[y0:y1, x0:x1], 0.02))[
            None, ..., None
        ]  # (1, rh, rw, 1)

    decode_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        input_path,
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]

    def _build_encode_cmd(out_file: str, vid_w: int, vid_h: int, audio_copy: bool) -> list[str]:
        out_pix_fmt = "yuv420p" if (vid_w % 2 == 0 and vid_h % 2 == 0) else "yuv444p"
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{vid_w}x{vid_h}",
            "-r",
            info.fps_str,
            "-i",
            "-",
        ]
        if info.has_audio and out_file == output_path:
            cmd += ["-i", input_path, "-map", "0:v:0", "-map", "1:a:0"]
        else:
            cmd += ["-map", "0:v:0"]

        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            preset,
            "-pix_fmt",
            out_pix_fmt,
        ]
        if info.has_audio and out_file == output_path:
            if audio_copy:
                cmd += ["-c:a", "copy"]
            else:
                cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd.append(out_file)
        return cmd

    dec = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out_ext = os.path.splitext(output_path)[1].lower()
    if out_ext == ".mkv":
        copy_codecs = {"aac", "mp3", "ac3", "eac3", "opus", "vorbis", "flac"}
    else:
        copy_codecs = {"aac", "mp3", "ac3", "eac3"}
    can_copy_audio = (info.audio_codec or "").lower() in copy_codecs
    enc = subprocess.Popen(
        _build_encode_cmd(output_path, w, h, audio_copy=can_copy_audio),
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    enc_preview = None
    if preview_path is not None:
        # Side-by-side: [Original | Fondo limpio | Capa extraída sobre damero]
        pw = w * 3
        # Ensure even width for yuv420p preview
        pw_even = pw if pw % 2 == 0 else pw + 1
        ph_even = h if h % 2 == 0 else h + 1
        enc_preview = subprocess.Popen(
            _build_encode_cmd(preview_path, pw_even, ph_even, audio_copy=False),
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # Pre-render overlay over checkerboard
        yy, xx = np.indices((h, w))
        checker = (((yy // 16) + (xx // 16)) % 2 == 0).astype(np.float32)
        bg_chk = np.where(checker[..., None] > 0.5, 0.82, 0.58).astype(np.float32)
        overlay_vis = np.clip(
            estimate.premultiplied_fg + (1.0 - estimate.alpha[..., None]) * bg_chk,
            0.0,
            1.0,
        )
        overlay_vis_u8 = np.round(overlay_vis * 255.0).astype(np.uint8)

    total_processed = 0
    assert dec.stdout is not None and enc.stdin is not None
    try:
        while True:
            buf = dec.stdout.read(frame_bytes * chunk_frames)
            if not buf:
                break
            n = len(buf) // frame_bytes
            if n == 0:
                break
            buf = buf[: n * frame_bytes]
            orig = np.frombuffer(buf, dtype=np.uint8).reshape((n, h, w, 3))
            clean = orig.copy()

            if has_region:
                roi_f = orig[:, y0:y1, x0:x1, :].astype(np.float32) / 255.0
                rec_f = np.clip((roi_f - w_roi) * inv_beta_roi, 0.0, 1.0)
                clean[:, y0:y1, x0:x1, :] = np.round(rec_f * 255.0).astype(np.uint8)

            enc.stdin.write(clean.tobytes())

            if enc_preview is not None and enc_preview.stdin is not None:
                ov_batch = np.broadcast_to(overlay_vis_u8[None, ...], (n, h, w, 3))
                canvas = np.concatenate([orig, clean, ov_batch], axis=2)
                if canvas.shape[2] != pw_even or canvas.shape[1] != ph_even:
                    padded = np.zeros((n, ph_even, pw_even, 3), dtype=np.uint8)
                    padded[:, :h, : canvas.shape[2], :] = canvas
                    canvas = padded
                enc_preview.stdin.write(canvas.tobytes())

            total_processed += n
            if progress_cb is not None:
                progress_cb(total_processed)
    finally:
        dec.stdout.close()
        enc.stdin.close()
        if enc_preview is not None and enc_preview.stdin is not None:
            enc_preview.stdin.close()

    dec_rc = dec.wait()
    dec_err = dec.stderr.read().decode("utf-8", errors="replace") if dec.stderr else ""
    if dec.stderr:
        dec.stderr.close()

    enc_rc = enc.wait()
    enc_err = enc.stderr.read().decode("utf-8", errors="replace") if enc.stderr else ""
    if enc.stderr:
        enc.stderr.close()

    if dec_rc != 0:
        raise RuntimeError(f"Error al decodificar video con FFmpeg: {dec_err}")
    if enc_rc != 0:
        raise RuntimeError(f"Error al codificar video limpio con FFmpeg: {enc_err}")

    if enc_preview is not None:
        prev_rc = enc_preview.wait()
        prev_err = (
            enc_preview.stderr.read().decode("utf-8", errors="replace")
            if enc_preview.stderr
            else ""
        )
        if enc_preview.stderr:
            enc_preview.stderr.close()
        if prev_rc != 0:
            raise RuntimeError(f"Error al codificar video de comparación: {prev_err}")

    return total_processed


def compute_file_sha256(file_path: str, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file for forensic chain-of-custody verification."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def extract_frame_at(video_path: str, info: VideoInfo, frame_idx: int) -> np.ndarray:
    """Decode a single RGB24 frame (H, W, 3) uint8 at `frame_idx` using fast FFmpeg seek."""
    clamped_idx = max(0, frame_idx)
    if info.nb_frames > 0:
        clamped_idx = min(clamped_idx, info.nb_frames - 1)
    timestamp = clamped_idx / max(info.fps, 1.0)

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{timestamp:.6f}",
        "-i",
        video_path,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    expected = info.width * info.height * 3
    if len(res.stdout) < expected:
        # Fallback if seeking past end in VFR/short clips: grab first frame
        fallback = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            video_path,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        res = subprocess.run(fallback, capture_output=True, check=True)
    raw = res.stdout[:expected]
    if len(raw) < expected:
        raise RuntimeError("No se pudo decodificar el fotograma solicitado.")
    return np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()


def invert_single_frame(frame_u8: np.ndarray, estimate: OverlayEstimate) -> np.ndarray:
    """Apply estimated overlay inversion to a single RGB24 frame (H, W, 3) uint8."""
    clean = frame_u8.copy()
    x0, y0, x1, y1 = estimate.bbox
    if x1 <= x0 or y1 <= y0:
        return clean

    roi_f = frame_u8[y0:y1, x0:x1, :].astype(np.float32) / 255.0
    w_roi = estimate.premultiplied_fg[y0:y1, x0:x1]
    inv_beta = 1.0 / np.maximum(1.0 - estimate.alpha[y0:y1, x0:x1], 0.02)[..., None]
    rec_f = np.clip((roi_f - w_roi) * inv_beta, 0.0, 1.0)
    clean[y0:y1, x0:x1, :] = np.round(rec_f * 255.0).astype(np.uint8)
    return clean


def render_alpha_heatmap(alpha: np.ndarray) -> np.ndarray:
    """Render alpha (H, W) float32 [0, 1] as a forensic false-color RGB uint8 heatmap."""
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    # 5-stop forensic palette: black -> navy/blue -> cyan -> amber -> crimson/white
    stops = np.array([0.0, 0.18, 0.42, 0.70, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [8, 12, 18],      # 0.00: near-black slate
            [18, 86, 196],    # 0.18: forensic blue
            [0, 218, 200],    # 0.42: cyan-teal
            [250, 188, 28],   # 0.70: amber
            [255, 62, 72],    # 1.00: crimson alert
        ],
        dtype=np.float32,
    )
    rgb = np.zeros((a.shape[0], a.shape[1], 3), dtype=np.uint8)
    for ch in range(3):
        rgb[..., ch] = np.round(np.interp(a, stops, colors[:, ch])).astype(np.uint8)
    return rgb
