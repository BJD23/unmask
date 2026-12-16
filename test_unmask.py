"""End-to-end verification tests for unmask using synthetic H.264 videos."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from unmask import main as unmask_main
from unmask_core import probe_video


def _generate_moving_background(num_frames: int, height: int, width: int) -> np.ndarray:
    """Create a rich, moving, textured RGB background video (N, H, W, 3) float32 in [0, 1]."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    frames = np.zeros((num_frames, height, width, 3), dtype=np.float32)

    for t in range(num_frames):
        phase = t * 0.16
        # Moving multi-frequency patterns + drifting blocks so every pixel sees varied brightness
        r = 0.45 + 0.30 * np.sin(0.06 * xx + phase * 1.3) * np.cos(0.05 * yy - phase * 0.7)
        g = 0.48 + 0.30 * np.sin(0.05 * (xx + yy) - phase * 1.1)
        b = 0.50 + 0.28 * np.cos(0.07 * yy + phase * 0.9) * np.sin(0.04 * xx + phase * 0.4)

        # Add a bright moving circle so high-contrast moving edges cross the overlay
        cx = (width * 0.15) + ((t * 5.3) % (width * 0.7))
        cy = (height * 0.25) + ((t * 2.9) % (height * 0.5))
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        spot = np.exp(-dist2 / (2.0 * 24.0 * 24.0))
        r = np.clip(r + 0.42 * spot, 0.0, 1.0)
        g = np.clip(g + 0.35 * spot, 0.0, 1.0)
        b = np.clip(b + 0.15 * spot, 0.0, 1.0)

        frames[t, :, :, 0] = r
        frames[t, :, :, 1] = g
        frames[t, :, :, 2] = b

    return frames


def _encode_video_with_audio(frames_f32: np.ndarray, out_path: str, fps: int = 24) -> None:
    """Encode float32 (N, H, W, 3) frames + synthetic sine audio into an H.264 MP4."""
    n, h, w, _ = frames_f32.shape
    dur = n / float(fps)
    u8 = np.round(np.clip(frames_f32, 0.0, 1.0) * 255.0).astype(np.uint8)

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
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={dur:.3f}",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        out_path,
    ]
    subprocess.run(cmd, input=u8.tobytes(), check=True)


def _decode_all_frames(video_path: str, width: int, height: int) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        video_path,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    frame_bytes = width * height * 3
    n = len(res.stdout) // frame_bytes
    return np.frombuffer(res.stdout[: n * frame_bytes], dtype=np.uint8).reshape((n, height, width, 3))


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse < 1e-10:
        return 99.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


class TestUnmaskPipeline(unittest.TestCase):
    def test_auto_logo_separation(self) -> None:
        w, h, n_frames = 320, 240, 96
        bg = _generate_moving_background(n_frames, h, w)

        # Build crisp semi-transparent logo (alpha ~ 0.48)
        ov_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov_img)
        draw.rounded_rectangle([60, 50, 210, 125], radius=12, fill=(245, 70, 45, 122))
        draw.ellipse([155, 75, 245, 165], fill=(35, 220, 240, 130))

        ov_arr = np.asarray(ov_img, dtype=np.float32) / 255.0
        fg_gt = ov_arr[..., :3]
        alpha_gt = ov_arr[..., 3]

        comp = alpha_gt[None, ..., None] * fg_gt[None, ...] + (
            1.0 - alpha_gt[None, ..., None]
        ) * bg

        with tempfile.TemporaryDirectory() as tmpdir:
            in_video = os.path.join(tmpdir, "composited.mp4")
            out_dir = os.path.join(tmpdir, "out")
            _encode_video_with_audio(comp, in_video, fps=24)

            rc = unmask_main([in_video, "-o", out_dir, "--samples", "80", "--preview", "--crf", "14"])
            self.assertEqual(rc, 0)

            clean_path = os.path.join(out_dir, "clean_background.mp4")
            overlay_path = os.path.join(out_dir, "overlay.png")
            cropped_path = os.path.join(out_dir, "overlay_cropped.png")
            mask_path = os.path.join(out_dir, "alpha_mask.png")
            preview_path = os.path.join(out_dir, "comparison.mp4")

            for p in (clean_path, overlay_path, cropped_path, mask_path, preview_path):
                self.assertTrue(os.path.isfile(p), f"Falta archivo de salida: {p}")

            out_info = probe_video(clean_path)
            self.assertTrue(out_info.has_audio)
            self.assertEqual((out_info.width, out_info.height), (w, h))

            rec_u8 = _decode_all_frames(clean_path, w, h)
            comp_u8 = _decode_all_frames(in_video, w, h)
            bg_u8 = np.round(bg * 255.0).astype(np.uint8)
            n_cmp = min(len(rec_u8), len(bg_u8), len(comp_u8))

            # Evaluate inside the ground-truth overlay mask
            ov_mask = alpha_gt > 0.1
            psnr_before = _psnr(comp_u8[:n_cmp][:, ov_mask], bg_u8[:n_cmp][:, ov_mask])
            psnr_after = _psnr(rec_u8[:n_cmp][:, ov_mask], bg_u8[:n_cmp][:, ov_mask])

            print(
                f"[Auto Logo] PSNR en zona del overlay: antes={psnr_before:.2f} dB -> "
                f"después={psnr_after:.2f} dB"
            )
            self.assertGreater(psnr_after, psnr_before + 8.0)
            self.assertGreater(psnr_after, 25.0)

            # Verify extracted overlay RGBA
            ext_rgba = np.asarray(Image.open(overlay_path).convert("RGBA"), dtype=np.float32) / 255.0
            ext_alpha = ext_rgba[..., 3]
            alpha_mae = float(np.mean(np.abs(ext_alpha[ov_mask] - alpha_gt[ov_mask])))
            fg_mae = float(np.mean(np.abs(ext_rgba[ov_mask, :3] - fg_gt[ov_mask])))
            print(f"[Auto Logo] MAE alpha={alpha_mae:.3f}, MAE RGB overlay={fg_mae:.3f}")
            self.assertLess(alpha_mae, 0.08)
            self.assertLess(fg_mae, 0.12)

    def test_roi_gradient_overlay(self) -> None:
        w, h, n_frames = 320, 240, 96
        bg = _generate_moving_background(n_frames, h, w)

        # Smooth gradient image overlay inside (80, 60, 140, 90)
        alpha_gt = np.zeros((h, w), dtype=np.float32)
        fg_gt = np.zeros((h, w, 3), dtype=np.float32)
        yy, xx = np.mgrid[60:150, 80:220].astype(np.float32)
        u = (xx - 80.0) / 140.0
        v = (yy - 60.0) / 90.0
        alpha_gt[60:150, 80:220] = 0.25 + 0.35 * u
        fg_gt[60:150, 80:220, 0] = 0.85 * (1.0 - v)
        fg_gt[60:150, 80:220, 1] = 0.30 + 0.60 * u
        fg_gt[60:150, 80:220, 2] = 0.20 + 0.70 * v

        comp = alpha_gt[None, ..., None] * fg_gt[None, ...] + (
            1.0 - alpha_gt[None, ..., None]
        ) * bg

        with tempfile.TemporaryDirectory() as tmpdir:
            in_video = os.path.join(tmpdir, "gradient.mp4")
            out_dir = os.path.join(tmpdir, "out_roi")
            _encode_video_with_audio(comp, in_video, fps=24)

            rc = unmask_main(
                [in_video, "-o", out_dir, "--roi", "75,55,150,100", "--samples", "80", "--crf", "14"]
            )
            self.assertEqual(rc, 0)

            clean_path = os.path.join(out_dir, "clean_background.mp4")
            overlay_path = os.path.join(out_dir, "overlay.png")

            rec_u8 = _decode_all_frames(clean_path, w, h)
            comp_u8 = _decode_all_frames(in_video, w, h)
            bg_u8 = np.round(bg * 255.0).astype(np.uint8)
            n_cmp = min(len(rec_u8), len(bg_u8), len(comp_u8))

            ov_mask = alpha_gt > 0.1
            psnr_before = _psnr(comp_u8[:n_cmp][:, ov_mask], bg_u8[:n_cmp][:, ov_mask])
            psnr_after = _psnr(rec_u8[:n_cmp][:, ov_mask], bg_u8[:n_cmp][:, ov_mask])
            print(
                f"[ROI Gradient] PSNR en zona del overlay: antes={psnr_before:.2f} dB -> "
                f"después={psnr_after:.2f} dB"
            )
            self.assertGreater(psnr_after, psnr_before + 8.0)
            self.assertGreater(psnr_after, 25.0)

            ext_rgba = np.asarray(Image.open(overlay_path).convert("RGBA"), dtype=np.float32) / 255.0
            alpha_mae = float(np.mean(np.abs(ext_rgba[ov_mask, 3] - alpha_gt[ov_mask])))
            fg_mae = float(np.mean(np.abs(ext_rgba[ov_mask, :3] - fg_gt[ov_mask])))
            print(f"[ROI Gradient] MAE alpha={alpha_mae:.3f}, MAE RGB overlay={fg_mae:.3f}")
            self.assertLess(alpha_mae, 0.08)
            self.assertLess(fg_mae, 0.12)

    def test_fullscreen_overlay(self) -> None:
        w, h, n_frames = 320, 240, 96
        bg = _generate_moving_background(n_frames, h, w)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        fg_gt = np.stack(
            [
                0.85 * (xx / w),
                0.35 + 0.40 * np.sin(0.05 * yy),
                0.75 * (1.0 - xx / w),
            ],
            axis=2,
        ).astype(np.float32)
        alpha_gt = np.full((h, w), 0.45, dtype=np.float32)
        comp = alpha_gt[None, ..., None] * fg_gt[None, ...] + (
            1.0 - alpha_gt[None, ..., None]
        ) * bg

        with tempfile.TemporaryDirectory() as tmpdir:
            in_video = os.path.join(tmpdir, "fullscreen.mp4")
            out_dir = os.path.join(tmpdir, "out_full")
            _encode_video_with_audio(comp, in_video, fps=24)

            rc = unmask_main(
                [in_video, "-o", out_dir, "--full-screen", "--samples", "60", "--crf", "14"]
            )
            self.assertEqual(rc, 0)

            clean_path = os.path.join(out_dir, "clean_background.mp4")
            overlay_path = os.path.join(out_dir, "overlay.png")

            rec_u8 = _decode_all_frames(clean_path, w, h)
            comp_u8 = _decode_all_frames(in_video, w, h)
            bg_u8 = np.round(bg * 255.0).astype(np.uint8)
            n_cmp = min(len(rec_u8), len(bg_u8), len(comp_u8))

            psnr_before = _psnr(comp_u8[:n_cmp], bg_u8[:n_cmp])
            psnr_after = _psnr(rec_u8[:n_cmp], bg_u8[:n_cmp])
            print(
                f"[Fullscreen] PSNR total: antes={psnr_before:.2f} dB -> "
                f"después={psnr_after:.2f} dB"
            )
            self.assertGreater(psnr_after, psnr_before + 6.0)

            ext_rgba = np.asarray(Image.open(overlay_path).convert("RGBA"), dtype=np.float32) / 255.0
            alpha_mae = float(np.mean(np.abs(ext_rgba[..., 3] - alpha_gt)))
            fg_mae = float(np.mean(np.abs(ext_rgba[..., :3] - fg_gt)))
            print(f"[Fullscreen] MAE alpha={alpha_mae:.3f}, MAE RGB overlay={fg_mae:.3f}")
            self.assertLess(alpha_mae, 0.08)
            self.assertLess(fg_mae, 0.10)


if __name__ == "__main__":
    unittest.main(verbosity=2)

