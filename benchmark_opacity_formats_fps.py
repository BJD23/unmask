#!/usr/bin/env python3
"""Pruebas exhaustivas de:
  1) Niveles de opacidad (0.08, 0.15, 0.30, 0.50, 0.70, 0.85, 0.90)
  2) Formatos de contenedor y códecs (mp4, m4v, mov, mkv, webm, avi, ts, m4a audio-only, rotación 90°)
  3) Diversos frame rates (12, 23.976, 29.97, 59.94, 60 fps y VFR)
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unmask import main as unmask_main
from unmask_core import probe_video


W, H = 480, 270


def _make_scene(num_frames: int = 96, width: int = W, height: int = H) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    frames = np.zeros((num_frames, height, width, 3), dtype=np.float32)
    for t in range(num_frames):
        ph = t * 0.14
        r = 0.45 + 0.32 * np.sin(0.05 * xx + ph * 1.2) * np.cos(0.04 * yy - ph * 0.6)
        g = 0.47 + 0.30 * np.sin(0.045 * (xx + yy) - ph)
        b = 0.48 + 0.30 * np.cos(0.055 * yy + ph * 0.8)
        cx = (width * 0.1) + ((t * 5.8) % (width * 0.8))
        cy = height * 0.5 + 55.0 * math.sin(t * 0.11)
        spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 28.0 * 28.0))
        r = np.clip(r + 0.40 * spot, 0.0, 1.0)
        g = np.clip(g + 0.30 * spot, 0.0, 1.0)
        b = np.clip(b + 0.15 * spot, 0.0, 1.0)
        frames[t] = np.stack([r, g, b], axis=2)
    return frames


def _make_overlay(alpha_level: float, width: int = W, height: int = H) -> Tuple[np.ndarray, np.ndarray]:
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    a_u8 = max(1, min(254, int(round(alpha_level * 255))))
    draw.rounded_rectangle([120, 75, 360, 195], radius=14, fill=(245, 90, 40, a_u8))
    draw.ellipse([140, 95, 215, 170], fill=(40, 210, 245, a_u8))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    except OSError:
        font = ImageFont.load_default()
    draw.text((228, 122), f"ALPHA {alpha_level:.2f}", fill=(255, 255, 255, a_u8), font=font)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr[..., :3], arr[..., 3]


def _encode_raw_video(
    frames_f32: np.ndarray,
    out_path: str,
    fps_str: str = "24",
    vcodec: str = "libx264",
    v_extra: List[str] | None = None,
    acodec: str = "aac",
    with_audio: bool = True,
) -> None:
    n, h, w, _ = frames_f32.shape
    num_s, den_s = (fps_str.split("/") + ["1"])[:2]
    fps_val = float(num_s) / float(den_s)
    dur = n / fps_val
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
        fps_str,
        "-i",
        "-",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={dur + 0.05:.3f}"]

    cmd += ["-c:v", vcodec]
    if v_extra:
        cmd += v_extra
    cmd += ["-pix_fmt", "yuv420p"]
    if with_audio:
        cmd += ["-c:a", acodec, "-shortest"]
    cmd.append(out_path)
    subprocess.run(cmd, input=u8.tobytes(), check=True)


def _decode_raw(video_path: str, w: int = W, h: int = H) -> np.ndarray:
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", video_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    )
    fb = w * h * 3
    n = len(res.stdout) // fb
    return np.frombuffer(res.stdout[: n * fb], dtype=np.uint8).reshape((n, h, w, 3))


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse < 1e-10:
        return 99.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def run_opacity_sweep(tmpdir: str, bg: np.ndarray) -> None:
    print("\n=== 1. PRUEBA DE NIVELES DE OPACIDAD (modo automático) ===")
    alphas = [0.08, 0.15, 0.30, 0.50, 0.70, 0.85, 0.90]
    bg_u8 = np.round(bg * 255.0).astype(np.uint8)

    print(f"{'Alpha GT':>8} {'PSNR ant':>9} {'PSNR des':>9} {'Mejora':>8} {'MAE α':>7} {'MAE RGB':>8}")
    print("-" * 58)
    for a in alphas:
        fg_gt, alpha_gt = _make_overlay(a)
        ov_mask = alpha_gt > 0.04
        comp = alpha_gt[None, ..., None] * fg_gt[None, ...] + (1.0 - alpha_gt[None, ..., None]) * bg

        in_mp4 = os.path.join(tmpdir, f"alpha_{a:.2f}.mp4")
        out_dir = os.path.join(tmpdir, f"out_alpha_{a:.2f}")
        _encode_raw_video(comp, in_mp4, fps_str="24", v_extra=["-crf", "18"])

        rc = unmask_main([in_mp4, "-o", out_dir, "--samples", "90", "--crf", "14"])
        assert rc == 0

        rec_u8 = _decode_raw(os.path.join(out_dir, "clean_background.mp4"))
        comp_u8 = _decode_raw(in_mp4)
        n_cmp = min(len(rec_u8), len(comp_u8), len(bg_u8))

        p_before = _psnr(comp_u8[:n_cmp][:, ov_mask], bg_u8[:n_cmp][:, ov_mask])
        p_after = _psnr(rec_u8[:n_cmp][:, ov_mask], bg_u8[:n_cmp][:, ov_mask])

        ext = np.asarray(Image.open(os.path.join(out_dir, "overlay.png")).convert("RGBA"), dtype=np.float32) / 255.0
        mae_a = float(np.mean(np.abs(ext[ov_mask, 3] - alpha_gt[ov_mask])))
        mae_rgb = float(np.mean(np.abs(ext[ov_mask, :3] - fg_gt[ov_mask])))
        print(f"{a:>8.2f} {p_before:>7.2f}dB {p_after:>7.2f}dB {p_after - p_before:>+6.2f}dB {mae_a:>7.3f} {mae_rgb:>8.3f}")


def run_format_tests(tmpdir: str, bg: np.ndarray) -> None:
    print("\n=== 2. PRUEBA DE COMPATIBILIDAD DE FORMATOS ===")
    fg_gt, alpha_gt = _make_overlay(0.45)
    ov_mask = alpha_gt > 0.1
    comp = alpha_gt[None, ..., None] * fg_gt[None, ...] + (1.0 - alpha_gt[None, ..., None]) * bg
    bg_u8 = np.round(bg * 255.0).astype(np.uint8)

    formats = [
        ("mp4 (h264+aac)", "sample.mp4", "libx264", ["-crf", "20"], "aac", "mp4"),
        ("m4v (h264+aac)", "sample.m4v", "libx264", ["-crf", "20"], "aac", "mp4"),
        ("mov (h264+pcm)", "sample.mov", "libx264", ["-crf", "20"], "pcm_s16le", "mov"),
        ("mkv (h264+opus)", "sample.mkv", "libx264", ["-crf", "20"], "libopus", "mkv"),
        ("webm (vp9+vorbis)", "sample.webm", "libvpx-vp9", ["-crf", "30", "-b:v", "0"], "libvorbis", "mp4"),
        ("avi (mpeg4+mp3)", "sample.avi", "mpeg4", ["-q:v", "4"], "libmp3lame", "mp4"),
        ("ts (mpeg2+mp2)", "sample.ts", "mpeg2video", ["-q:v", "4"], "mp2", "mp4"),
    ]

    for label, fname, vc, vext, ac, out_fmt in formats:
        in_file = os.path.join(tmpdir, fname)
        out_dir = os.path.join(tmpdir, f"out_{fname}")
        _encode_raw_video(comp, in_file, fps_str="24", vcodec=vc, v_extra=vext, acodec=ac)
        rc = unmask_main([in_file, "-o", out_dir, "--samples", "60", "--format", out_fmt])
        assert rc == 0, f"Falló formato {label}"
        out_vid = os.path.join(out_dir, f"clean_background.{out_fmt}")
        info = probe_video(out_vid)
        rec = _decode_raw(out_vid)
        p_after = _psnr(rec[: len(bg_u8)][:, ov_mask], bg_u8[: len(rec)][:, ov_mask])
        print(f"  [OK] {label:<20} -> salida={out_fmt} | frames={len(rec)} | audio={info.has_audio} | PSNR={p_after:.2f} dB")

    # Probar archivo .m4a (solo audio, y .m4a con portada attached_pic)
    m4a_audio = os.path.join(tmpdir, "only_audio.m4a")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "aac", m4a_audio],
        check=True,
    )
    rc_m4a = unmask_main([m4a_audio, "-o", os.path.join(tmpdir, "out_m4a")])
    assert rc_m4a == 1
    print("  [OK] m4a (solo audio)     -> rechazado limpiamente con código 1 y mensaje claro")

    cover_png = os.path.join(tmpdir, "cover.png")
    Image.new("RGB", (128, 128), (120, 40, 200)).save(cover_png)
    m4a_cover = os.path.join(tmpdir, "audio_with_cover.m4a")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", m4a_audio, "-i", cover_png,
            "-map", "0:a", "-map", "1:v",
            "-c:a", "copy", "-c:v", "png", "-disposition:v:0", "attached_pic",
            m4a_cover,
        ],
        check=True,
    )
    rc_cover = unmask_main([m4a_cover, "-o", os.path.join(tmpdir, "out_m4a_cover")])
    assert rc_cover == 1
    print("  [OK] m4a (con portada)    -> portada ignorada, rechazado limpiamente con código 1")

    # Probar video vertical con metadato de rotación 90° (Display Matrix)
    rot_src = os.path.join(tmpdir, "sample.mp4")
    rot_file = os.path.join(tmpdir, "rotated_90.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-display_rotation:v:0", "90", "-i", rot_src,
            "-c", "copy", rot_file,
        ],
        check=True,
    )
    rot_info = probe_video(rot_file)
    assert (rot_info.width, rot_info.height) == (H, W)
    rc_rot = unmask_main([rot_file, "-o", os.path.join(tmpdir, "out_rot"), "--samples", "50"])
    assert rc_rot == 0
    print(f"  [OK] mp4 rotado 90°       -> dimensiones auto-rotadas={rot_info.width}x{rot_info.height}")


def run_fps_tests(tmpdir: str, bg: np.ndarray) -> None:
    print("\n=== 3. PRUEBA DE DIVERSOS FRAME RATES (CFR y VFR) ===")
    fg_gt, alpha_gt = _make_overlay(0.45)
    ov_mask = alpha_gt > 0.1
    comp = alpha_gt[None, ..., None] * fg_gt[None, ...] + (1.0 - alpha_gt[None, ..., None]) * bg
    bg_u8 = np.round(bg * 255.0).astype(np.uint8)

    fps_cases = [
        ("12 fps", "12/1"),
        ("23.976 fps (NTSC film)", "24000/1001"),
        ("29.97 fps (NTSC video)", "30000/1001"),
        ("59.94 fps", "60000/1001"),
        ("60 fps", "60/1"),
    ]
    for label, fps_str in fps_cases:
        in_file = os.path.join(tmpdir, f"fps_{label.split()[0]}.mp4")
        out_dir = os.path.join(tmpdir, f"out_fps_{label.split()[0]}")
        _encode_raw_video(comp, in_file, fps_str=fps_str, v_extra=["-crf", "18"])
        rc = unmask_main([in_file, "-o", out_dir, "--samples", "60"])
        assert rc == 0
        out_vid = os.path.join(out_dir, "clean_background.mp4")
        info_in = probe_video(in_file)
        info_out = probe_video(out_vid)
        rec = _decode_raw(out_vid)
        assert abs(info_in.fps - info_out.fps) < 0.05
        assert len(rec) == info_in.nb_frames == len(comp)
        p_after = _psnr(rec[:, ov_mask], bg_u8[:, ov_mask])
        print(f"  [OK] {label:<24} -> in_fps={info_in.fps:.3f}, out_fps={info_out.fps:.3f}, frames={len(rec)}, PSNR={p_after:.2f} dB")

    # VFR: mezclar segmento a 15 fps y segmento a 45 fps mediante concat filter / setpts
    seg1 = os.path.join(tmpdir, "vfr_seg1.mp4")
    seg2 = os.path.join(tmpdir, "vfr_seg2.mp4")
    vfr_file = os.path.join(tmpdir, "vfr.mkv")
    _encode_raw_video(comp[:48], seg1, fps_str="15/1", v_extra=["-crf", "18"], with_audio=False)
    _encode_raw_video(comp[48:], seg2, fps_str="45/1", v_extra=["-crf", "18"], with_audio=False)
    list_txt = os.path.join(tmpdir, "concat.txt")
    with open(list_txt, "w") as f:
        f.write(f"file '{seg1}'\nfile '{seg2}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", vfr_file],
        check=True,
    )
    out_vfr = os.path.join(tmpdir, "out_vfr")
    rc_vfr = unmask_main([vfr_file, "-o", out_vfr, "--samples", "60"])
    assert rc_vfr == 0
    rec_vfr = _decode_raw(os.path.join(out_vfr, "clean_background.mp4"))
    assert len(rec_vfr) == len(comp)
    p_vfr = _psnr(rec_vfr[:, ov_mask], bg_u8[:, ov_mask])
    print(f"  [OK] VFR (15fps + 45fps)      -> frames preservados={len(rec_vfr)}, PSNR={p_vfr:.2f} dB")


def main() -> int:
    bg = _make_scene(num_frames=96, width=W, height=H)
    with tempfile.TemporaryDirectory() as tmpdir:
        run_opacity_sweep(tmpdir, bg)
        run_format_tests(tmpdir, bg)
        run_fps_tests(tmpdir, bg)
    print("\nTodas las pruebas de opacidad, formatos y frame rates finalizaron correctamente.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

