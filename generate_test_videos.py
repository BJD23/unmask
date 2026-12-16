#!/usr/bin/env python3
"""Genera una batería de videos de prueba con distintas degradaciones y ejecuta unmask.

Casos generados en ./test_videos/:
  01_mala_iluminacion.mp4  - Escena subexpuesta (oscura) con ruido ISO
  02_mala_calidad.mp4      - Baja nitidez, desenfoque, ruido y reescalado
  03_compresion_baja.mp4   - H.264 CRF 12 (baja compresión)
  04_compresion_media.mp4  - H.264 CRF 26 (compresión media)
  05_compresion_alta.mp4   - H.264 CRF 38 (alta compresión, macrobloques)
  06_bitrate_bajo.mp4      - Bitrate bajo (~150 kbps)
  07_bitrate_medio.mp4     - Bitrate medio (~800 kbps)
  08_bitrate_alto.mp4      - Bitrate alto (~4000 kbps)

Ejecuta unmask.py sobre cada video en ./test_outputs/<nombre>/ (con --preview)
y reporta métricas reales de recuperación (PSNR antes/después y MAE del overlay).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unmask import main as unmask_main
from unmask_core import probe_video


WIDTH = 640
HEIGHT = 360
FPS = 24
NUM_FRAMES = 120  # 5 segundos


def _make_base_scene(
    num_frames: int = NUM_FRAMES,
    height: int = HEIGHT,
    width: int = WIDTH,
    low_light: bool = False,
    low_quality: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Genera una escena animada rica en texturas y movimiento."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    frames = np.zeros((num_frames, height, width, 3), dtype=np.float32)

    # Fondo texturizado base más grande para simular paneo suave de cámara
    pad_w, pad_h = width + 240, height + 160
    py, px = np.mgrid[0:pad_h, 0:pad_w].astype(np.float32)
    sky_grad = np.clip(1.0 - py / float(pad_h), 0.0, 1.0)

    tex_r = 0.25 + 0.35 * sky_grad + 0.22 * np.sin(0.035 * px) * np.cos(0.04 * py)
    tex_g = 0.30 + 0.30 * sky_grad + 0.20 * np.sin(0.025 * (px + py))
    tex_b = 0.38 + 0.35 * sky_grad + 0.22 * np.cos(0.03 * px - 0.02 * py)
    world = np.stack([tex_r, tex_g, tex_b], axis=2).astype(np.float32)

    # Añadir "edificios/bloques" de textura en el mundo para bordes realistas móviles
    for i in range(18):
        bx = int((i * 49) % (pad_w - 60))
        by = int(120 + ((i * 37) % (pad_h - 190)))
        bw = 36 + (i % 4) * 14
        bh = 50 + (i % 3) * 28
        color = np.array(
            [0.25 + 0.5 * ((i * 7) % 5) / 4.0, 0.2 + 0.55 * ((i * 3) % 5) / 4.0, 0.3 + 0.5 * ((i * 11) % 5) / 4.0],
            dtype=np.float32,
        )
        world[by : by + bh, bx : bx + bw] = 0.55 * world[by : by + bh, bx : bx + bw] + 0.45 * color

    for t in range(num_frames):
        ox = int(100 + 85 * math.sin(t * 0.055) + t * 0.5) % 230
        oy = int(60 + 45 * math.cos(t * 0.045)) % 150
        frame = world[oy : oy + height, ox : ox + width].copy()

        # Objeto móvil brillante / colorido cruzando el cuadro
        cx1 = (width * 0.1) + ((t * 6.5) % (width * 0.85))
        cy1 = height * 0.5 + 75.0 * math.sin(t * 0.09)
        d1 = (xx - cx1) ** 2 + (yy - cy1) ** 2
        orb1 = np.exp(-d1 / (2.0 * 32.0 * 32.0))[..., None]
        frame = np.clip(frame + orb1 * np.array([0.55, 0.32, 0.08], dtype=np.float32), 0.0, 1.0)

        cx2 = width - ((t * 4.8) % width)
        cy2 = height * 0.38 + 60.0 * math.cos(t * 0.07)
        d2 = (xx - cx2) ** 2 + (yy - cy2) ** 2
        orb2 = np.exp(-d2 / (2.0 * 26.0 * 26.0))[..., None]
        frame = np.clip(frame + orb2 * np.array([0.10, 0.45, 0.55], dtype=np.float32), 0.0, 1.0)

        if low_light:
            # Subexposición severa + tinte frío nocturno + ruido de sensor ISO alto
            frame = frame * np.array([0.24, 0.26, 0.32], dtype=np.float32) + 0.02
            iso_noise = rng.normal(0.0, 0.022, size=frame.shape).astype(np.float32)
            frame = np.clip(frame + iso_noise, 0.0, 1.0)

        if low_quality:
            # Desenfoque + baja resolución simulada (downscale 2.5x y upscale) + grano
            pil_f = Image.fromarray(np.round(frame * 255.0).astype(np.uint8), mode="RGB")
            small = pil_f.resize((width // 3, height // 3), resample=Image.Resampling.BILINEAR)
            blurry = small.resize((width, height), resample=Image.Resampling.BILINEAR)
            frame = np.asarray(blurry, dtype=np.float32) / 255.0
            sensor_noise = rng.normal(0.0, 0.025, size=frame.shape).astype(np.float32)
            frame = np.clip(frame + sensor_noise, 0.0, 1.0)

        frames[t] = frame

    return frames


def _make_overlay_rgba(width: int = WIDTH, height: int = HEIGHT) -> Tuple[np.ndarray, np.ndarray]:
    """Crea una marca de agua realista (insignia + texto semitransparente)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Tarjeta semitransparente en zona centro-inferior/derecha
    x0, y0, x1, y1 = 170, 105, 470, 225
    draw.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=(240, 244, 255, 95))
    draw.ellipse([x0 + 18, y0 + 22, x0 + 94, y0 + 98], fill=(255, 95, 50, 130))
    draw.polygon(
        [(x0 + 46, y0 + 42), (x0 + 46, y0 + 78), (x0 + 76, y0 + 60)],
        fill=(255, 255, 255, 165),
    )

    try:
        font_lg = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except OSError:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    draw.text((x0 + 110, y0 + 34), "MUESTRA TV", fill=(255, 255, 255, 150), font=font_lg)
    draw.text((x0 + 112, y0 + 70), "MARCA DE PRUEBA", fill=(255, 215, 90, 135), font=font_sm)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr[..., :3], arr[..., 3]


def _encode_variant(
    frames_f32: np.ndarray,
    out_path: str,
    ffmpeg_video_args: List[str],
    fps: int = FPS,
) -> None:
    """Codifica frames + audio sintético con parámetros específicos de compresión o bitrate."""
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
        f"sine=frequency=330:duration={dur:.3f}",
        "-c:v",
        "libx264",
        *ffmpeg_video_args,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-shortest",
        out_path,
    ]
    subprocess.run(cmd, input=u8.tobytes(), check=True)


def _decode_frames(video_path: str, w: int = WIDTH, h: int = HEIGHT) -> np.ndarray:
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
    fb = w * h * 3
    n = len(res.stdout) // fb
    return np.frombuffer(res.stdout[: n * fb], dtype=np.uint8).reshape((n, h, w, 3))


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse < 1e-10:
        return 99.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def main() -> int:
    videos_dir = "test_videos"
    outputs_dir = "test_outputs"
    os.makedirs(videos_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    print("Generando escenas base y overlay de prueba...")
    bg_normal = _make_base_scene(low_light=False, low_quality=False, seed=42)
    bg_dark = _make_base_scene(low_light=True, low_quality=False, seed=43)
    bg_poor = _make_base_scene(low_light=False, low_quality=True, seed=44)

    fg_gt, alpha_gt = _make_overlay_rgba(WIDTH, HEIGHT)
    ov_mask = alpha_gt > 0.08

    # Guardar referencia exacta del overlay generado
    ref_rgba = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    ref_rgba[..., :3] = np.round(fg_gt * 255.0).astype(np.uint8)
    ref_rgba[..., 3] = np.round(alpha_gt * 255.0).astype(np.uint8)
    Image.fromarray(ref_rgba, mode="RGBA").save(os.path.join(videos_dir, "ground_truth_overlay.png"))

    cases: List[Dict[str, object]] = [
        {
            "name": "01_mala_iluminacion",
            "desc": "Mala iluminación (subexpuesto + ruido ISO)",
            "bg": bg_dark,
            "vargs": ["-crf", "22", "-preset", "medium"],
            "roi": None,
        },
        {
            "name": "02_mala_calidad",
            "desc": "Mala calidad (borroso + reescalado + ruido)",
            "bg": bg_poor,
            "vargs": ["-crf", "28", "-preset", "medium"],
            "roi": None,
        },
        {
            "name": "03_compresion_baja",
            "desc": "Baja compresión (CRF 12)",
            "bg": bg_normal,
            "vargs": ["-crf", "12", "-preset", "medium"],
            "roi": None,
        },
        {
            "name": "04_compresion_media",
            "desc": "Compresión media (CRF 26)",
            "bg": bg_normal,
            "vargs": ["-crf", "26", "-preset", "medium"],
            "roi": None,
        },
        {
            "name": "05_compresion_alta",
            "desc": "Alta compresión (CRF 38)",
            "bg": bg_normal,
            "vargs": ["-crf", "38", "-preset", "medium"],
            "roi": None,
        },
        {
            "name": "06_bitrate_bajo",
            "desc": "Bitrate bajo (150 kbps)",
            "bg": bg_normal,
            "vargs": ["-b:v", "150k", "-maxrate", "150k", "-bufsize", "300k"],
            "roi": None,
        },
        {
            "name": "07_bitrate_medio",
            "desc": "Bitrate medio (800 kbps)",
            "bg": bg_normal,
            "vargs": ["-b:v", "800k", "-maxrate", "800k", "-bufsize", "1600k"],
            "roi": None,
        },
        {
            "name": "08_bitrate_alto",
            "desc": "Bitrate alto (4000 kbps)",
            "bg": bg_normal,
            "vargs": ["-b:v", "4000k", "-maxrate", "4000k", "-bufsize", "8000k"],
            "roi": None,
        },
    ]

    summary_rows = []
    for case in cases:
        name = str(case["name"])
        desc = str(case["desc"])
        bg = case["bg"]
        assert isinstance(bg, np.ndarray)
        vargs = list(case["vargs"])  # type: ignore[arg-type]
        roi = case["roi"]

        comp = alpha_gt[None, ..., None] * fg_gt[None, ...] + (
            1.0 - alpha_gt[None, ..., None]
        ) * bg

        in_path = os.path.join(videos_dir, f"{name}.mp4")
        out_dir = os.path.join(outputs_dir, name)
        print(f"\n=== {name}: {desc} ===")
        _encode_variant(comp, in_path, vargs)

        size_kb = os.path.getsize(in_path) / 1024.0
        t0 = time.perf_counter()
        cli_args = [in_path, "-o", out_dir, "--samples", "90", "--preview", "--crf", "16"]
        if roi is not None:
            cli_args += ["--roi", str(roi)]

        rc = unmask_main(cli_args)
        elapsed = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"unmask falló en {name} con código {rc}")

        clean_path = os.path.join(out_dir, "clean_background.mp4")
        overlay_path = os.path.join(out_dir, "overlay.png")

        rec_u8 = _decode_frames(clean_path)
        comp_u8 = _decode_frames(in_path)
        bg_u8 = np.round(bg * 255.0).astype(np.uint8)
        n_cmp = min(len(rec_u8), len(comp_u8), len(bg_u8))

        psnr_before = _psnr(comp_u8[:n_cmp][:, ov_mask], bg_u8[:n_cmp][:, ov_mask])
        psnr_after = _psnr(rec_u8[:n_cmp][:, ov_mask], bg_u8[:n_cmp][:, ov_mask])

        ext_rgba = np.asarray(Image.open(overlay_path).convert("RGBA"), dtype=np.float32) / 255.0
        alpha_mae = float(np.mean(np.abs(ext_rgba[ov_mask, 3] - alpha_gt[ov_mask])))
        fg_mae = float(np.mean(np.abs(ext_rgba[ov_mask, :3] - fg_gt[ov_mask])))

        info_out = probe_video(clean_path)
        summary_rows.append(
            {
                "name": name,
                "desc": desc,
                "size_kb": size_kb,
                "psnr_before": psnr_before,
                "psnr_after": psnr_after,
                "delta_psnr": psnr_after - psnr_before,
                "alpha_mae": alpha_mae,
                "fg_mae": fg_mae,
                "audio": info_out.has_audio,
                "elapsed": elapsed,
            }
        )

    print("\n" + "=" * 96)
    print(
        f"{'Caso':<22} {'Tamaño':>8} {'PSNR ant':>9} {'PSNR des':>9} {'Mejora':>8} "
        f"{'MAE α':>7} {'MAE RGB':>8} {'Tiempo':>7}"
    )
    print("-" * 96)
    for r in summary_rows:
        print(
            f"{r['name']:<22} {r['size_kb']:>6.1f}KB {r['psnr_before']:>7.2f}dB "
            f"{r['psnr_after']:>7.2f}dB {r['delta_psnr']:>+6.2f}dB "
            f"{r['alpha_mae']:>7.3f} {r['fg_mae']:>8.3f} {r['elapsed']:>6.1f}s"
        )
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

