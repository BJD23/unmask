#!/usr/bin/env python3
"""CLI para separar un overlay estático semitransparente de un video en movimiento.

Produce:
  1. clean_background.mp4  -> Video con la capa superpuesta eliminada (conservando audio).
  2. overlay.png           -> Imagen RGBA de la capa superpuesta extraída (resolución completa).
  3. overlay_cropped.png   -> Imagen RGBA recortada al área activa de la superposición.
  4. alpha_mask.png        -> Mapa de opacidad estimado (escala de grises).
  5. comparison.mp4        -> (Opcional, --preview) Comparación lado a lado.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from unmask_core import (
    estimate_overlay,
    probe_video,
    reconstruct_video,
    sample_frames,
    save_overlay_outputs,
)


def parse_roi(roi_str: str) -> Tuple[int, int, int, int]:
    parts = [p.strip() for p in roi_str.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "El formato de --roi debe ser X,Y,ANCHO,ALTO (ej: 40,30,300,120)."
        )
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Los valores de --roi deben ser enteros.") from exc
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("ANCHO y ALTO en --roi deben ser positivos.")
    return (x, y, w, h)


def load_mask_image(mask_path: str, width: int, height: int) -> np.ndarray:
    if not os.path.isfile(mask_path):
        raise FileNotFoundError(f"No existe el archivo de máscara: {mask_path}")
    img = Image.open(mask_path).convert("L")
    if img.size != (width, height):
        img = img.resize((width, height), resample=Image.Resampling.NEAREST)
    arr = np.asarray(img, dtype=np.uint8)
    return arr > 127


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unmask",
        description=(
            "Separa una imagen o marca de agua estática semitransparente superpuesta "
            "sobre un video en movimiento, generando el video de fondo limpio y la capa "
            "superpuesta en PNG RGBA."
        ),
    )
    parser.add_argument("input", help="Ruta al video de entrada (ej. video.mp4)")
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Carpeta de salida (por defecto: ./output_<nombre_video>)",
    )
    parser.add_argument(
        "--roi",
        type=parse_roi,
        default=None,
        help="Región aproximada del overlay: X,Y,ANCHO,ALTO (mejora precisión y velocidad)",
    )
    parser.add_argument(
        "--mask",
        default=None,
        help="Imagen de máscara binaria (blanco = región del overlay, negro = fondo limpio)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=120,
        help="Número de fotogramas muestreados para estimar la capa (por defecto: 120)",
    )
    parser.add_argument(
        "--max-alpha",
        type=float,
        default=0.94,
        help="Opacidad máxima permitida (0.0-0.98) para evitar amplificar ruido (por defecto: 0.94)",
    )
    parser.add_argument(
        "--alpha-threshold",
        type=float,
        default=0.025,
        help="Umbral mínimo de opacidad para considerar un píxel como overlay (por defecto: 0.025)",
    )
    parser.add_argument(
        "--fixed-alpha",
        type=float,
        default=None,
        help="Opcional: si conoces la opacidad exacta (ej. 0.40), úsala directamente",
    )
    parser.add_argument(
        "--full-screen",
        action="store_true",
        help="Activa el modo pantalla completa cuando el overlay cubre el 100%% del cuadro",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=16,
        help="Calidad H.264 del video limpio (menor = más calidad, por defecto: 16)",
    )
    parser.add_argument(
        "--preset",
        default="medium",
        choices=["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"],
        help="Preset de compresión x264 (por defecto: medium)",
    )
    parser.add_argument(
        "--format",
        default="mp4",
        choices=["mp4", "mkv", "mov"],
        help="Contenedor de salida para el video limpio (por defecto: mp4)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Generar además comparison.mp4 (Original | Fondo limpio | Capa extraída)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            print(f"Error: no se encontró '{binary}' en el PATH.", file=sys.stderr)
            return 1

    if not os.path.isfile(args.input):
        print(f"Error: no se encontró el archivo de entrada '{args.input}'.", file=sys.stderr)
        return 1

    if not (0.05 <= args.max_alpha <= 0.98):
        print("Error: --max-alpha debe estar entre 0.05 y 0.98.", file=sys.stderr)
        return 1

    if args.fixed_alpha is not None and not (0.01 <= args.fixed_alpha <= 0.98):
        print("Error: --fixed-alpha debe estar entre 0.01 y 0.98.", file=sys.stderr)
        return 1

    base_name = os.path.splitext(os.path.basename(args.input))[0]
    out_dir = args.output_dir or f"output_{base_name}"
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/4] Analizando metadatos de '{args.input}'...")
    try:
        info = probe_video(args.input)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(
        f"      Resolución: {info.width}x{info.height} | FPS: {info.fps:.2f} | "
        f"Duración: {info.duration:.2f}s | Audio: {'sí' if info.has_audio else 'no'}"
    )

    user_mask = None
    if args.mask is not None:
        user_mask = load_mask_image(args.mask, info.width, info.height)

    print(f"[2/4] Muestreando hasta {args.samples} fotogramas para estimación...")
    frames = sample_frames(args.input, info, num_samples=args.samples)
    print(f"      Fotogramas muestreados: {len(frames)}")

    print("[3/4] Separando capa superpuesta (alpha y color)...")
    estimate = estimate_overlay(
        frames=frames,
        roi=args.roi,
        user_mask=user_mask,
        max_alpha=args.max_alpha,
        alpha_threshold=args.alpha_threshold,
        fixed_alpha=args.fixed_alpha,
        full_screen=args.full_screen,
        progress_cb=lambda msg: print(f"      {msg}"),
    )

    x0, y0, x1, y1 = estimate.bbox
    active_alphas = estimate.alpha[estimate.support_mask]
    mean_alpha = float(active_alphas.mean()) if active_alphas.size else 0.0
    max_est_alpha = float(active_alphas.max()) if active_alphas.size else 0.0
    print(
        f"      Región detectada: x={x0}..{x1}, y={y0}..{y1} ({x1 - x0}x{y1 - y0} px) | "
        f"alpha medio={mean_alpha:.2f}, máx={max_est_alpha:.2f}"
    )

    overlay_path = os.path.join(out_dir, "overlay.png")
    cropped_path = os.path.join(out_dir, "overlay_cropped.png")
    mask_path = os.path.join(out_dir, "alpha_mask.png")
    save_overlay_outputs(
        estimate,
        overlay_path=overlay_path,
        cropped_overlay_path=cropped_path,
        alpha_mask_path=mask_path,
    )

    clean_video_path = os.path.join(out_dir, f"clean_background.{args.format}")
    preview_path = os.path.join(out_dir, "comparison.mp4") if args.preview else None

    print("[4/4] Reconstruyendo video de fondo limpio (conservando audio)...")
    last_reported = [0]

    def _on_frames(count: int) -> None:
        if count - last_reported[0] >= 100:
            last_reported[0] = count
            print(f"      Procesados {count} fotogramas...")

    total_frames = reconstruct_video(
        input_path=args.input,
        output_path=clean_video_path,
        info=info,
        estimate=estimate,
        crf=args.crf,
        preset=args.preset,
        preview_path=preview_path,
        progress_cb=_on_frames,
    )

    print("\nProceso completado:")
    print(f"  - Video fondo limpio : {clean_video_path} ({total_frames} fotogramas)")
    print(f"  - Overlay RGBA       : {overlay_path}")
    print(f"  - Overlay recortado  : {cropped_path}")
    print(f"  - Máscara alpha      : {mask_path}")
    if preview_path:
        print(f"  - Comparación visual : {preview_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

