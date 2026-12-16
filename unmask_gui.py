#!/usr/bin/env python3
"""Interfaz de escritorio estilo herramienta forense para UNMASK (PySide6 / Qt6).

Permite inspeccionar evidencia de video, verificar integridad SHA-256, seleccionar
regiones (ROI) interactivamente, ejecutar la separación de overlays semitransparentes
y analizar cuadro a cuadro los resultados (vista cuádruple, cortina split-screen,
capa RGBA y mapa térmico alpha), además de exportar un reporte de cadena de custodia.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
from typing import Dict, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPoint, QRect, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from unmask_core import (
    OverlayEstimate,
    VideoInfo,
    compute_file_sha256,
    estimate_overlay,
    extract_frame_at,
    invert_single_frame,
    probe_video,
    reconstruct_video,
    render_alpha_heatmap,
    sample_frames,
    save_overlay_outputs,
)


FORENSIC_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0B0F14;
    color: #DCE4EE;
    font-family: -apple-system, "SF Pro Text", "Helvetica Neue", sans-serif;
    font-size: 12px;
}
QGroupBox {
    background-color: #111822;
    border: 1px solid #202C3B;
    border-radius: 6px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #7DD3FC;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    background-color: #0B0F14;
    color: #00D4AA;
    font-size: 11px;
    letter-spacing: 0.6px;
}
QFrame#HeaderBar {
    background-color: #0F151E;
    border-bottom: 1px solid #1E293B;
}
QFrame#ToolbarStrip {
    background-color: #111822;
    border: 1px solid #202C3B;
    border-radius: 6px;
}
QLabel#BrandTitle {
    color: #00D4AA;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 1.2px;
}
QLabel#BrandSub {
    color: #64748B;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 10px;
}
QLabel.MonoValue {
    font-family: "SF Mono", "Menlo", monospace;
    color: #E2E8F0;
    font-size: 11px;
}
QLabel.HashValue {
    font-family: "SF Mono", "Menlo", monospace;
    color: #22D3EE;
    font-size: 10px;
}
QPushButton {
    background-color: #182230;
    border: 1px solid #2A3A4E;
    border-radius: 4px;
    padding: 5px 10px;
    color: #E2E8F0;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #213044;
    border-color: #00D4AA;
}
QPushButton:pressed {
    background-color: #132A2E;
}
QPushButton:disabled {
    color: #475569;
    border-color: #1A2330;
    background-color: #0F141C;
}
QPushButton#PrimaryRun {
    background-color: #064E3B;
    border: 1px solid #00D4AA;
    color: #ECFDF5;
    font-weight: 700;
    padding: 8px 14px;
    letter-spacing: 0.5px;
}
QPushButton#PrimaryRun:hover {
    background-color: #047857;
}
QPushButton#PrimaryRun:disabled {
    background-color: #132024;
    border-color: #1F353A;
    color: #475569;
}
QPushButton:checked {
    background-color: #0F3B3A;
    border-color: #00D4AA;
    color: #5EEAD4;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #0B1017;
    border: 1px solid #243244;
    border-radius: 4px;
    padding: 3px 6px;
    color: #E2E8F0;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 11px;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #00D4AA;
}
QPlainTextEdit#AuditConsole {
    background-color: #070A0E;
    border: 1px solid #1E293B;
    border-radius: 4px;
    color: #94A3B8;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 11px;
    selection-background-color: #0F766E;
}
QProgressBar {
    background-color: #0B1017;
    border: 1px solid #202C3B;
    border-radius: 4px;
    height: 14px;
    text-align: center;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 10px;
    color: #E2E8F0;
}
QProgressBar::chunk {
    background-color: #00D4AA;
    border-radius: 3px;
}
QSlider::groove:horizontal {
    height: 5px;
    background: #1E293B;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #00D4AA;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
"""


def _np_rgb_to_qimage(arr: np.ndarray) -> QImage:
    """Convert contiguous uint8 (H, W, 3) array to QImage copy."""
    arr_c = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr_c.shape
    qimg = QImage(arr_c.data, w, h, w * 3, QImage.Format.Format_RGB888)
    return qimg.copy()


def _compose_checkerboard_overlay(estimate: OverlayEstimate) -> np.ndarray:
    """Render RGBA overlay onto a dark forensic checkerboard (H, W, 3) uint8."""
    h, w = estimate.alpha.shape
    yy, xx = np.indices((h, w))
    cell = max(8, min(20, max(h, w) // 48))
    chk = (((yy // cell) + (xx // cell)) % 2 == 0).astype(np.float32)
    bg = np.where(chk[..., None] > 0.5, 0.24, 0.14).astype(np.float32)
    vis = np.clip(
        estimate.premultiplied_fg + (1.0 - estimate.alpha[..., None]) * bg,
        0.0,
        1.0,
    )
    return np.round(vis * 255.0).astype(np.uint8)


class ProbeWorker(QThread):
    """Carga metadatos, hash SHA-256 y primer fotograma sin bloquear la UI."""

    finished_ok = Signal(object, str, object)  # VideoInfo, sha256, frame0_u8
    failed = Signal(str)

    def __init__(self, video_path: str) -> None:
        super().__init__()
        self.video_path = video_path

    def run(self) -> None:
        try:
            info = probe_video(self.video_path)
            sha = compute_file_sha256(self.video_path)
            frame0 = extract_frame_at(self.video_path, info, 0)
            self.finished_ok.emit(info, sha, frame0)
        except Exception as exc:
            self.failed.emit(str(exc))


class SeparationWorker(QThread):
    """Ejecuta estimación de overlay y reconstrucción completa en segundo plano."""

    log_msg = Signal(str)
    progress_val = Signal(int, str)
    estimate_ready = Signal(object)  # OverlayEstimate
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        input_path: str,
        out_dir: str,
        info: VideoInfo,
        roi: Optional[Tuple[int, int, int, int]],
        user_mask: Optional[np.ndarray],
        samples: int,
        max_alpha: float,
        alpha_threshold: float,
        fixed_alpha: Optional[float],
        full_screen: bool,
        crf: int,
        out_format: str,
        gen_preview: bool,
    ) -> None:
        super().__init__()
        self.input_path = input_path
        self.out_dir = out_dir
        self.info = info
        self.roi = roi
        self.user_mask = user_mask
        self.samples = samples
        self.max_alpha = max_alpha
        self.alpha_threshold = alpha_threshold
        self.fixed_alpha = fixed_alpha
        self.full_screen = full_screen
        self.crf = crf
        self.out_format = out_format
        self.gen_preview = gen_preview

    def run(self) -> None:
        try:
            os.makedirs(self.out_dir, exist_ok=True)
            self.progress_val.emit(8, "Muestreando fotogramas...")
            self.log_msg.emit(f"Muestreando hasta {self.samples} fotogramas distribuidos...")
            frames = sample_frames(self.input_path, self.info, num_samples=self.samples)
            self.log_msg.emit(f"Fotogramas muestreados: {len(frames)}")

            self.progress_val.emit(28, "Estimando capa superpuesta...")
            estimate = estimate_overlay(
                frames=frames,
                roi=self.roi,
                user_mask=self.user_mask,
                max_alpha=self.max_alpha,
                alpha_threshold=self.alpha_threshold,
                fixed_alpha=self.fixed_alpha,
                full_screen=self.full_screen,
                progress_cb=lambda msg: self.log_msg.emit(msg),
            )
            self.estimate_ready.emit(estimate)

            x0, y0, x1, y1 = estimate.bbox
            act = estimate.alpha[estimate.support_mask]
            mean_a = float(act.mean()) if act.size else 0.0
            max_a = float(act.max()) if act.size else 0.0
            self.log_msg.emit(
                f"Región activa: x={x0}..{x1}, y={y0}..{y1} ({x1 - x0}x{y1 - y0} px) | "
                f"α medio={mean_a:.3f}, α máx={max_a:.3f}"
            )

            self.progress_val.emit(45, "Exportando PNG RGBA y máscara...")
            overlay_path = os.path.join(self.out_dir, "overlay.png")
            cropped_path = os.path.join(self.out_dir, "overlay_cropped.png")
            alpha_path = os.path.join(self.out_dir, "alpha_mask.png")
            save_overlay_outputs(estimate, overlay_path, cropped_path, alpha_path)

            clean_path = os.path.join(self.out_dir, f"clean_background.{self.out_format}")
            preview_path = os.path.join(self.out_dir, "comparison.mp4") if self.gen_preview else None

            self.progress_val.emit(50, "Reconstruyendo secuencia completa...")
            total_expected = max(1, self.info.nb_frames)

            def _on_prog(count: int) -> None:
                pct = min(96, 50 + int(46.0 * count / total_expected))
                self.progress_val.emit(pct, f"Reconstruyendo cuadro {count}/{total_expected}...")

            total_frames = reconstruct_video(
                input_path=self.input_path,
                output_path=clean_path,
                info=self.info,
                estimate=estimate,
                crf=self.crf,
                preset="medium",
                preview_path=preview_path,
                progress_cb=_on_prog,
            )

            self.progress_val.emit(98, "Calculando hashes SHA-256 de salida...")
            hashes = {
                "clean_background": compute_file_sha256(clean_path),
                "overlay_rgba": compute_file_sha256(overlay_path),
                "alpha_mask": compute_file_sha256(alpha_path),
            }
            if preview_path and os.path.isfile(preview_path):
                hashes["comparison"] = compute_file_sha256(preview_path)

            self.progress_val.emit(100, "Análisis completado")
            self.finished_ok.emit(
                {
                    "out_dir": self.out_dir,
                    "clean_path": clean_path,
                    "overlay_path": overlay_path,
                    "cropped_path": cropped_path,
                    "alpha_path": alpha_path,
                    "preview_path": preview_path,
                    "total_frames": total_frames,
                    "bbox": estimate.bbox,
                    "mean_alpha": mean_a,
                    "max_alpha": max_a,
                    "hashes": hashes,
                }
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class ForensicCanvas(QWidget):
    """Visor forense multi-modo con dibujo de ROI y cortina interactiva split-screen."""

    roi_drawn = Signal(int, int, int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(640, 380)
        self.setMouseTracking(True)

        self.view_mode = "quad"  # quad | split | single_orig | single_clean | single_overlay | single_alpha
        self.roi_draw_enabled = False
        self.roi_box: Optional[Tuple[int, int, int, int]] = None
        self.detected_bbox: Optional[Tuple[int, int, int, int]] = None

        self.orig_img: Optional[QImage] = None
        self.clean_img: Optional[QImage] = None
        self.overlay_img: Optional[QImage] = None
        self.alpha_img: Optional[QImage] = None
        self.video_size: Tuple[int, int] = (0, 0)

        self.split_pos = 0.50
        self._dragging_split = False
        self._dragging_roi = False
        self._roi_start_px: Optional[Tuple[int, int]] = None
        self._roi_curr_px: Optional[Tuple[int, int]] = None
        self._single_img_rect = QRect()
        self._hover_px: Optional[Tuple[int, int]] = None

    def set_frames(
        self,
        orig: Optional[np.ndarray],
        clean: Optional[np.ndarray],
        overlay_vis: Optional[np.ndarray],
        alpha_heat: Optional[np.ndarray],
    ) -> None:
        self.orig_img = _np_rgb_to_qimage(orig) if orig is not None else None
        self.clean_img = _np_rgb_to_qimage(clean) if clean is not None else None
        if overlay_vis is not None:
            self.overlay_img = _np_rgb_to_qimage(overlay_vis)
        if alpha_heat is not None:
            self.alpha_img = _np_rgb_to_qimage(alpha_heat)
        if orig is not None:
            self.video_size = (orig.shape[1], orig.shape[0])
        self.update()

    def clear_all(self) -> None:
        self.orig_img = None
        self.clean_img = None
        self.overlay_img = None
        self.alpha_img = None
        self.video_size = (0, 0)
        self.roi_box = None
        self.detected_bbox = None
        self.update()

    def _fit_rect(self, box: QRect, img_w: int, img_h: int) -> QRect:
        if img_w <= 0 or img_h <= 0 or box.width() <= 0 or box.height() <= 0:
            return QRect()
        scale = min(box.width() / img_w, box.height() / img_h)
        dw = max(1, int(round(img_w * scale)))
        dh = max(1, int(round(img_h * scale)))
        x = box.x() + (box.width() - dw) // 2
        y = box.y() + (box.height() - dh) // 2
        return QRect(x, y, dw, dh)

    def _widget_to_video_px(self, pos: QPoint) -> Optional[Tuple[int, int]]:
        vw, vh = self.video_size
        r = self._single_img_rect
        if vw <= 0 or vh <= 0 or r.isNull() or r.width() <= 0 or r.height() <= 0:
            return None
        nx = (pos.x() - r.x()) / float(r.width())
        ny = (pos.y() - r.y()) / float(r.height())
        px = max(0, min(vw - 1, int(round(nx * vw))))
        py = max(0, min(vh - 1, int(round(ny * vh))))
        return (px, py)

    def _draw_panel(
        self,
        painter: QPainter,
        rect: QRect,
        title: str,
        img: Optional[QImage],
        accent: QColor,
        draw_boxes: bool = False,
        placeholder: str = "SIN DATOS",
    ) -> QRect:
        painter.fillRect(rect, QColor("#0D131C"))
        painter.setPen(QPen(QColor("#1F2B3B"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        header_h = 22
        hdr = QRect(rect.x(), rect.y(), rect.width(), header_h)
        painter.fillRect(hdr, QColor("#121B27"))
        painter.setPen(accent)
        painter.setFont(QFont("Menlo", 10, QFont.Weight.Bold))
        painter.drawText(hdr.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter, title)

        body = rect.adjusted(4, header_h + 4, -4, -4)
        if img is None:
            painter.setPen(QColor("#475569"))
            painter.setFont(QFont("Menlo", 11))
            painter.drawText(body, Qt.AlignmentFlag.AlignCenter, placeholder)
            return QRect()

        target = self._fit_rect(body, img.width(), img.height())
        painter.drawImage(target, img)

        if draw_boxes:
            self._draw_roi_overlays(painter, target, img.width(), img.height())
        return target

    def _draw_roi_overlays(self, painter: QPainter, target: QRect, vw: int, vh: int) -> None:
        if vw <= 0 or vh <= 0:
            return
        sx = target.width() / float(vw)
        sy = target.height() / float(vh)

        if self.detected_bbox is not None:
            x0, y0, x1, y1 = self.detected_bbox
            if x1 > x0 and y1 > y0:
                dr = QRect(
                    target.x() + int(round(x0 * sx)),
                    target.y() + int(round(y0 * sy)),
                    max(2, int(round((x1 - x0) * sx))),
                    max(2, int(round((y1 - y0) * sy))),
                )
                painter.setPen(QPen(QColor("#F59E0B"), 1.5, Qt.PenStyle.DashLine))
                painter.drawRect(dr)

        active_roi = self.roi_box
        if self._dragging_roi and self._roi_start_px and self._roi_curr_px:
            ax0, ay0 = self._roi_start_px
            ax1, ay1 = self._roi_curr_px
            lx, rx = min(ax0, ax1), max(ax0, ax1)
            ty, by = min(ay0, ay1), max(ay0, ay1)
            active_roi = (lx, ty, max(1, rx - lx), max(1, by - ty))

        if active_roi is not None:
            rx, ry, rw, rh = active_roi
            rr = QRect(
                target.x() + int(round(rx * sx)),
                target.y() + int(round(ry * sy)),
                max(2, int(round(rw * sx))),
                max(2, int(round(rh * sy))),
            )
            painter.fillRect(rr, QColor(0, 212, 170, 28))
            painter.setPen(QPen(QColor("#00D4AA"), 2))
            painter.drawRect(rr)
            painter.setFont(QFont("Menlo", 9, QFont.Weight.Bold))
            painter.setPen(QColor("#00D4AA"))
            painter.drawText(rr.x() + 4, max(target.y() + 12, rr.y() - 4), f"ROI {rx},{ry} {rw}x{rh}")

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#080C11"))

        if self.orig_img is None:
            painter.setPen(QPen(QColor("#1E293B"), 1, Qt.PenStyle.DashLine))
            painter.drawRect(self.rect().adjusted(14, 14, -14, -14))
            painter.setPen(QColor("#64748B"))
            painter.setFont(QFont("Menlo", 12, QFont.Weight.Bold))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "ARRASTRA UN VIDEO AQUÍ O PULSA 'ABRIR EVIDENCIA'\n\n"
                "[ VISTA CUÁDRUPLE · CORTINA SPLIT-SCREEN · TERMOGRAFÍA ALPHA ]",
            )
            return

        w = self.width()
        h = self.height()
        gap = 6

        if self.view_mode == "quad":
            pw = (w - gap * 3) // 2
            ph = (h - gap * 3) // 2
            r1 = QRect(gap, gap, pw, ph)
            r2 = QRect(gap * 2 + pw, gap, pw, ph)
            r3 = QRect(gap, gap * 2 + ph, pw, ph)
            r4 = QRect(gap * 2 + pw, gap * 2 + ph, pw, ph)
            self._single_img_rect = self._draw_panel(
                painter, r1, "[01] EVIDENCIA ORIGINAL", self.orig_img, QColor("#38BDF8"), draw_boxes=True
            )
            self._draw_panel(
                painter,
                r2,
                "[02] FONDO RECUPERADO",
                self.clean_img,
                QColor("#00D4AA"),
                placeholder="EJECUTA SEPARACIÓN PARA PREVISUALIZAR",
            )
            self._draw_panel(
                painter,
                r3,
                "[03] CAPA EXTRAÍDA (RGBA)",
                self.overlay_img,
                QColor("#A78BFA"),
                placeholder="CAPA ESTÁTICA PENDIENTE",
            )
            self._draw_panel(
                painter,
                r4,
                "[04] TERMOGRAFÍA ALPHA (0.00 -> 1.00)",
                self.alpha_img,
                QColor("#F59E0B"),
                placeholder="MAPA ALPHA PENDIENTE",
            )
        elif self.view_mode == "split":
            outer = self.rect().adjusted(6, 6, -6, -6)
            painter.fillRect(outer, QColor("#0D131C"))
            painter.setPen(QPen(QColor("#1F2B3B"), 1))
            painter.drawRect(outer)
            hdr = QRect(outer.x(), outer.y(), outer.width(), 24)
            painter.fillRect(hdr, QColor("#121B27"))
            painter.setFont(QFont("Menlo", 10, QFont.Weight.Bold))
            painter.setPen(QColor("#38BDF8"))
            painter.drawText(hdr.adjusted(10, 0, -10, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "IZQ: ORIGINAL")
            painter.setPen(QColor("#00D4AA"))
            painter.drawText(
                hdr.adjusted(10, 0, -10, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"DER: FONDO RECUPERADO ({int(self.split_pos * 100)}%)",
            )
            body = outer.adjusted(6, 30, -6, -6)
            target = self._fit_rect(body, self.orig_img.width(), self.orig_img.height())
            self._single_img_rect = target

            if self.clean_img is not None:
                split_x = target.x() + int(round(target.width() * self.split_pos))
                painter.save()
                painter.setClipRect(QRect(target.x(), target.y(), split_x - target.x(), target.height()))
                painter.drawImage(target, self.orig_img)
                painter.restore()

                painter.save()
                painter.setClipRect(QRect(split_x, target.y(), target.right() - split_x + 1, target.height()))
                painter.drawImage(target, self.clean_img)
                painter.restore()

                painter.setPen(QPen(QColor("#00D4AA"), 2))
                painter.drawLine(split_x, target.y(), split_x, target.bottom())
                handle = QRect(split_x - 7, target.center().y() - 14, 14, 28)
                painter.fillRect(handle, QColor("#0F172A"))
                painter.drawRect(handle)
            else:
                painter.drawImage(target, self.orig_img)
        else:
            mode_map = {
                "single_orig": ("[EVIDENCIA ORIGINAL — ARRASTRA PARA DEFINIR ROI]", self.orig_img, QColor("#38BDF8"), True),
                "single_clean": ("[FONDO RECUPERADO]", self.clean_img, QColor("#00D4AA"), False),
                "single_overlay": ("[CAPA EXTRAÍDA RGBA]", self.overlay_img, QColor("#A78BFA"), False),
                "single_alpha": ("[TERMOGRAFÍA DE OPACIDAD ALPHA]", self.alpha_img, QColor("#F59E0B"), False),
            }
            title, img, accent, boxes = mode_map.get(
                self.view_mode, ("[EVIDENCIA]", self.orig_img, QColor("#38BDF8"), True)
            )
            self._single_img_rect = self._draw_panel(
                painter, self.rect().adjusted(6, 6, -6, -6), title, img, accent, draw_boxes=boxes
            )

        if self.roi_draw_enabled and self._hover_px is not None and self.view_mode in {"single_orig", "quad"}:
            hx, hy = self._hover_px
            painter.setFont(QFont("Menlo", 10, QFont.Weight.Bold))
            painter.setPen(QColor("#00D4AA"))
            painter.drawText(16, self.height() - 14, f"CURSOR PX: ({hx}, {hy})")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.view_mode == "split" and not self._single_img_rect.isNull():
            self._dragging_split = True
            self._update_split(event.position().toPoint())
            return
        if self.roi_draw_enabled and self.view_mode in {"single_orig", "quad"}:
            px = self._widget_to_video_px(event.position().toPoint())
            if px is not None:
                self._dragging_roi = True
                self._roi_start_px = px
                self._roi_curr_px = px
                self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pt = event.position().toPoint()
        if self._dragging_split:
            self._update_split(pt)
            return
        px = self._widget_to_video_px(pt)
        self._hover_px = px
        if self._dragging_roi and px is not None:
            self._roi_curr_px = px
        if self.roi_draw_enabled or self._dragging_roi:
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._dragging_split:
            self._dragging_split = False
            return
        if self._dragging_roi and self._roi_start_px and self._roi_curr_px:
            self._dragging_roi = False
            x0, y0 = self._roi_start_px
            x1, y1 = self._roi_curr_px
            lx, rx = min(x0, x1), max(x0, x1)
            ty, by = min(y0, y1), max(y0, y1)
            w = rx - lx
            h = by - ty
            if w >= 8 and h >= 8:
                self.roi_box = (lx, ty, w, h)
                self.roi_drawn.emit(lx, ty, w, h)
            self.update()

    def _update_split(self, pt: QPoint) -> None:
        r = self._single_img_rect
        if r.width() <= 0:
            return
        self.split_pos = max(0.02, min(0.98, (pt.x() - r.x()) / float(r.width())))
        self.update()


class UnmaskForensicWindow(QMainWindow):
    """Ventana principal de estación forense UNMASK."""

    def __init__(self, initial_video: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("UNMASK // Estación Forense de Separación de Overlays")
        self.resize(1380, 880)
        self.setAcceptDrops(True)

        self.video_path: Optional[str] = None
        self.video_info: Optional[VideoInfo] = None
        self.input_sha256: str = ""
        self.estimate: Optional[OverlayEstimate] = None
        self.overlay_vis_u8: Optional[np.ndarray] = None
        self.alpha_heat_u8: Optional[np.ndarray] = None
        self.last_results: Optional[dict] = None
        self.mask_path: Optional[str] = None

        self.frame_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.current_frame_idx = 0
        self.playback_timer = QTimer(self)
        self.playback_timer.timeout.connect(self._advance_playback)

        self._probe_worker: Optional[ProbeWorker] = None
        self._sep_worker: Optional[SeparationWorker] = None

        self._build_ui()
        self.setStyleSheet(FORENSIC_STYLESHEET)
        self._log("Estación forense inicializada. Carga un archivo de evidencia para comenzar.")

        if initial_video and os.path.isfile(initial_video):
            self.load_video(initial_video)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # Header Bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(48)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(10, 4, 10, 4)

        title_col = QVBoxLayout()
        title_col.setSpacing(0)
        lbl_title = QLabel("UNMASK // FORENSIC LAYER SEPARATOR")
        lbl_title.setObjectName("BrandTitle")
        lbl_sub = QLabel("ALPHA-COMPOSITING INVERSION & POISSON RECONSTRUCTION WORKSTATION")
        lbl_sub.setObjectName("BrandSub")
        title_col.addWidget(lbl_title)
        title_col.addWidget(lbl_sub)
        hl.addLayout(title_col)
        hl.addStretch(1)

        self.btn_open = QPushButton("Abrir Evidencia...")
        self.btn_open.clicked.connect(self._choose_video)
        self.btn_out_dir = QPushButton("Carpeta Salida...")
        self.btn_out_dir.clicked.connect(self._choose_output_dir)
        self.btn_export_report = QPushButton("Exportar Reporte Forense")
        self.btn_export_report.setEnabled(False)
        self.btn_export_report.clicked.connect(self._export_forensic_report)
        hl.addWidget(self.btn_open)
        hl.addWidget(self.btn_out_dir)
        hl.addWidget(self.btn_export_report)
        main_layout.addWidget(header)

        # Vertical splitter: (Left Dock + Center Canvas) / Bottom Audit Console
        v_split = QSplitter(Qt.Orientation.Vertical)
        h_split = QSplitter(Qt.Orientation.Horizontal)

        # === LEFT DOCK ===
        left_panel = QWidget()
        left_panel.setFixedWidth(355)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)

        # 1) Evidence Telemetry Box
        ev_box = QGroupBox("01 // TELEMETRÍA DE EVIDENCIA")
        ev_form = QFormLayout(ev_box)
        ev_form.setSpacing(4)
        self.lbl_file = QLabel("—")
        self.lbl_file.setProperty("class", "MonoValue")
        self.lbl_res = QLabel("—")
        self.lbl_res.setProperty("class", "MonoValue")
        self.lbl_fps = QLabel("—")
        self.lbl_fps.setProperty("class", "MonoValue")
        self.lbl_dur = QLabel("—")
        self.lbl_dur.setProperty("class", "MonoValue")
        self.lbl_audio = QLabel("—")
        self.lbl_audio.setProperty("class", "MonoValue")
        self.lbl_sha = QLabel("—")
        self.lbl_sha.setProperty("class", "HashValue")
        self.lbl_sha.setWordWrap(True)
        ev_form.addRow("Archivo:", self.lbl_file)
        ev_form.addRow("Resolución:", self.lbl_res)
        ev_form.addRow("FPS / Cuadros:", self.lbl_fps)
        ev_form.addRow("Duración / Tam:", self.lbl_dur)
        ev_form.addRow("Audio:", self.lbl_audio)
        ev_form.addRow("SHA-256:", self.lbl_sha)
        left_layout.addWidget(ev_box)

        # 2) Operation Mode & ROI
        mode_box = QGroupBox("02 // MODO DE SEPARACIÓN Y ROI")
        mode_lay = QVBoxLayout(mode_box)
        mode_lay.setSpacing(5)

        self.mode_group = QButtonGroup(self)
        self.rb_auto = QRadioButton("Detección Automática (Bordes + Varianza)")
        self.rb_roi = QRadioButton("Región Manual (ROI X, Y, W, H)")
        self.rb_mask = QRadioButton("Máscara Binaria Externa (PNG)")
        self.rb_full = QRadioButton("Pantalla Completa (100 % del cuadro)")
        self.rb_auto.setChecked(True)
        for i, rb in enumerate((self.rb_auto, self.rb_roi, self.rb_mask, self.rb_full)):
            self.mode_group.addButton(rb, i)
            rb.toggled.connect(self._on_mode_changed)
            mode_lay.addWidget(rb)

        roi_grid = QHBoxLayout()
        self.sp_rx = QSpinBox()
        self.sp_ry = QSpinBox()
        self.sp_rw = QSpinBox()
        self.sp_rh = QSpinBox()
        for sp, prefix in ((self.sp_rx, "X:"), (self.sp_ry, "Y:"), (self.sp_rw, "W:"), (self.sp_rh, "H:")):
            sp.setRange(0, 8192)
            sp.setPrefix(prefix)
            sp.valueChanged.connect(self._sync_roi_from_spinboxes)
            roi_grid.addWidget(sp)
        mode_lay.addLayout(roi_grid)

        roi_btns = QHBoxLayout()
        self.btn_draw_roi = QPushButton("Dibujar ROI en Visor")
        self.btn_draw_roi.setCheckable(True)
        self.btn_draw_roi.toggled.connect(self._toggle_draw_roi)
        self.btn_clear_roi = QPushButton("Limpiar")
        self.btn_clear_roi.clicked.connect(self._clear_roi)
        roi_btns.addWidget(self.btn_draw_roi)
        roi_btns.addWidget(self.btn_clear_roi)
        mode_lay.addLayout(roi_btns)

        mask_row = QHBoxLayout()
        self.ed_mask = QLineEdit()
        self.ed_mask.setPlaceholderText("Sin máscara externa...")
        self.ed_mask.setReadOnly(True)
        self.btn_pick_mask = QPushButton("PNG...")
        self.btn_pick_mask.clicked.connect(self._choose_mask)
        mask_row.addWidget(self.ed_mask)
        mask_row.addWidget(self.btn_pick_mask)
        mode_lay.addLayout(mask_row)
        left_layout.addWidget(mode_box)

        # 3) Forensic Parameters
        prm_box = QGroupBox("03 // PARÁMETROS DEL MOTOR")
        prm_form = QFormLayout(prm_box)
        prm_form.setSpacing(5)

        self.sp_samples = QSpinBox()
        self.sp_samples.setRange(10, 500)
        self.sp_samples.setValue(120)

        fixed_row = QHBoxLayout()
        self.chk_fixed_alpha = QCheckBox("Usar α fija:")
        self.sp_fixed_alpha = QDoubleSpinBox()
        self.sp_fixed_alpha.setRange(0.05, 0.95)
        self.sp_fixed_alpha.setSingleStep(0.05)
        self.sp_fixed_alpha.setValue(0.40)
        self.sp_fixed_alpha.setEnabled(False)
        self.chk_fixed_alpha.toggled.connect(self.sp_fixed_alpha.setEnabled)
        fixed_row.addWidget(self.chk_fixed_alpha)
        fixed_row.addWidget(self.sp_fixed_alpha)

        self.sp_max_alpha = QDoubleSpinBox()
        self.sp_max_alpha.setRange(0.20, 0.98)
        self.sp_max_alpha.setSingleStep(0.02)
        self.sp_max_alpha.setValue(0.94)

        self.sp_thresh = QDoubleSpinBox()
        self.sp_thresh.setDecimals(3)
        self.sp_thresh.setRange(0.005, 0.25)
        self.sp_thresh.setSingleStep(0.005)
        self.sp_thresh.setValue(0.025)

        out_row = QHBoxLayout()
        self.cb_format = QComboBox()
        self.cb_format.addItems(["mp4", "mkv", "mov"])
        self.sp_crf = QSpinBox()
        self.sp_crf.setRange(0, 35)
        self.sp_crf.setValue(16)
        self.sp_crf.setPrefix("CRF ")
        out_row.addWidget(self.cb_format)
        out_row.addWidget(self.sp_crf)

        self.chk_preview = QCheckBox("Generar video comparativo (comparison.mp4)")
        self.chk_preview.setChecked(True)

        self.ed_out_dir = QLineEdit()
        self.ed_out_dir.setPlaceholderText("Automática (output_<video>)")

        prm_form.addRow("Muestras:", self.sp_samples)
        prm_form.addRow("Opacidad:", fixed_row)
        prm_form.addRow("Tope α máx:", self.sp_max_alpha)
        prm_form.addRow("Umbral α:", self.sp_thresh)
        prm_form.addRow("Salida:", out_row)
        prm_form.addRow("Destino:", self.ed_out_dir)
        prm_form.addRow(self.chk_preview)
        left_layout.addWidget(prm_box)

        # Action button + progress
        self.btn_run = QPushButton("▶ EJECUTAR SEPARACIÓN FORENSE")
        self.btn_run.setObjectName("PrimaryRun")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self._run_separation)
        left_layout.addWidget(self.btn_run)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("EN ESPERA")
        left_layout.addWidget(self.progress_bar)
        left_layout.addStretch(1)

        # === CENTER VIEWPORT ===
        center_panel = QWidget()
        center_lay = QVBoxLayout(center_panel)
        center_lay.setContentsMargins(4, 0, 0, 0)
        center_lay.setSpacing(6)

        # View Mode Strip
        view_strip = QFrame()
        view_strip.setObjectName("ToolbarStrip")
        vs_lay = QHBoxLayout(view_strip)
        vs_lay.setContentsMargins(8, 4, 8, 4)
        vs_lay.addWidget(QLabel("MODO DE VISOR:"))

        self.view_group = QButtonGroup(self)
        view_btns = [
            ("Cuádruple 2×2", "quad"),
            ("Split-Screen", "split"),
            ("Original / ROI", "single_orig"),
            ("Fondo Limpio", "single_clean"),
            ("Capa RGBA", "single_overlay"),
            ("Mapa Alpha", "single_alpha"),
        ]
        for idx, (label, mode_key) in enumerate(view_btns):
            b = QPushButton(label)
            b.setCheckable(True)
            if idx == 0:
                b.setChecked(True)
            b.clicked.connect(lambda _=False, m=mode_key: self._set_view_mode(m))
            self.view_group.addButton(b, idx)
            vs_lay.addWidget(b)
        vs_lay.addStretch(1)
        center_lay.addWidget(view_strip)

        self.canvas = ForensicCanvas()
        self.canvas.roi_drawn.connect(self._on_canvas_roi_drawn)
        center_lay.addWidget(self.canvas, stretch=1)

        # Scrubber Bar
        scrub_strip = QFrame()
        scrub_strip.setObjectName("ToolbarStrip")
        sc_lay = QHBoxLayout(scrub_strip)
        sc_lay.setContentsMargins(8, 4, 8, 4)

        self.btn_step_m10 = QPushButton("<< 10")
        self.btn_step_m1 = QPushButton("< 1")
        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setCheckable(True)
        self.btn_step_p1 = QPushButton("1 >")
        self.btn_step_p10 = QPushButton("10 >>")

        self.btn_step_m10.clicked.connect(lambda: self._seek_relative(-10))
        self.btn_step_m1.clicked.connect(lambda: self._seek_relative(-1))
        self.btn_play.toggled.connect(self._toggle_play)
        self.btn_step_p1.clicked.connect(lambda: self._seek_relative(1))
        self.btn_step_p10.clicked.connect(lambda: self._seek_relative(10))

        self.slider_frame = QSlider(Qt.Orientation.Horizontal)
        self.slider_frame.setRange(0, 0)
        self.slider_frame.valueChanged.connect(self._on_slider_changed)

        self.lbl_time = QLabel("CUADRO 0 / 0 | 00:00.000")
        self.lbl_time.setProperty("class", "MonoValue")

        for w_item in (self.btn_step_m10, self.btn_step_m1, self.btn_play, self.btn_step_p1, self.btn_step_p10):
            sc_lay.addWidget(w_item)
        sc_lay.addWidget(self.slider_frame, stretch=1)
        sc_lay.addWidget(self.lbl_time)
        center_lay.addWidget(scrub_strip)

        h_split.addWidget(left_panel)
        h_split.addWidget(center_panel)
        h_split.setStretchFactor(1, 1)

        # === BOTTOM CONSOLE & OUTPUT ACTIONS ===
        bottom_panel = QWidget()
        bot_lay = QVBoxLayout(bottom_panel)
        bot_lay.setContentsMargins(0, 4, 0, 0)
        bot_lay.setSpacing(4)

        out_bar = QHBoxLayout()
        out_bar.addWidget(QLabel("REGISTRO DE AUDITORÍA FORENSE"))
        out_bar.addStretch(1)
        self.btn_open_out_folder = QPushButton("Abrir Carpeta de Salida")
        self.btn_open_clean = QPushButton("Reproducir Fondo Limpio")
        self.btn_open_overlay = QPushButton("Abrir Overlay PNG")
        for b in (self.btn_open_out_folder, self.btn_open_clean, self.btn_open_overlay):
            b.setEnabled(False)
            out_bar.addWidget(b)
        self.btn_open_out_folder.clicked.connect(lambda: self._reveal_path("out_dir"))
        self.btn_open_clean.clicked.connect(lambda: self._reveal_path("clean_path"))
        self.btn_open_overlay.clicked.connect(lambda: self._reveal_path("overlay_path"))
        bot_lay.addLayout(out_bar)

        self.console = QPlainTextEdit()
        self.console.setObjectName("AuditConsole")
        self.console.setReadOnly(True)
        self.console.setMaximumHeight(165)
        bot_lay.addWidget(self.console)

        v_split.addWidget(h_split)
        v_split.addWidget(bottom_panel)
        v_split.setStretchFactor(0, 1)
        main_layout.addWidget(v_split, stretch=1)

        self._on_mode_changed()

    def _log(self, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.console.appendPlainText(f"[{ts}] {text}")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path and os.path.isfile(path):
                self.load_video(path)

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Evidencia de Video",
            os.getcwd(),
            "Videos (*.mp4 *.m4v *.mov *.mkv *.webm *.avi *.ts);;Todos (*)",
        )
        if path:
            self.load_video(path)

    def _choose_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Seleccionar Carpeta de Salida", os.getcwd())
        if d:
            self.ed_out_dir.setText(d)

    def _choose_mask(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Máscara Binaria (PNG)",
            os.getcwd(),
            "Imágenes (*.png *.jpg *.bmp);;Todos (*)",
        )
        if path:
            self.mask_path = path
            self.ed_mask.setText(path)
            self.rb_mask.setChecked(True)

    def load_video(self, path: str) -> None:
        self.playback_timer.stop()
        self.btn_play.setChecked(False)
        self.video_path = path
        self.video_info = None
        self.estimate = None
        self.overlay_vis_u8 = None
        self.alpha_heat_u8 = None
        self.last_results = None
        self.frame_cache.clear()
        self.canvas.clear_all()
        self.btn_run.setEnabled(False)
        self.btn_export_report.setEnabled(False)
        for b in (self.btn_open_out_folder, self.btn_open_clean, self.btn_open_overlay):
            b.setEnabled(False)

        base_name = os.path.splitext(os.path.basename(path))[0]
        if not self.ed_out_dir.text().strip():
            self.ed_out_dir.setText(os.path.join(os.path.dirname(path), f"output_{base_name}"))

        self._log(f"Cargando evidencia: {path}")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat("ANALIZANDO SHA-256 Y METADATOS...")

        self._probe_worker = ProbeWorker(path)
        self._probe_worker.finished_ok.connect(self._on_probe_done)
        self._probe_worker.failed.connect(self._on_probe_failed)
        self._probe_worker.start()

    def _on_probe_done(self, info: VideoInfo, sha256: str, frame0: np.ndarray) -> None:
        self.video_info = info
        self.input_sha256 = sha256
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("EVIDENCIA LISTA")

        assert self.video_path is not None
        size_mb = os.path.getsize(self.video_path) / (1024.0 * 1024.0)
        self.lbl_file.setText(os.path.basename(self.video_path))
        self.lbl_res.setText(f"{info.width} × {info.height} px")
        self.lbl_fps.setText(f"{info.fps:.3f} fps ({info.nb_frames} cuadros)")
        self.lbl_dur.setText(f"{info.duration:.2f} s | {size_mb:.2f} MB")
        self.lbl_audio.setText(info.audio_codec if info.has_audio else "Sin pista de audio")
        self.lbl_sha.setText(sha256)

        max_frames = max(0, (info.nb_frames or 1) - 1)
        self.slider_frame.blockSignals(True)
        self.slider_frame.setRange(0, max_frames)
        self.slider_frame.setValue(0)
        self.slider_frame.blockSignals(False)
        self.current_frame_idx = 0
        self.frame_cache[0] = frame0
        self._refresh_canvas_frame(0)
        self.btn_run.setEnabled(True)

        self._log(
            f"Evidencia verificada: {info.width}x{info.height} @ {info.fps:.2f}fps, "
            f"{info.nb_frames} cuadros | SHA-256={sha256[:16]}..."
        )

    def _on_probe_failed(self, err: str) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("ERROR EN EVIDENCIA")
        self._log(f"ERROR al cargar evidencia: {err}")
        QMessageBox.critical(self, "Error de evidencia", err)

    def _on_mode_changed(self) -> None:
        is_roi = self.rb_roi.isChecked()
        for w in (self.sp_rx, self.sp_ry, self.sp_rw, self.sp_rh, self.btn_draw_roi, self.btn_clear_roi):
            w.setEnabled(is_roi)
        if not is_roi and self.btn_draw_roi.isChecked():
            self.btn_draw_roi.setChecked(False)
        is_mask = self.rb_mask.isChecked()
        self.ed_mask.setEnabled(is_mask)
        self.btn_pick_mask.setEnabled(is_mask)

    def _toggle_draw_roi(self, checked: bool) -> None:
        self.canvas.roi_draw_enabled = checked
        if checked and self.canvas.view_mode not in {"single_orig", "quad"}:
            self._set_view_mode("single_orig")
            self.view_group.button(2).setChecked(True)
        self.canvas.update()

    def _clear_roi(self) -> None:
        for sp in (self.sp_rx, self.sp_ry, self.sp_rw, self.sp_rh):
            sp.blockSignals(True)
            sp.setValue(0)
            sp.blockSignals(False)
        self.canvas.roi_box = None
        self.canvas.update()

    def _on_canvas_roi_drawn(self, x: int, y: int, w: int, h: int) -> None:
        self.rb_roi.setChecked(True)
        for sp, val in ((self.sp_rx, x), (self.sp_ry, y), (self.sp_rw, w), (self.sp_rh, h)):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)
        self._log(f"ROI manual definida: X={x}, Y={y}, W={w}, H={h}")

    def _sync_roi_from_spinboxes(self) -> None:
        rw, rh = self.sp_rw.value(), self.sp_rh.value()
        if rw > 0 and rh > 0:
            self.canvas.roi_box = (self.sp_rx.value(), self.sp_ry.value(), rw, rh)
        else:
            self.canvas.roi_box = None
        self.canvas.update()

    def _set_view_mode(self, mode: str) -> None:
        self.canvas.view_mode = mode
        self.canvas.update()

    def _get_frame(self, idx: int) -> Optional[np.ndarray]:
        if self.video_path is None or self.video_info is None:
            return None
        if idx in self.frame_cache:
            self.frame_cache.move_to_end(idx)
            return self.frame_cache[idx]
        try:
            frame = extract_frame_at(self.video_path, self.video_info, idx)
        except Exception:
            return None
        self.frame_cache[idx] = frame
        if len(self.frame_cache) > 64:
            self.frame_cache.popitem(last=False)
        return frame

    def _refresh_canvas_frame(self, idx: int) -> None:
        if self.video_info is None:
            return
        orig = self._get_frame(idx)
        clean = invert_single_frame(orig, self.estimate) if (orig is not None and self.estimate is not None) else None
        self.canvas.set_frames(orig, clean, self.overlay_vis_u8, self.alpha_heat_u8)

        total = max(1, self.video_info.nb_frames)
        t_sec = idx / max(self.video_info.fps, 1.0)
        mins = int(t_sec // 60)
        secs = t_sec % 60.0
        self.lbl_time.setText(f"CUADRO {idx} / {total - 1} | {mins:02d}:{secs:06.3f}")

    def _on_slider_changed(self, value: int) -> None:
        self.current_frame_idx = value
        self._refresh_canvas_frame(value)

    def _seek_relative(self, delta: int) -> None:
        if self.video_info is None:
            return
        max_idx = max(0, (self.video_info.nb_frames or 1) - 1)
        nxt = max(0, min(max_idx, self.current_frame_idx + delta))
        self.slider_frame.setValue(nxt)

    def _toggle_play(self, playing: bool) -> None:
        if playing and self.video_info is not None:
            interval_ms = max(16, int(round(1000.0 / max(self.video_info.fps, 1.0))))
            self.playback_timer.start(interval_ms)
            self.btn_play.setText("❚❚ Pausa")
        else:
            self.playback_timer.stop()
            self.btn_play.setText("▶ Play")

    def _advance_playback(self) -> None:
        if self.video_info is None:
            self.playback_timer.stop()
            return
        max_idx = max(0, (self.video_info.nb_frames or 1) - 1)
        nxt = self.current_frame_idx + 1 if self.current_frame_idx < max_idx else 0
        self.slider_frame.setValue(nxt)

    def _run_separation(self) -> None:
        if self.video_path is None or self.video_info is None:
            return
        roi = None
        user_mask = None
        full_screen = self.rb_full.isChecked()

        if self.rb_roi.isChecked():
            rw, rh = self.sp_rw.value(), self.sp_rh.value()
            if rw <= 0 or rh <= 0:
                QMessageBox.warning(self, "ROI inválida", "Define una ROI con ancho y alto mayores que 0.")
                return
            roi = (self.sp_rx.value(), self.sp_ry.value(), rw, rh)
        elif self.rb_mask.isChecked():
            if not self.mask_path or not os.path.isfile(self.mask_path):
                QMessageBox.warning(self, "Máscara requerida", "Selecciona una imagen PNG de máscara válida.")
                return
            from unmask import load_mask_image
            user_mask = load_mask_image(self.mask_path, self.video_info.width, self.video_info.height)

        out_dir = self.ed_out_dir.text().strip()
        if not out_dir:
            base = os.path.splitext(os.path.basename(self.video_path))[0]
            out_dir = os.path.join(os.path.dirname(self.video_path), f"output_{base}")
            self.ed_out_dir.setText(out_dir)

        fixed_alpha = self.sp_fixed_alpha.value() if self.chk_fixed_alpha.isChecked() else None

        self.btn_run.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.progress_bar.setValue(2)
        self.progress_bar.setFormat("INICIANDO MOTOR...")
        self._log("Iniciando separación forense...")

        self._sep_worker = SeparationWorker(
            input_path=self.video_path,
            out_dir=out_dir,
            info=self.video_info,
            roi=roi,
            user_mask=user_mask,
            samples=self.sp_samples.value(),
            max_alpha=self.sp_max_alpha.value(),
            alpha_threshold=self.sp_thresh.value(),
            fixed_alpha=fixed_alpha,
            full_screen=full_screen,
            crf=self.sp_crf.value(),
            out_format=self.cb_format.currentText(),
            gen_preview=self.chk_preview.isChecked(),
        )
        self._sep_worker.log_msg.connect(self._log)
        self._sep_worker.progress_val.connect(self._on_sep_progress)
        self._sep_worker.estimate_ready.connect(self._on_estimate_ready)
        self._sep_worker.finished_ok.connect(self._on_sep_done)
        self._sep_worker.failed.connect(self._on_sep_failed)
        self._sep_worker.start()

    def _on_sep_progress(self, val: int, text: str) -> None:
        self.progress_bar.setValue(val)
        self.progress_bar.setFormat(f"{val}% · {text}")

    def _on_estimate_ready(self, est: OverlayEstimate) -> None:
        self.estimate = est
        self.canvas.detected_bbox = est.bbox
        self.overlay_vis_u8 = _compose_checkerboard_overlay(est)
        self.alpha_heat_u8 = render_alpha_heatmap(est.alpha)
        self._refresh_canvas_frame(self.current_frame_idx)

    def _on_sep_done(self, results: dict) -> None:
        self.last_results = results
        self.btn_run.setEnabled(True)
        self.btn_open.setEnabled(True)
        self.btn_export_report.setEnabled(True)
        for b in (self.btn_open_out_folder, self.btn_open_clean, self.btn_open_overlay):
            b.setEnabled(True)

        self._log(
            f"COMPLETADO ({results['total_frames']} cuadros). "
            f"SHA-256 salida={results['hashes']['clean_background'][:16]}..."
        )

    def _on_sep_failed(self, err: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_open.setEnabled(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("FALLO EN PROCESAMIENTO")
        self._log(f"ERROR: {err}")
        QMessageBox.critical(self, "Error de procesamiento", err)

    def _reveal_path(self, key: str) -> None:
        if not self.last_results or key not in self.last_results:
            return
        target = self.last_results[key]
        if target and os.path.exists(target):
            subprocess.Popen(["open", target])

    def _export_forensic_report(self) -> None:
        if not self.last_results or not self.video_info or not self.video_path:
            return
        default_path = os.path.join(self.last_results["out_dir"], "forensic_report.json")
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar Reporte Forense",
            default_path,
            "JSON (*.json);;Texto (*.txt)",
        )
        if not out_path:
            return

        payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "tool": "UNMASK Forensic Layer Separator",
            "input_evidence": {
                "path": self.video_path,
                "sha256": self.input_sha256,
                "resolution": f"{self.video_info.width}x{self.video_info.height}",
                "fps": self.video_info.fps,
                "frames": self.video_info.nb_frames,
                "duration_sec": self.video_info.duration,
                "audio_codec": self.video_info.audio_codec,
            },
            "parameters": {
                "samples": self.sp_samples.value(),
                "max_alpha": self.sp_max_alpha.value(),
                "alpha_threshold": self.sp_thresh.value(),
                "fixed_alpha": self.sp_fixed_alpha.value() if self.chk_fixed_alpha.isChecked() else None,
                "full_screen": self.rb_full.isChecked(),
                "roi": self.canvas.roi_box if self.rb_roi.isChecked() else None,
                "crf": self.sp_crf.value(),
                "output_format": self.cb_format.currentText(),
            },
            "analysis_results": {
                "detected_bbox_xyxy": list(self.last_results["bbox"]),
                "mean_alpha": self.last_results["mean_alpha"],
                "max_alpha": self.last_results["max_alpha"],
                "total_frames_reconstructed": self.last_results["total_frames"],
                "outputs": {
                    "clean_background": self.last_results["clean_path"],
                    "overlay_rgba": self.last_results["overlay_path"],
                    "overlay_cropped": self.last_results["cropped_path"],
                    "alpha_mask": self.last_results["alpha_path"],
                    "comparison": self.last_results["preview_path"],
                },
                "output_sha256": self.last_results["hashes"],
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        self._log(f"Reporte forense exportado: {out_path}")


def main(argv: Optional[list[str]] = None) -> int:
    app = QApplication(argv if argv is not None else sys.argv)
    initial = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else None
    win = UnmaskForensicWindow(initial_video=initial)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

