"""Automated offscreen integration test for the UNMASK forensic desktop GUI."""

from __future__ import annotations

import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QElapsedTimer
from PySide6.QtWidgets import QApplication

from unmask_gui import UnmaskForensicWindow


def _pump_until(condition_fn, timeout_ms: int = 20000) -> bool:
    timer = QElapsedTimer()
    timer.start()
    while timer.elapsed() < timeout_ms:
        QCoreApplication.processEvents()
        if condition_fn():
            return True
    return False


class TestForensicGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_load_and_separate_offscreen(self) -> None:
        sample = os.path.join(os.path.dirname(__file__), "test_videos", "03_compresion_baja.mp4")
        if not os.path.isfile(sample):
            self.skipTest(f"No se encontró el video de prueba: {sample}")

        with tempfile.TemporaryDirectory() as tmpdir:
            win = UnmaskForensicWindow()
            win.ed_out_dir.setText(tmpdir)
            win.sp_samples.setValue(40)
            win.chk_preview.setChecked(False)
            win.show()

            win.load_video(sample)
            loaded = _pump_until(lambda: win.video_info is not None and win.btn_run.isEnabled(), 15000)
            self.assertTrue(loaded, "ProbeWorker no terminó a tiempo")
            self.assertEqual(len(win.input_sha256), 64)
            self.assertIn("640 × 360", win.lbl_res.text())

            # Test view modes and ROI drawing hook
            win._on_canvas_roi_drawn(155, 90, 330, 150)
            self.assertTrue(win.rb_roi.isChecked())
            self.assertEqual((win.sp_rx.value(), win.sp_ry.value()), (155, 90))
            win.rb_auto.setChecked(True)

            # Execute separation worker
            win._run_separation()
            done = _pump_until(lambda: win.last_results is not None, 30000)
            self.assertTrue(done, "SeparationWorker no terminó a tiempo")

            res = win.last_results
            assert res is not None
            self.assertTrue(os.path.isfile(res["clean_path"]))
            self.assertTrue(os.path.isfile(res["overlay_path"]))
            self.assertTrue(os.path.isfile(res["alpha_path"]))
            self.assertEqual(len(res["hashes"]["clean_background"]), 64)
            self.assertTrue(win.btn_export_report.isEnabled())

            # Scrub frames and render quad + split views offscreen
            win._seek_relative(15)
            for mode in ("quad", "split", "single_orig", "single_clean", "single_overlay", "single_alpha"):
                win._set_view_mode(mode)
                QCoreApplication.processEvents()
                pix = win.grab()
                self.assertFalse(pix.isNull())

            win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

