"""
Visor emergente HD nativo (PyQt6) para Pocho v2.4.

Muestra en resolucion completa (300 DPI, sin pixelado de terminal) las imagenes de un finding:
  - [1] Simulacion 3D Adaptativa (`sim3d_preview.png`)
  - [2] Recorte Optico 2'x2' (`optical_cutout.png` / `tyc1477_cutout.png`)
  - [3] Curva TESS / VSX (`tess_photometric_audit.png` / `fig_cd34_111_tess_audit.png` / `vsx_fig1_phase_p1.png`)

Controles: botones superiores o teclas 1/2/3 para cambiar de vista, Esc o q para cerrar.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeyEvent, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def _resolve_images(out_dir: Path) -> dict[str, Optional[Path]]:
    def _first(names: tuple[str, ...]) -> Optional[Path]:
        for nm in names:
            p = out_dir / nm
            if p.exists():
                return p
        return None

    return {
        "sim3d": _first(("sim3d_preview.png",)),
        "cutout": _first(("optical_cutout.png", "tyc1477_cutout.png")),
        "tess": _first(("tess_photometric_audit.png", "fig_cd34_111_tess_audit.png", "vsx_fig1_phase_p1.png")),
    }


class PochoHDImageViewer(QMainWindow):
    def __init__(self, out_dir: Path, initial_mode: str = "sim3d", title: str = "Pocho HD Viewer") -> None:
        super().__init__()
        self.out_dir = out_dir
        self.images = _resolve_images(out_dir)
        self.current_mode = initial_mode if self.images.get(initial_mode) else "sim3d"
        self.current_pixmap: Optional[QPixmap] = None

        self.setWindowTitle(f"{title}  [1: Sim 3D | 2: Cutout | 3: TESS | Esc/q: Close]")
        self.resize(1320, 740)
        self.setStyleSheet(
            """
            QMainWindow { background-color: #050811; color: #d6e2f5; }
            QPushButton {
                background-color: #162238; color: #d6e2f5; border: 1px solid #2b4166;
                padding: 6px 14px; font-family: monospace; font-size: 12px; font-weight: bold;
            }
            QPushButton:hover { background-color: #1f3354; }
            QPushButton:disabled { background-color: #0c1220; color: #4a5a75; border: 1px solid #162238; }
            QLabel#img_lbl { background-color: #050811; }
            QLabel#info_lbl { color: #8fa8cc; font-family: monospace; font-size: 11px; padding: 4px 8px; }
            """
        )

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        bar = QHBoxLayout()
        self.btn_sim3d = QPushButton("[1] Simulacion 3D (300 DPI)")
        self.btn_cutout = QPushButton("[2] Recorte Optico (2'x2')")
        self.btn_tess = QPushButton("[3] Curva TESS / VSX")
        self.btn_close = QPushButton("[Esc/q] Cerrar")

        self.btn_sim3d.clicked.connect(lambda: self.show_mode("sim3d"))
        self.btn_cutout.clicked.connect(lambda: self.show_mode("cutout"))
        self.btn_tess.clicked.connect(lambda: self.show_mode("tess"))
        self.btn_close.clicked.connect(self.close)

        self.btn_sim3d.setEnabled(self.images["sim3d"] is not None)
        self.btn_cutout.setEnabled(self.images["cutout"] is not None)
        self.btn_tess.setEnabled(self.images["tess"] is not None)

        bar.addWidget(self.btn_sim3d)
        bar.addWidget(self.btn_cutout)
        bar.addWidget(self.btn_tess)
        bar.addStretch(1)
        bar.addWidget(self.btn_close)
        layout.addLayout(bar)

        self.img_label = QLabel()
        self.img_label.setObjectName("img_lbl")
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setMinimumSize(640, 420)
        layout.addWidget(self.img_label, stretch=1)

        self.info_label = QLabel("")
        self.info_label.setObjectName("info_lbl")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)

        self.setCentralWidget(central)
        self.show_mode(self.current_mode)

    def show_mode(self, mode: str) -> None:
        path = self.images.get(mode)
        if not path or not path.exists():
            self.current_pixmap = None
            self.img_label.setText(f"[INFO] No hay imagen disponible para '{mode}' en {self.out_dir.name}/")
            self.info_label.setText(f"Carpeta: {self.out_dir}")
            return
        self.current_mode = mode
        pm = QPixmap(str(path))
        self.current_pixmap = pm
        self._rescale_pixmap()
        self.info_label.setText(f"Archivo: {path.name} ({pm.width()}x{pm.height()} px)  |  Carpeta: {self.out_dir.name}/")

    def _rescale_pixmap(self) -> None:
        if self.current_pixmap is None or self.current_pixmap.isNull():
            return
        scaled = self.current_pixmap.scaled(
            self.img_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.img_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._rescale_pixmap()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
        elif key == Qt.Key.Key_1 and self.images["sim3d"]:
            self.show_mode("sim3d")
        elif key == Qt.Key.Key_2 and self.images["cutout"]:
            self.show_mode("cutout")
        elif key == Qt.Key.Key_3 and self.images["tess"]:
            self.show_mode("tess")
        else:
            super().keyPressEvent(event)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pocho HD Image Viewer (PyQt6)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("sim3d", "cutout", "tess"), default="sim3d")
    parser.add_argument("--title", type=str, default="Pocho HD Viewer")
    args = parser.parse_args(argv)

    app = QApplication(sys.argv)
    win = PochoHDImageViewer(args.out_dir, initial_mode=args.mode, title=args.title)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
