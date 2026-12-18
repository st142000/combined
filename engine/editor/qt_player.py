"""Antigravity Studio — Native PyQt6 Real-Time Video Player for GameScene."""

from __future__ import annotations

import sys
from typing import Dict, Optional

from engine.core.surface import Surface as Surface

try:
    from PyQt6.QtCore import QRect, Qt, QTimer
    from PyQt6.QtGui import QColor, QImage, QKeySequence, QPainter, QPaintEvent, QShortcut
    from PyQt6.QtWidgets import (
        QApplication, QComboBox, QFrame, QHBoxLayout, QLabel,
        QMainWindow, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget,
    )
    PYQT6_AVAILABLE = True
    _PYQT6_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as _qt_err:
    PYQT6_AVAILABLE = False
    _PYQT6_IMPORT_ERROR = _qt_err
    QWidget = object  # type: ignore[misc,assignment]
    QMainWindow = object  # type: ignore[misc,assignment]

__all__ = ["PYQT6_AVAILABLE", "SceneCanvasWidget", "QtVideoPlayerWindow", "run_qt_player"]

_PLAYER_STYLESHEET = """
QMainWindow { background-color: #0b0e17; }
QWidget { color: #e0e6ed; font-family: 'Segoe UI', -apple-system, sans-serif; }
QSlider::groove:horizontal { height: 6px; background: #1e2638; border-radius: 3px; }
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0099ff, stop:1 #00f0ff);
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 14px; height: 14px; margin: -4px 0; border-radius: 7px;
    background: #ffffff; border: 2px solid #00e5ff;
}
QSlider::handle:horizontal:hover { background: #00e5ff; border: 2px solid #ffffff; }
QPushButton {
    background-color: #161e2e; border: 1px solid #283548; border-radius: 6px;
    color: #e0e8f5; font-size: 13px; font-weight: bold; padding: 6px 12px; min-width: 32px;
}
QPushButton:hover { background-color: #222d42; border-color: #00e5ff; color: #ffffff; }
QPushButton:pressed { background-color: #0c121d; }
QComboBox {
    background-color: #161e2e; border: 1px solid #283548; border-radius: 6px;
    color: #00e5ff; font-size: 12px; font-weight: bold; padding: 4px 8px;
}
QComboBox QAbstractItemView {
    background-color: #161e2e; border: 1px solid #283548;
    selection-background-color: #0099ff; color: #ffffff;
}
QLabel { font-size: 12px; font-weight: 600; }
"""


def _require_pyqt6() -> None:
    """Raises ImportError with installation hint if PyQt6 is unavailable."""
    if not PYQT6_AVAILABLE:
        raise ImportError(
            "PyQt6 is required to launch the Qt video player. Install it with: pip install PyQt6"
        ) from _PYQT6_IMPORT_ERROR


class SceneCanvasWidget(QWidget):
    """Canvas widget rendering a GameScene Surface using QPainter and QImage."""

    def __init__(self, parent=None):
        """Initializes QWidget canvas attributes and backing image state."""
        _require_pyqt6()
        super().__init__(parent)
        self.setMinimumSize(480, 270)
        self.setStyleSheet("background-color: #080a10;")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.current_qimage: Optional[QImage] = None
        self.aspect_ratio: float = 16.0 / 9.0

    def set_frame_surface(self, surf: Surface, aspect: float):
        """Copies pixel bytes from Surface into a QImage and schedules repaint."""
        self.aspect_ratio = aspect
        raw_bytes = surf.to_bytes("RGBA")
        w, h = surf.get_width(), surf.get_height()
        self.current_qimage = QImage(raw_bytes, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self.update()

    def paintEvent(self, event: QPaintEvent):
        """Draws letterboxed frame QImage onto the widget viewport."""
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(8, 10, 16))
        if self.current_qimage and not self.current_qimage.isNull():
            cw, ch = self.width(), self.height()
            fit_scale = min(cw / float(self.current_qimage.width()), ch / float(self.current_qimage.height()))
            draw_w = int(round(self.current_qimage.width() * fit_scale))
            draw_h = int(round(self.current_qimage.height() * fit_scale))
            dest_rect = QRect(int((cw - draw_w) * 0.5), int((ch - draw_h) * 0.5), draw_w, draw_h)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawImage(dest_rect, self.current_qimage)
        painter.end()


class QtVideoPlayerWindow(QMainWindow):
    """Studio-grade native video preview window with timeline scrubber and transport controls."""

    def __init__(self, scene, start_frame: int = 0):
        """Initializes window geometry, frame cache, UI widgets, and playback timer."""
        _require_pyqt6()
        super().__init__()
        self.scene = scene
        self.fps = getattr(scene, "fps", 30)
        self.scene_w = getattr(scene, "width", 1920)
        self.scene_h = getattr(scene, "height", 1080)
        self.total_frames = max(1, getattr(scene, "scene_length", 300))
        self.current_frame = max(0, min(self.total_frames - 1, start_frame))
        self.paused = False
        self.loop = True
        self.playback_speed = 1.0
        self.is_scrubbing = False
        self._frame_cache: Dict[int, Surface] = {}
        self.max_frame_cache = min(self.total_frames, 360)

        self._init_ui()
        self._setup_timer()
        self._render_current_frame()

    def _build_controls_bar(self) -> QFrame:
        """Builds transport buttons, timecode badges, speed selector, loop, and fullscreen controls."""
        frame = QFrame()
        frame.setStyleSheet("QFrame { background-color: #101522; border: 1px solid #1e293b; border-radius: 8px; padding: 4px 8px; }")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(10)

        for attr, label, tip, cb in (
            ("btn_rewind", "⏮", "Rewind to start (Home / R)", self._rewind),
            ("btn_step_back", "⏪", "Step 1s backward (Shift: 1 frame) (Left)", self._step_back),
            ("btn_play", "⏸ Pause", "Toggle Play/Pause (Space)", self._toggle_play),
            ("btn_step_fwd", "⏩", "Step 1s forward (Shift: 1 frame) (Right)", self._step_fwd),
        ):
            btn = QPushButton(label)
            btn.setToolTip(tip)
            btn.clicked.connect(cb)
            setattr(self, attr, btn)
            layout.addWidget(btn)

        self.lbl_time = QLabel("00:00.00 / 00:00.00")
        self.lbl_time.setStyleSheet("color: #a0aec0; font-family: 'Consolas', 'Courier New', monospace; font-size: 13px;")
        layout.addWidget(self.lbl_time)
        layout.addStretch()

        self.lbl_frame = QLabel(f"Frame: {self.current_frame} / {self.total_frames}")
        self.lbl_frame.setStyleSheet("color: #00e5ff; font-family: 'Consolas', monospace; font-size: 12px; font-weight: bold;")
        layout.addWidget(self.lbl_frame)

        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["0.25x", "0.5x", "1.0x", "1.5x", "2.0x"])
        self.combo_speed.setCurrentText("1.0x")
        self.combo_speed.currentTextChanged.connect(self._on_speed_changed)
        layout.addWidget(self.combo_speed)

        self.btn_loop = QPushButton("🔁 Loop: ON")
        self.btn_loop.setToolTip("Toggle Loop Playback (L)")
        self.btn_loop.setStyleSheet("background-color: #142838; border-color: #00c8ff; color: #00f0ff;")
        self.btn_loop.clicked.connect(self._toggle_loop)
        layout.addWidget(self.btn_loop)

        self.btn_fs = QPushButton("⛶ Fullscreen")
        self.btn_fs.setToolTip("Toggle Fullscreen (F / F11)")
        self.btn_fs.clicked.connect(self._toggle_fullscreen)
        layout.addWidget(self.btn_fs)
        return frame

    def _bind_shortcuts(self) -> None:
        """Registers keyboard transport, fullscreen, reload, and close shortcuts."""
        for key_spec, cb in (
            (Qt.Key.Key_Space, self._toggle_play), (Qt.Key.Key_K, self._toggle_play),
            (Qt.Key.Key_Left, self._step_back), ("Shift+Left", self._step_back),
            (Qt.Key.Key_Right, self._step_fwd), ("Shift+Right", self._step_fwd),
            (Qt.Key.Key_Home, self._rewind), (Qt.Key.Key_R, self._rewind),
            (Qt.Key.Key_L, self._toggle_loop), (Qt.Key.Key_F, self._toggle_fullscreen),
            (Qt.Key.Key_F11, self._toggle_fullscreen), (Qt.Key.Key_F5, self._reload_scene),
            ("Ctrl+R", self._reload_scene), (Qt.Key.Key_Escape, self.close), (Qt.Key.Key_Q, self.close),
        ):
            QShortcut(QKeySequence(key_spec), self, cb)

    def _init_ui(self):
        """Constructs main window stylesheet, aspect-fit viewport, timeline slider, and controls."""
        self.setWindowTitle(f"Antigravity Studio — {self.scene.__class__.__name__} ({self.scene_w}x{self.scene_h} @ {self.fps}fps)")
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        mon_w, mon_h = (avail.width(), avail.height()) if avail is not None else (1920, 1080)
        fit_s = min(1.0, max(480, mon_w - 80) / float(self.scene_w), max(320, mon_h - 180) / float(self.scene_h))
        self.resize(max(520, int(round(self.scene_w * fit_s)) + 24), max(380, int(round(self.scene_h * fit_s)) + 104))
        self.setStyleSheet(_PLAYER_STYLESHEET)

        central = QWidget(self)
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 12, 12, 10)
        main_layout.setSpacing(10)

        self.canvas = SceneCanvasWidget(self)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        main_layout.addWidget(self.canvas)

        timeline_layout = QHBoxLayout()
        timeline_layout.setSpacing(12)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, self.total_frames - 1)
        self.slider.setValue(self.current_frame)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.valueChanged.connect(self._on_slider_moved)
        timeline_layout.addWidget(self.slider)
        main_layout.addLayout(timeline_layout)

        main_layout.addWidget(self._build_controls_bar())
        self._bind_shortcuts()

    def _setup_timer(self):
        """Starts the frame-stepping QTimer calibrated to scene fps."""
        self.timer = QTimer(self)
        self.timer.setInterval(int(round(1000.0 / self.fps)))
        self.timer.timeout.connect(self._advance_frame)
        self.timer.start()

    def _get_frame_surface(self, frame_idx: int) -> Surface:
        """Evaluates and caches Surface snapshot for frame_idx using the active scene pipeline."""
        frame_idx = max(0, min(self.total_frames - 1, frame_idx))
        if frame_idx in self._frame_cache:
            return self._frame_cache[frame_idx]
        if hasattr(self.scene, "screen") and hasattr(self.scene, "bg_color"):
            self.scene.screen.clear(self.scene.bg_color)
        if hasattr(self.scene, "render_frame"):
            self.scene.render_frame(frame_idx)
        elif hasattr(self.scene, "update_frame"):
            self.scene.update_frame(frame_idx)
        else:
            if hasattr(self.scene, "update"):
                self.scene.update(frame_idx)
            if hasattr(self.scene, "draw"):
                self.scene.draw(frame_idx)

        out_surf = self.scene.get_output_surface() if hasattr(self.scene, "get_output_surface") else self.scene.screen
        if (
            not self.is_scrubbing
            and getattr(self.scene, "enable_post_processing", False)
            and getattr(self.scene, "post_processor", None) is not None
        ):
            em_surf = self.scene.get_emissive_surface() if hasattr(self.scene, "get_emissive_surface") else None
            out_surf = self.scene.post_processor.process_surface(
                out_surf, time_sec=frame_idx / float(max(1, self.fps)), emissive_surface=em_surf
            )
        surf = out_surf.copy()
        if len(self._frame_cache) >= self.max_frame_cache:
            del self._frame_cache[next(iter(self._frame_cache))]
        self._frame_cache[frame_idx] = surf
        return surf

    def _render_current_frame(self):
        """Blits current frame surface and synchronizes slider and timecode labels."""
        self.canvas.set_frame_surface(self._get_frame_surface(self.current_frame), self.scene_w / float(self.scene_h))
        if not self.is_scrubbing:
            self.slider.blockSignals(True)
            self.slider.setValue(self.current_frame)
            self.slider.blockSignals(False)
        cur_sec = self.current_frame / float(self.fps)
        tot_sec = self.total_frames / float(self.fps)
        self.lbl_time.setText(f"{int(cur_sec // 60):02d}:{cur_sec % 60:05.2f} / {int(tot_sec // 60):02d}:{tot_sec % 60:05.2f}")
        self.lbl_frame.setText(f"Frame: {self.current_frame} / {self.total_frames}")

    def _advance_frame(self):
        """Advances playback one frame on each QTimer tick unless paused or scrubbing."""
        if self.paused or self.is_scrubbing:
            return
        self.current_frame += 1
        if self.current_frame >= self.total_frames:
            if self.loop:
                self.current_frame = 0
            else:
                self.current_frame = self.total_frames - 1
                self.paused = True
                self.btn_play.setText("▶ Play")
        self._render_current_frame()

    def _toggle_play(self):
        """Toggles playback pause/play state."""
        self.paused = not self.paused
        self.btn_play.setText("▶ Play" if self.paused else "⏸ Pause")

    def _rewind(self):
        """Rewinds playback to frame 0."""
        self.current_frame = 0
        self._render_current_frame()

    def _step_back(self):
        """Steps backward by 1 frame (with Shift) or 1 second."""
        step = 1 if (QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier) else max(1, self.fps)
        self.current_frame = max(0, self.current_frame - step)
        self.paused = True
        self.btn_play.setText("▶ Play")
        self._render_current_frame()

    def _step_fwd(self):
        """Steps forward by 1 frame (with Shift) or 1 second."""
        step = 1 if (QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier) else max(1, self.fps)
        self.current_frame = min(self.total_frames - 1, self.current_frame + step)
        self.paused = True
        self.btn_play.setText("▶ Play")
        self._render_current_frame()

    def _toggle_loop(self):
        """Toggles endless loop playback mode."""
        self.loop = not self.loop
        if self.loop:
            self.btn_loop.setText("🔁 Loop: ON")
            self.btn_loop.setStyleSheet("background-color: #142838; border-color: #00c8ff; color: #00f0ff;")
        else:
            self.btn_loop.setText("➡ Loop: OFF")
            self.btn_loop.setStyleSheet("background-color: #161e2e; border-color: #283548; color: #a0aec0;")

    def _toggle_fullscreen(self):
        """Switches window between fullscreen and normal mode."""
        if self.isFullScreen():
            self.showNormal()
            self.btn_fs.setText("⛶ Fullscreen")
        else:
            self.showFullScreen()
            self.btn_fs.setText("🗗 Exit Fullscreen")

    def _on_speed_changed(self, text: str):
        """Updates playback speed multiplier from dropdown selection."""
        self.playback_speed = float(text.replace("x", ""))
        self.timer.setInterval(max(1, int(round((1000.0 / self.fps) / self.playback_speed))))

    def _on_slider_pressed(self):
        """Marks scrubbing active on slider press."""
        self.is_scrubbing = True

    def _on_slider_released(self):
        """Marks scrubbing inactive on slider release."""
        self.is_scrubbing = False

    def _on_slider_moved(self, value: int):
        """Seeks current_frame when timeline slider value changes."""
        self.current_frame = value
        self._render_current_frame()

    def _reload_scene(self):
        """Flushes cached frames and re-runs scene.setup() and layout application."""
        self._frame_cache.clear()
        if hasattr(self.scene, "setup"):
            try:
                self.scene.setup()
            except (RuntimeError, ValueError, TypeError, AttributeError, OSError):
                pass
        if hasattr(self.scene, "layout"):
            try:
                self.scene.layout.apply()
            except (KeyError, ValueError, TypeError, AttributeError, OSError):
                pass
        self._render_current_frame()
        print(f"[QtVideoPlayer] Cache flushed. Scene reloaded at frame {self.current_frame}.")

    def closeEvent(self, event):
        """Stops playback timer and clears cached surfaces cleanly on window close."""
        if hasattr(self, "timer") and self.timer is not None:
            self.timer.stop()
        if hasattr(self, "_frame_cache"):
            self._frame_cache.clear()
        super().closeEvent(event)


def run_qt_player(scene, start_frame: int = 0):
    """Launches the modern PyQt6 Studio video player for any GameScene."""
    _require_pyqt6()
    app = QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QApplication(sys.argv)
    player = QtVideoPlayerWindow(scene, start_frame=start_frame)
    player.show()
    if owns_app:
        app.exec()
