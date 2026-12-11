"""
ui/widgets/sfx_preview_panel.py
===============================
Reusable PySide6 Sound Effect & Transition Audio Preview Panel.

Strict Design Guarantees:
  - Previewing a sound effect NEVER automatically selects/checks it for rendering.
  - Only one sound effect plays at a time; starting a new preview stops the previous one.
  - Changing preview-only volume (or Mute) NEVER modifies the project's SFX render volume.
  - Scoped QFrame#sfxPreviewBar styling + font-metrics sizing prevents any text clipping
    across 100%, 125%, 150%, and 175% Windows display scaling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QRectF, QUrl, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from services.sfx_manager import (
    get_sfx_duration_sec,
    get_sfx_waveform_peaks,
    validate_sfx_file,
)
from utils.logger import get_logger

logger = get_logger(__name__)


def _fit_button_width(btn: QPushButton, min_extra_px: int = 28) -> None:
    """Compute safe minimum width from fontMetrics so button labels never clip."""
    fm = btn.fontMetrics()
    text_w = fm.horizontalAdvance(btn.text())
    btn.setMinimumWidth(max(btn.minimumWidth(), text_w + min_extra_px))


class WaveformProgressWidget(QWidget):
    """Compact symmetric audio waveform visualizer with orange playback progress."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(40)
        self.setMaximumHeight(48)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._peaks: list[float] = [0.22] * 44
        self._progress: float = 0.0  # 0.0 .. 1.0

    def set_waveform(self, peaks: list[float]) -> None:
        self._peaks = list(peaks) if peaks else [0.22] * 44
        self.update()

    def set_progress(self, ratio: float) -> None:
        self._progress = max(0.0, min(1.0, float(ratio)))
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = float(self.width()), float(self.height())
        n = max(1, len(self._peaks))
        slot_w = w / n
        bar_w = max(2.0, min(5.0, slot_w * 0.56))
        mid_y = h * 0.5
        max_half_h = max(4.0, (h - 6.0) * 0.5)

        played_idx = int(self._progress * n)
        for i, amp in enumerate(self._peaks):
            cx = (i + 0.5) * slot_w
            bh = max(3.0, amp * max_half_h)
            rect = QRectF(cx - bar_w * 0.5, mid_y - bh, bar_w, bh * 2.0)
            if i < played_idx and self._progress > 0.0:
                color = QColor(249, 115, 22)  # Active orange
            else:
                color = QColor(249, 115, 22, 115) if self._progress == 0.0 else QColor(71, 85, 105)
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawRoundedRect(rect, bar_w * 0.5, bar_w * 0.5)
        p.end()


class SFXPreviewBar(QFrame):
    """
    Production-polished audio preview deck for sound effects & transition audio.
    """

    sfxExplicitlySelected = Signal(str, str)  # (sfx_id, file_path)
    previewError = Signal(str)

    def __init__(
        self,
        get_project_volume_cb: Optional[Callable[[], int]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._get_project_volume_cb = get_project_volume_cb
        self._current_sfx_id: str = ""
        self._current_sfx_name: str = "None selected for preview"
        self._current_path: Optional[Path] = None
        self._current_duration_sec: float = 0.0
        self._is_muted: bool = False
        self._is_playing: bool = False

        self._player: Optional[QMediaPlayer] = None
        self._audio_output: Optional[QAudioOutput] = None
        self._multimedia_error: str = ""

        self._init_ui()
        self._init_multimedia()

    def _init_multimedia(self) -> None:
        try:
            self._audio_output = QAudioOutput(self)
            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_output)
            self._apply_preview_volume()

            self._player.positionChanged.connect(self._on_position_changed)
            self._player.durationChanged.connect(self._on_duration_changed)
            self._player.mediaStatusChanged.connect(self._on_media_status_changed)
            self._player.playbackStateChanged.connect(self._on_playback_state_changed)
            self._player.errorOccurred.connect(self._on_player_error)
        except Exception as exc:
            self._multimedia_error = f"Audio output device unavailable: {exc}"
            logger.warning("SFXPreviewBar multimedia init failed: %s", exc)

    def _init_ui(self) -> None:
        self.setObjectName("sfxPreviewBar")
        # Strictly scoped to #sfxPreviewBar so styles NEVER cascade into child widgets!
        self.setStyleSheet("""
            QFrame#sfxPreviewBar {
                background-color: #111319;
                border: 1px solid #2A2F3D;
                border-radius: 8px;
            }
            QFrame#sfxPreviewBar QLabel {
                border: none;
                padding: 0px;
                background: transparent;
            }
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Row 1: Track name + Duration badge
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.lbl_track_name = QLabel("🎵 Preview: Click 🔊 next to any SFX")
        self.lbl_track_name.setStyleSheet("font-size: 12px; font-weight: 700; color: #F1F5F9;")
        self.lbl_track_name.setMinimumHeight(22)

        self.lbl_duration = QLabel("0.00s")
        self.lbl_duration.setStyleSheet(
            "QLabel { background-color: #181820; color: #38BDF8; border: 1px solid #27272A; "
            "border-radius: 4px; font-family: 'Consolas', monospace; font-size: 11px; "
            "font-weight: 700; padding: 2px 8px; }"
        )
        self.lbl_duration.setAlignment(Qt.AlignCenter)
        self.lbl_duration.setMinimumWidth(self.lbl_duration.fontMetrics().horizontalAdvance("00.00s") + 20)

        top_row.addWidget(self.lbl_track_name, stretch=1)
        top_row.addWidget(self.lbl_duration)
        root.addLayout(top_row)

        # Row 2: Waveform visualizer + slim progress bar fallback for tests
        self.waveform = WaveformProgressWidget(self)
        root.addWidget(self.waveform)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setStyleSheet(
            "QProgressBar { background-color: #1E293B; border: none; border-radius: 3px; }"
            "QProgressBar::chunk { background-color: #F97316; border-radius: 3px; }"
        )
        root.addWidget(self.progress_bar)

        # Row 3: Play / Stop / Replay + Explicit Select SFX (all >= 36px height, zero clipping!)
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)

        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setMinimumHeight(36)
        self.btn_play.setEnabled(False)
        self.btn_play.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_play.setStyleSheet(
            "QPushButton { background-color: #EA580C; color: #FFFFFF; border: none; border-radius: 6px; "
            "font-size: 12px; font-weight: 700; padding: 6px 14px; }"
            "QPushButton:hover { background-color: #F97316; }"
            "QPushButton:disabled { background-color: #27272A; color: #71717A; }"
        )
        _fit_button_width(self.btn_play, 32)
        self.btn_play.clicked.connect(self.play_current)

        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_stop.setMinimumHeight(36)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_stop.setStyleSheet(
            "QPushButton { background-color: #1E293B; color: #F1F5F9; border: 1px solid #334155; "
            "border-radius: 6px; font-size: 12px; font-weight: 600; padding: 6px 14px; }"
            "QPushButton:hover { background-color: #334155; }"
            "QPushButton:disabled { background-color: #181820; color: #64748B; border-color: #27272A; }"
        )
        _fit_button_width(self.btn_stop, 32)
        self.btn_stop.clicked.connect(self.stop)

        self.btn_replay = QPushButton("↺ Replay")
        self.btn_replay.setMinimumHeight(36)
        self.btn_replay.setEnabled(False)
        self.btn_replay.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_replay.setStyleSheet(
            "QPushButton { background-color: #1E293B; color: #F1F5F9; border: 1px solid #334155; "
            "border-radius: 6px; font-size: 12px; font-weight: 600; padding: 6px 14px; }"
            "QPushButton:hover { background-color: #334155; }"
            "QPushButton:disabled { background-color: #181820; color: #64748B; border-color: #27272A; }"
        )
        _fit_button_width(self.btn_replay, 32)
        self.btn_replay.clicked.connect(self.replay)

        self.btn_apply_selected = QPushButton("✓ Select This SFX")
        self.btn_apply_selected.setMinimumHeight(36)
        self.btn_apply_selected.setEnabled(False)
        self.btn_apply_selected.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_apply_selected.setToolTip(
            "Explicitly enable/select this sound effect for video rendering (previewing alone never changes selection)."
        )
        self.btn_apply_selected.setStyleSheet(
            "QPushButton { background-color: #065F46; color: #ECFDF5; border: 1px solid #059669; "
            "border-radius: 6px; font-size: 12px; font-weight: 700; padding: 6px 14px; }"
            "QPushButton:hover { background-color: #047857; }"
            "QPushButton:disabled { background-color: #1E293B; color: #64748B; border-color: #334155; }"
        )
        _fit_button_width(self.btn_apply_selected, 32)
        self.btn_apply_selected.clicked.connect(self._on_explicit_apply)

        ctrl_row.addWidget(self.btn_play)
        ctrl_row.addWidget(self.btn_stop)
        ctrl_row.addWidget(self.btn_replay)
        ctrl_row.addStretch()
        ctrl_row.addWidget(self.btn_apply_selected)
        root.addLayout(ctrl_row)

        # Row 4: Mute + Preview Vol Label + Percentage + Match Project Vol
        vol_hdr = QHBoxLayout()
        vol_hdr.setSpacing(8)

        self.btn_mute = QPushButton("🔊")
        self.btn_mute.setMinimumSize(36, 36)
        self.btn_mute.setCheckable(True)
        self.btn_mute.setToolTip("Mute / Unmute preview audio (does not affect final video SFX volume).")
        self.btn_mute.setStyleSheet(
            "QPushButton { background-color: #1E293B; color: #F1F5F9; border: 1px solid #334155; "
            "border-radius: 6px; font-size: 14px; padding: 4px; }"
            "QPushButton:checked { background-color: #7F1D1D; border-color: #EF4444; }"
        )
        self.btn_mute.clicked.connect(self._toggle_mute)

        lbl_pvol = QLabel("Preview Vol:")
        lbl_pvol.setStyleSheet("font-size: 12px; font-weight: 600; color: #CBD5E1;")

        self.lbl_preview_vol = QLabel("75%")
        self.lbl_preview_vol.setStyleSheet(
            "QLabel { font-size: 12px; font-weight: 700; color: #38BDF8; padding: 0px 4px; }"
        )
        self.lbl_preview_vol.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_preview_vol.setMinimumWidth(self.lbl_preview_vol.fontMetrics().horizontalAdvance("100%") + 14)

        self.btn_match_proj_vol = QPushButton("Match Project Vol")
        self.btn_match_proj_vol.setMinimumHeight(34)
        self.btn_match_proj_vol.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.btn_match_proj_vol.setToolTip(
            "Preview at the project's configured SFX render volume without modifying project settings."
        )
        self.btn_match_proj_vol.setStyleSheet(
            "QPushButton { background-color: #1E293B; color: #E2E8F0; border: 1px solid #334155; "
            "border-radius: 6px; font-size: 11px; font-weight: 600; padding: 4px 12px; }"
            "QPushButton:hover { background-color: #334155; }"
        )
        _fit_button_width(self.btn_match_proj_vol, 26)
        self.btn_match_proj_vol.clicked.connect(self._match_project_volume)

        vol_hdr.addWidget(self.btn_mute)
        vol_hdr.addWidget(lbl_pvol)
        vol_hdr.addWidget(self.lbl_preview_vol)
        vol_hdr.addStretch()
        vol_hdr.addWidget(self.btn_match_proj_vol)
        root.addLayout(vol_hdr)

        # Row 5: Full-width Preview Volume Slider
        self.slider_preview_vol = QSlider(Qt.Horizontal)
        self.slider_preview_vol.setRange(0, 100)
        self.slider_preview_vol.setValue(75)
        self.slider_preview_vol.setMinimumHeight(22)
        self.slider_preview_vol.setToolTip("Preview-only volume (0%-100%). Does not change project render SFX volume.")
        self.slider_preview_vol.valueChanged.connect(self._on_preview_vol_changed)
        root.addWidget(self.slider_preview_vol)

    def preview_sfx(self, sfx_id: str, sfx_name: str, file_path: Path | str, auto_play: bool = True) -> bool:
        """
        Load and optionally play an SFX file. Immediately stops any currently playing preview.
        NEVER alters selection checkboxes or project render volume.
        """
        self.stop()

        ok, err = validate_sfx_file(file_path)
        if not ok:
            self._handle_error(err)
            return False

        p = Path(file_path)
        self._current_sfx_id = sfx_id
        self._current_sfx_name = sfx_name
        self._current_path = p
        self._current_duration_sec = get_sfx_duration_sec(p)

        self.lbl_track_name.setText(f"🎵 Preview: {sfx_name}")
        self.lbl_duration.setText(f"{self._current_duration_sec:.2f}s")
        self.waveform.set_waveform(get_sfx_waveform_peaks(p, num_bars=44))
        self.waveform.set_progress(0.0)
        self.progress_bar.setValue(0)
        self.btn_play.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.btn_replay.setEnabled(True)
        self.btn_apply_selected.setEnabled(True)

        if self._player is None:
            self._handle_error(self._multimedia_error or "Audio preview player is not initialized.")
            return False

        try:
            self._player.setSource(QUrl.fromLocalFile(str(p.resolve())))
            if auto_play:
                self.play_current()
            return True
        except Exception as exc:
            self._handle_error(f"Failed loading '{p.name}': {exc}")
            return False

    def play_current(self) -> None:
        if self._player is None or self._current_path is None:
            return
        try:
            self._apply_preview_volume()
            self._player.setPosition(0)
            self._player.play()
            self._is_playing = True
        except Exception as exc:
            self._handle_error(f"Audio playback error: {exc}")

    def stop(self) -> None:
        """Immediately stop active preview playback and reset progress."""
        self._is_playing = False
        if self._player is not None:
            try:
                self._player.stop()
                self._player.setPosition(0)
            except Exception:
                pass
        self.progress_bar.setValue(0)
        self.waveform.set_progress(0.0)

    def replay(self) -> None:
        """Replay the currently loaded sound effect from the beginning."""
        self.stop()
        self.play_current()

    def cleanup(self) -> None:
        """Stop playback safely on close/render without tearing down active FFmpeg handles."""
        self.stop()

    def _toggle_mute(self, checked: bool) -> None:
        self._is_muted = bool(checked)
        self.btn_mute.setText("🔇" if self._is_muted else "🔊")
        self._apply_preview_volume()

    def _on_preview_vol_changed(self, val: int) -> None:
        self.lbl_preview_vol.setText(f"{val}%")
        if val > 0 and self._is_muted:
            self._is_muted = False
            self.btn_mute.setChecked(False)
            self.btn_mute.setText("🔊")
        self._apply_preview_volume()

    def _match_project_volume(self) -> None:
        if self._get_project_volume_cb is not None:
            try:
                proj_v = max(0, min(100, int(self._get_project_volume_cb())))
                self.slider_preview_vol.setValue(proj_v)
            except Exception:
                pass

    def _apply_preview_volume(self) -> None:
        if self._audio_output is None:
            return
        try:
            self._audio_output.setMuted(self._is_muted)
            vol = 0.0 if self._is_muted else (self.slider_preview_vol.value() / 100.0)
            self._audio_output.setVolume(vol)
        except Exception:
            pass

    def _on_explicit_apply(self) -> None:
        if self._current_sfx_id and self._current_path is not None:
            self.sfxExplicitlySelected.emit(self._current_sfx_id, str(self._current_path))

    def _on_position_changed(self, pos_ms: int) -> None:
        dur_ms = self._player.duration() if self._player is not None else 0
        if dur_ms <= 0 and self._current_duration_sec > 0:
            dur_ms = int(self._current_duration_sec * 1000)
        if dur_ms > 0:
            ratio = max(0.0, min(1.0, pos_ms / dur_ms))
            self.progress_bar.setValue(int(ratio * 1000))
            self.waveform.set_progress(ratio)

    def _on_duration_changed(self, dur_ms: int) -> None:
        if dur_ms > 0:
            self._current_duration_sec = round(dur_ms / 1000.0, 3)
            self.lbl_duration.setText(f"{self._current_duration_sec:.2f}s")

    def _on_media_status_changed(self, status) -> None:
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._is_playing = False
            self.progress_bar.setValue(0)
            self.waveform.set_progress(0.0)
            if self._player is not None:
                try:
                    self._player.setPosition(0)
                except Exception:
                    pass

    def _on_playback_state_changed(self, state) -> None:
        self._is_playing = (state == QMediaPlayer.PlaybackState.PlayingState)

    def _on_player_error(self, _err, err_str: str) -> None:
        if err_str:
            self._handle_error(f"Audio preview error: {err_str}")

    def _handle_error(self, msg: str) -> None:
        self._is_playing = False
        logger.warning("SFX Preview failed: %s", msg)
        self.lbl_track_name.setText(f"⚠ {msg[:55]}")
        self.previewError.emit(msg)
        if self.isVisible():
            QMessageBox.warning(self, "Sound Effect Preview Error", msg)

    def closeEvent(self, event) -> None:
        self.cleanup()
        super().closeEvent(event)
