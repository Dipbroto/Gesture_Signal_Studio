"""
gui/main_window.py — Main Application Window

PySide6 QMainWindow that ties together:
  • Camera feed (left panel)
  • Signal processing plots (right panel)
  • Mode selector (top bar)
  • Parameter display (bottom bar)
"""

import os
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QLabel, QPushButton, QButtonGroup,
    QStatusBar, QGroupBox, QSizePolicy,
)
from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QKeyEvent

from gui.video_widget import VideoWidget
from gui.plot_widgets import (
    SignalGeneratorPlot, ConvolutionPlot, FourierPlot,
    SamplingPlot, FilterPlot, TransformPlot, SignalMatchPlot,
    ImageFilterPlot
)
from gesture_mapping import (
    Mode, MODE_NAMES, MODE_ICONS, MODE_COLORS_HEX, ModeManager,
    GestureState,
)


class MainWindow(QMainWindow):
    """
    Main application window for Gesture Signal Studio.

    Layout:
    ┌───────────────────────────────────────────────────┐
    │  [Mode 1] [Mode 2] [Mode 3] [Mode 4] [Mode 5] [Mode 6]  │  ← Mode bar
    ├─────────────────────┬─────────────────────────────┤
    │                     │                             │
    │   Camera Feed       │   Signal Processing Plots   │
    │   (VideoWidget)     │   (mode-specific plot)      │
    │                     │                             │
    ├─────────────────────┴─────────────────────────────┤
    │  Parameters: freq=5.0 Hz | amp=1.0 | ...          │  ← Param bar
    ├───────────────────────────────────────────────────┤
    │  Status bar                                       │
    └───────────────────────────────────────────────────┘
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Gesture Signal Studio — Hand-Controlled DSP Lab")
        self.setMinimumSize(1200, 700)
        self.resize(1400, 800)

        # Load QSS stylesheet
        qss_path = os.path.join(os.path.dirname(__file__), "style.qss")
        if os.path.exists(qss_path):
            with open(qss_path, "r", encoding="utf-8") as f:
                self.setStyleSheet(f.read())

        self.mode_manager = ModeManager()

        self._setup_ui()
        self._setup_status_bar()

    def _setup_ui(self):
        """Build the entire UI layout."""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 4)
        main_layout.setSpacing(6)

        # ── Title + Mode bar ────────────────────────────────────
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        title = QLabel("Gesture Signal Studio")
        title.setObjectName("title_label")
        top_bar.addWidget(title)
        top_bar.addStretch()

        # Mode buttons
        self.mode_buttons = {}
        self.mode_button_group = QButtonGroup(self)
        self.mode_button_group.setExclusive(True)

        for mode in Mode:
            btn = QPushButton(f"{MODE_ICONS[mode]} {mode.value}. {MODE_NAMES[mode]}")
            btn.setObjectName(f"mode_btn_{mode.value}")
            btn.setCheckable(True)
            btn.setToolTip(f"Switch to {MODE_NAMES[mode]} mode (key: {mode.value})")
            btn.clicked.connect(lambda checked, m=mode: self._on_mode_changed(m))
            self.mode_buttons[mode] = btn
            self.mode_button_group.addButton(btn)
            top_bar.addWidget(btn)

        # Default mode
        self.mode_buttons[Mode.SIGNAL_GENERATOR].setChecked(True)
        main_layout.addLayout(top_bar)

        # ── Main content: camera + plots ────────────────────────
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left: Camera feed
        camera_group = QGroupBox("Camera Feed")
        camera_layout = QVBoxLayout(camera_group)
        self.video_widget = VideoWidget()
        camera_layout.addWidget(self.video_widget)

        # Hand status labels under camera
        self.hand_status_label = QLabel("Show your hands to the camera")
        self.hand_status_label.setObjectName("status_label")
        self.hand_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        camera_layout.addWidget(self.hand_status_label)

        # Guide label under status
        self.guide_label = QLabel()
        self.guide_label.setObjectName("guide_label")
        self.guide_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.guide_label.setWordWrap(True)
        self.guide_label.setStyleSheet("padding: 10px; background-color: rgba(0, 0, 0, 0.2); border-radius: 5px;")
        camera_layout.addWidget(self.guide_label)
        camera_layout.addStretch()

        splitter.addWidget(camera_group)

        # Right: Plots (stacked, one per mode — only active one visible)
        plot_group = QGroupBox("Signal Processing")
        plot_layout = QVBoxLayout(plot_group)

        self.plot_widgets = {
            Mode.SIGNAL_GENERATOR:   SignalGeneratorPlot(),
            Mode.CONVOLUTION:        ConvolutionPlot(),
            Mode.FOURIER_LAB:        FourierPlot(),
            Mode.SAMPLING:           SamplingPlot(),
            Mode.FILTER_DESIGN:      FilterPlot(),
            Mode.TRANSFORM_EXPLORER: TransformPlot(),
            Mode.SIGNAL_MATCH_GAME:  SignalMatchPlot(),
            Mode.IMAGE_FILTER:       ImageFilterPlot(),
        }

        for mode, pw in self.plot_widgets.items():
            pw.setVisible(mode == Mode.SIGNAL_GENERATOR)
            plot_layout.addWidget(pw)

        splitter.addWidget(plot_group)
        splitter.setStretchFactor(0, 2)    # camera: 40%
        splitter.setStretchFactor(1, 3)    # plots:  60%

        main_layout.addWidget(splitter, stretch=1)

        # ── Parameter display bar ───────────────────────────────
        param_bar = QHBoxLayout()
        self.mode_label = QLabel()
        self.mode_label.setObjectName("mode_label")
        self._update_mode_label()
        param_bar.addWidget(self.mode_label)

        param_bar.addStretch()

        self.param_label = QLabel("Parameters: —")
        self.param_label.setObjectName("param_label")
        param_bar.addWidget(self.param_label)

        main_layout.addLayout(param_bar)

    def _setup_status_bar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage(
            "Keys 1-8: switch modes  |  Q: quit  |  "
            "Left hand: primary control  |  Right hand: secondary control"
        )

    def _update_mode_label(self):
        mode = self.mode_manager.current_mode
        icon = MODE_ICONS[mode]
        name = MODE_NAMES[mode]
        color = MODE_COLORS_HEX[mode]
        self.mode_label.setText(f"{icon}  {name}")
        self.mode_label.setStyleSheet(
            f"color: {color}; border: 1px solid {color}; "
            f"background-color: rgba(255,255,255,0.05);"
        )

        guides = {
            Mode.SIGNAL_GENERATOR: (
                "<b>Left Hand (Signal A):</b><br>"
                "• Y-axis: Frequency<br>"
                "• Pinch: Amplitude<br>"
                "• Wrist Angle: Phase<br>"
                "• Fingers: Waveform<br>"
                "• Fist: Multiply (Default: Add)<br><br>"
                "<b>Right Hand (Signal B):</b><br>"
                "• Y-axis: Frequency<br>"
                "• Pinch: Amplitude<br>"
                "• Wrist Angle: Phase<br>"
                "• Fingers: Waveform"
            ),
            Mode.CONVOLUTION: (
                "<b>Left Hand (Input x[n]):</b><br>"
                "• Y-axis: Signal Duration<br>"
                "• Fingers: Input Shape<br>"
                "• Pinch: Freeze Animation<br><br>"
                "<b>Right Hand (Kernel h[n]):</b><br>"
                "• Y-axis: Kernel Width<br>"
                "• Fingers: Kernel Shape<br>"
                "• Pinch: Freeze Animation"
            ),
            Mode.FOURIER_LAB: (
                "<b>Left Hand:</b><br>"
                "• Y-axis: Signal Frequency<br>"
                "• Pinch: Zoom Plot<br>"
                "• Fingers: Windowing Function<br><br>"
                "<b>Right Hand:</b><br>"
                "• Y-axis: Amplitude<br>"
                "• Fingers: Harmonic Count / Target Waveform<br>"
                "• Pinch: Show DFT vs FFT comparison"
            ),
            Mode.SAMPLING: (
                "<b>Left Hand (ADC):</b><br>"
                "• Y-axis: Sampling Rate<br>"
                "• Pinch: Quantization Bits<br>"
                "• Fingers: Signal Type<br><br>"
                "<b>Right Hand (Signal):</b><br>"
                "• Y-axis: Signal Frequency<br>"
                "• Pinch: Show ZOH / FOH Reconstruction"
            ),
            Mode.FILTER_DESIGN: (
                "<b>Left Hand:</b><br>"
                "• X-axis: Cutoff Frequency<br>"
                "• Y-axis: Filter Order<br>"
                "• Fingers: Filter Response (Low/High/Band)<br><br>"
                "<b>Right Hand:</b><br>"
                "• X-axis: Bandwidth<br>"
                "• Fingers: Filter Design (Butter/Cheby/etc)<br>"
                "• Pinch: Apply to Audio (Warning: Loud!)"
            ),
            Mode.TRANSFORM_EXPLORER: (
                "<b>Left Hand (Poles):</b><br>"
                "• Pinch & Drag: Place Pole<br>"
                "• Fingers: s-plane (Continuous) vs z-plane (Discrete)<br>"
                "• Fist: 3D View<br><br>"
                "<b>Right Hand (Zeros):</b><br>"
                "• Pinch & Drag: Place Zero<br>"
                "• Fist: Clear All Poles & Zeros"
            ),
            Mode.SIGNAL_MATCH_GAME: (
                "<b>Left Hand (Your Signal):</b><br>"
                "• Y-axis: Frequency<br>"
                "• Pinch: Amplitude<br>"
                "• Wrist Angle: Phase<br>"
                "• Fingers: Waveform<br><br>"
                "<b>Right Hand (Game Controls):</b><br>"
                "• Pinch: View Solution<br>"
                "• Fist: Skip / New Target"
            ),
            Mode.IMAGE_FILTER: (
                "<b>Right Hand:</b><br>"
                "• Fist: Capture/Refresh Snapshot<br><br>"
                "<b>Left Hand:</b><br>"
                "• Fingers (1-5): Select Filter<br>"
                "• Pinch / Y-Axis: Intensity"
            )
        }
        
        self.guide_label.setText(
            f"<h3 style='color: {color}; margin-bottom: 5px; margin-top: 0px;'>{name} Guide</h3>"
            f"<p style='color: #c8c8d8; font-size: 14px; line-height: 1.4;'>{guides.get(mode, '')}</p>"
        )

    def _on_mode_changed(self, mode: Mode):
        """Switch the active mode."""
        self.mode_manager.set_mode(mode.value)

        # Show/hide plot widgets
        for m, pw in self.plot_widgets.items():
            pw.setVisible(m == mode)

        self._update_mode_label()

    def keyPressEvent(self, event: QKeyEvent):
        """Handle keyboard shortcuts for mode switching."""
        key = event.key()

        # Keys 1–8 → switch modes
        if Qt.Key.Key_1 <= key <= Qt.Key.Key_8:
            mode_num = key - Qt.Key.Key_1 + 1
            self.mode_manager.set_mode(mode_num)
            mode = Mode(mode_num)
            self.mode_buttons[mode].setChecked(True)
            self._on_mode_changed(mode)
            return

        # Q → quit
        if key == Qt.Key.Key_Q:
            self.close()
            return

        super().keyPressEvent(event)

    @Slot(object)
    def on_gesture_updated(self, gesture_state: GestureState):
        """
        Receive gesture state from VideoWorker.
        Extract parameters and update plots.
        """
        params = self.mode_manager.extract_parameters(gesture_state)
        self._update_param_display(params)
        # Plot updating is done by main.py using the params + engine
        # (this method is connected in main.py)

    def _update_param_display(self, params: dict):
        """Update the parameter display bar with current values."""
        # Filter out non-display keys
        skip = {"left_detected", "right_detected", "input_pos", "kernel_pos"}
        display = []
        for k, v in params.items():
            if k in skip:
                continue
            if isinstance(v, float):
                display.append(f"{k}={v:.2f}")
            elif isinstance(v, bool):
                display.append(f"{k}={'✓' if v else '✗'}")
            elif v is not None:
                display.append(f"{k}={v}")
        self.param_label.setText("  |  ".join(display) if display else "—")

    def update_hand_status(self, gesture_state: GestureState):
        """Update the hand detection status label."""
        parts = []
        if gesture_state.left.detected:
            parts.append(f"Left ✓ ({gesture_state.left.finger_count} fingers)")
        if gesture_state.right.detected:
            parts.append(f"Right ✓ ({gesture_state.right.finger_count} fingers)")
        if not parts:
            self.hand_status_label.setText("No hands detected — show your hands!")
            self.hand_status_label.setStyleSheet("color: #ff6b6b;")
        else:
            self.hand_status_label.setText("  |  ".join(parts))
            self.hand_status_label.setStyleSheet("color: #6bff6b;")

    def get_active_plot(self):
        """Return the currently visible plot widget."""
        return self.plot_widgets[self.mode_manager.current_mode]

    def closeEvent(self, event):
        """Ensure clean shutdown."""
        event.accept()
