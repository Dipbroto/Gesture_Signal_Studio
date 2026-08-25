"""
gui/video_widget.py — Camera Feed Display Widget

Converts QImage frames from the VideoWorker into a PySide6 widget
that displays the annotated camera feed.
"""

from PySide6.QtWidgets import QLabel, QSizePolicy
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QImage, QPixmap


class VideoWidget(QLabel):
    """
    Displays the annotated camera feed received from VideoWorker.

    Scales the image to fit while maintaining aspect ratio.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 240)
        self.setStyleSheet("""
            background-color: #0a0a18;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
        """)
        self.setText("Waiting for camera...")

    @Slot(QImage)
    def update_frame(self, qimage: QImage):
        """Receive a new frame and display it scaled to widget size."""
        pixmap = QPixmap.fromImage(qimage)
        scaled = pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)
