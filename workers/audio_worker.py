"""
workers/audio_worker.py — Audio Stream QThread Worker

Manages the sounddevice audio stream on a background thread.
Emits signals with audio buffers for visualisation.
"""

import numpy as np
from PySide6.QtCore import QThread, Signal, QMutex
from audio_dsp import AudioProcessor


class AudioWorker(QThread):
    """
    Background thread wrapper around AudioProcessor.

    Periodically emits audio buffer snapshots for the GUI to
    visualise waveforms and spectra.

    Signals:
        audio_data_ready(dict) — {'input': ndarray, 'output': ndarray,
                                   'fft': ndarray, 'rms': float}
    """

    audio_data_ready = Signal(object)

    def __init__(self, sample_rate=44100, block_size=1024, parent=None):
        super().__init__(parent)
        self.processor = AudioProcessor(sample_rate, block_size)
        self._running = False
        self._mutex = QMutex()

    def set_filter(self, b, a):
        """Thread-safe filter coefficient update."""
        self.processor.set_filter(b, a)

    def clear_filter(self):
        self.processor.clear_filter()

    def set_gain(self, gain):
        self.processor.gain = gain

    def stop(self):
        self._running = False

    def run(self):
        """Start the audio processor and emit periodic snapshots."""
        self.processor.start()
        self._running = True

        while self._running:
            self.msleep(50)  # 20 Hz update rate for visuals

            if not self.processor.is_active:
                continue

            data = {
                'input': self.processor.input_buffer.copy(),
                'output': self.processor.output_buffer.copy(),
                'fft': self.processor.input_fft.copy(),
                'rms': float(np.sqrt(np.mean(
                    self.processor.input_buffer ** 2))),
            }
            self.audio_data_ready.emit(data)

        self.processor.stop()
