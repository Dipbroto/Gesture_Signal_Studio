import numpy as np
from PySide6.QtCore import QThread, Signal, QMutex
from audio_dsp import AudioProcessor


class AudioWorker(QThread):
    audio_data_ready = Signal(object)

    def __init__(self, sample_rate=44100, block_size=1024, parent=None):
        super().__init__(parent)
        self.processor = AudioProcessor(sample_rate, block_size)
        self._running = False
        self._mutex = QMutex()

    def set_filter(self, b, a):
        self.processor.set_filter(b, a)

    def clear_filter(self):
        self.processor.clear_filter()

    def set_gain(self, gain):
        self.processor.gain = gain

    def stop(self):
        self._running = False

    def run(self):
        self.processor.start()
        self._running = True

        while self._running:
            self.msleep(50)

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
