"""
audio_dsp.py — Real-Time Audio Processing

Captures audio from the microphone, applies DSP filters in real-time,
and optionally plays back the filtered output.

Signal processing concepts:
  • Real-time FIR / IIR filtering of audio streams
  • Gain control (amplitude scaling)
  • Spectral analysis of audio (FFT of mic signal)
"""

import numpy as np
import sounddevice as sd
import threading


# ═══════════════════════════════════════════════════════════════
#  AUDIO PROCESSOR
# ═══════════════════════════════════════════════════════════════

class AudioProcessor:
    """
    Real-time audio capture and filtering.

    Uses sounddevice for low-latency I/O. Filter coefficients (b, a)
    can be updated on-the-fly from the GUI thread.
    """

    def __init__(self, sample_rate=44100, block_size=1024):
        self.sample_rate = sample_rate
        self.block_size = block_size

        # Filter coefficients (identity by default: no filtering)
        self._b = np.array([1.0])
        self._a = np.array([1.0])
        self._lock = threading.Lock()

        # Filter state (for continuous filtering across blocks)
        self._zi = None

        # Gain
        self.gain = 1.0

        # Output buffers for visualisation
        self.input_buffer = np.zeros(block_size * 4)
        self.output_buffer = np.zeros(block_size * 4)

        # FFT of latest input block
        self.input_fft = np.zeros(block_size // 2 + 1)

        # Stream
        self._stream = None
        self._active = False

    def set_filter(self, b, a):
        """Thread-safe update of filter coefficients."""
        from scipy.signal import lfilter_zi
        with self._lock:
            self._b = np.array(b, dtype=np.float64)
            self._a = np.array(a, dtype=np.float64)
            try:
                self._zi = lfilter_zi(self._b, self._a) * 0.0
            except Exception:
                self._zi = None

    def clear_filter(self):
        """Reset to identity (pass-through)."""
        with self._lock:
            self._b = np.array([1.0])
            self._a = np.array([1.0])
            self._zi = None

    def _audio_callback(self, indata, outdata, frames, time_info, status):
        """Called by sounddevice for each audio block."""
        from scipy.signal import lfilter

        audio_in = indata[:, 0].copy()  # mono

        with self._lock:
            b, a = self._b.copy(), self._a.copy()
            zi = self._zi.copy() if self._zi is not None else None

        # Apply filter
        try:
            if zi is not None:
                filtered, self._zi_out = lfilter(b, a, audio_in, zi=zi)
                with self._lock:
                    self._zi = self._zi_out
            else:
                filtered = lfilter(b, a, audio_in)
        except Exception:
            filtered = audio_in

        # Apply gain
        filtered = filtered * self.gain

        # Store for visualisation
        self.input_buffer = np.roll(self.input_buffer, -frames)
        self.input_buffer[-frames:] = audio_in

        self.output_buffer = np.roll(self.output_buffer, -frames)
        self.output_buffer[-frames:] = filtered

        # FFT of input
        self.input_fft = np.abs(np.fft.rfft(audio_in)) / frames

        # Output
        outdata[:, 0] = np.clip(filtered, -1.0, 1.0)

    def start(self):
        """Start audio stream (input → process → output)."""
        if self._active:
            return

        try:
            self._stream = sd.Stream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1,
                dtype='float32',
                callback=self._audio_callback,
            )
            self._stream.start()
            self._active = True
        except Exception as e:
            print(f"Audio stream error: {e}")
            self._active = False

    def stop(self):
        """Stop audio stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._active = False

    @property
    def is_active(self):
        return self._active


# ═══════════════════════════════════════════════════════════════
#  STANDALONE TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import time as _time

    print("=== Audio DSP Test ===")
    print("Recording and playing back with a low-pass filter.")
    print("Press Ctrl+C to stop.\n")

    processor = AudioProcessor(sample_rate=44100, block_size=1024)

    # Design a simple low-pass filter at 2000 Hz
    from scipy.signal import butter
    b, a = butter(4, 2000, btype='low', fs=44100)
    processor.set_filter(b, a)
    processor.gain = 0.8

    processor.start()

    try:
        while True:
            _time.sleep(0.5)
            rms = np.sqrt(np.mean(processor.input_buffer ** 2))
            print(f"  Input RMS: {rms:.4f}", end="\r")
    except KeyboardInterrupt:
        pass

    processor.stop()
    print("\nDone.")
