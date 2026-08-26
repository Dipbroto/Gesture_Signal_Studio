import numpy as np
import scipy.signal as scisig
import matplotlib.pyplot as plt

class SignalGenerator:
    @staticmethod
    def generate(waveform: str, freq: float, amplitude: float, phase: float, duration: float, sample_rate: float):
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        omega = 2 * np.pi * freq

        if waveform == 'sine':
            sig = amplitude * np.sin(omega * t + phase)
        elif waveform == 'square':
            sig = amplitude * scisig.square(omega * t + phase)
        elif waveform == 'sawtooth':
            sig = amplitude * scisig.sawtooth(omega * t + phase)
        elif waveform == 'triangle':
            sig = amplitude * scisig.sawtooth(omega * t + phase, width=0.5)
        else:
            raise ValueError(f"Unknown waveform: {waveform}")

        return t, sig


def add_signals(sig1: np.ndarray, sig2: np.ndarray) -> np.ndarray:
    if len(sig1) != len(sig2):
        raise ValueError("Signals must have the same length for addition.")
    return sig1 + sig2

def multiply_signals(sig1: np.ndarray, sig2: np.ndarray) -> np.ndarray:
    if len(sig1) != len(sig2):
        raise ValueError("Signals must have the same length for multiplication.")
    return sig1 * sig2

def scale_signal(signal: np.ndarray, factor: float) -> np.ndarray:
    return signal * factor

def time_shift(t: np.ndarray, signal: np.ndarray, shift: float):
    t_shifted = t + shift
    return t_shifted, signal

def time_reverse(t: np.ndarray, signal: np.ndarray):
    return -t[::-1], signal[::-1]

def even_component(t: np.ndarray, signal: np.ndarray) -> np.ndarray:
    t_rev, sig_rev = time_reverse(t, signal)
    sig_rev_interp = np.interp(t, t_rev, sig_rev, left=0, right=0)
    return 0.5 * (signal + sig_rev_interp)

def odd_component(t: np.ndarray, signal: np.ndarray) -> np.ndarray:
    t_rev, sig_rev = time_reverse(t, signal)
    sig_rev_interp = np.interp(t, t_rev, sig_rev, left=0, right=0)
    return 0.5 * (signal - sig_rev_interp)


def unit_impulse(n: np.ndarray, n0: int = 0) -> np.ndarray:
    return np.where(n == n0, 1.0, 0.0)

def unit_step(n: np.ndarray, n0: int = 0) -> np.ndarray:
    return np.where(n >= n0, 1.0, 0.0)

def ramp_signal(n: np.ndarray, n0: int = 0) -> np.ndarray:
    return np.maximum(0, n - n0)

def exponential_signal(n: np.ndarray, a: float, n0: int = 0) -> np.ndarray:
    step = unit_step(n, n0)
    shifted_n = n - n0
    sig = np.zeros_like(n, dtype=float)
    valid_idx = shifted_n >= 0
    sig[valid_idx] = np.power(a, shifted_n[valid_idx])
    return sig * step


class CircularBuffer:
    def __init__(self, size: int):
        self.size = size
        self.buffer = np.zeros(size)
        self.index = 0
        self.filled = False

    def push(self, value: float):
        self.buffer[self.index] = value
        self.index += 1
        if self.index >= self.size:
            self.index = 0
            self.filled = True

    def get_data(self) -> np.ndarray:
        if not self.filled:
            return self.buffer[:self.index]
        return np.concatenate((self.buffer[self.index:], self.buffer[:self.index]))


if __name__ == "__main__":

    sg = SignalGenerator()
    t, sine_wave = sg.generate('sine', freq=2, amplitude=1, phase=0, duration=2, sample_rate=500)
    _, square_wave = sg.generate('square', freq=2, amplitude=0.5, phase=0, duration=2, sample_rate=500)

    added_sig = add_signals(sine_wave, square_wave)
    mod_sig = multiply_signals(sine_wave, square_wave)

    plt.figure(figsize=(12, 10))

    plt.subplot(4, 2, 1)
    plt.plot(t, sine_wave)
    plt.title("Sine Wave: 2Hz")
    plt.grid(True)

    plt.subplot(4, 2, 2)
    plt.plot(t, square_wave)
    plt.title("Square Wave: 2Hz")
    plt.grid(True)

    plt.subplot(4, 2, 3)
    plt.plot(t, added_sig)
    plt.title("Addition: Sine + Square")
    plt.grid(True)

    plt.subplot(4, 2, 4)
    plt.plot(t, mod_sig)
    plt.title("Multiplication (AM): Sine * Square")
    plt.grid(True)

    t_sym = np.linspace(-2, 2, 1000)
    asym_sig = np.where(t_sym >= 0, np.exp(-t_sym), 0)
    even_part = even_component(t_sym, asym_sig)
    odd_part = odd_component(t_sym, asym_sig)

    plt.subplot(4, 2, 5)
    plt.plot(t_sym, asym_sig, label="Original")
    plt.plot(t_sym, even_part, '--', label="Even Part")
    plt.plot(t_sym, odd_part, ':', label="Odd Part")
    plt.title("Even and Odd Components")
    plt.legend()
    plt.grid(True)

    n = np.arange(-5, 15)
    impulse = unit_impulse(n, n0=2)
    step = unit_step(n, n0=2)
    ramp = ramp_signal(n, n0=2)
    exponential = exponential_signal(n, a=0.8, n0=2)

    plt.subplot(4, 2, 6)
    plt.stem(n, impulse, basefmt="b-")
    plt.title("Unit Impulse δ[n-2]")
    plt.grid(True)

    plt.subplot(4, 2, 7)
    plt.stem(n, step, basefmt="b-")
    plt.title("Unit Step u[n-2]")
    plt.grid(True)

    plt.subplot(4, 2, 8)
    plt.stem(n, exponential, basefmt="b-")
    plt.title("Exponential 0.8^(n-2) * u[n-2]")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    cb = CircularBuffer(size=5)
    print("Pushing elements to circular buffer (size 5):")
    for i in range(1, 8):
        cb.push(i)
        print(f"Pushed {i}, Buffer state (chronological): {cb.get_data()}")
