import numpy as np
import scipy.signal as scisig
import matplotlib.pyplot as plt

class SignalGenerator:
    """
    Core signal generator class for generating basic continuous-time continuous-amplitude 
    waveform approximations.
    """
    
    @staticmethod
    def generate(waveform: str, freq: float, amplitude: float, phase: float, duration: float, sample_rate: float):
        """
        Generates a time-domain signal.
        
        Mathematical formulas:
        - Sine: x(t) = A * sin(2πft + φ)
        - Square: x(t) = A * sgn(sin(2πft + φ))
        - Sawtooth: x(t) = A * 2(t/T - floor(t/T + 1/2))
        - Triangle: x(t) = A * (2|2(t/T - floor(t/T + 1/2))| - 1)
        
        Args:
            waveform (str): Type of waveform ('sine', 'square', 'triangle', 'sawtooth').
            freq (float): Frequency in Hz (f).
            amplitude (float): Peak amplitude (A).
            phase (float): Phase shift in radians (φ).
            duration (float): Duration of the signal in seconds.
            sample_rate (float): Sampling rate in Hz.
            
        Returns:
            tuple: (t, signal) where t is the time vector and signal is the amplitude vector.
        """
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

# ==========================================
# Signal Operation Functions
# ==========================================

def add_signals(sig1: np.ndarray, sig2: np.ndarray) -> np.ndarray:
    """
    Adds two signals element-wise.
    y(t) = x1(t) + x2(t)
    """
    if len(sig1) != len(sig2):
        raise ValueError("Signals must have the same length for addition.")
    return sig1 + sig2

def multiply_signals(sig1: np.ndarray, sig2: np.ndarray) -> np.ndarray:
    """
    Multiplies two signals element-wise (Amplitude Modulation).
    y(t) = x1(t) * x2(t)
    """
    if len(sig1) != len(sig2):
        raise ValueError("Signals must have the same length for multiplication.")
    return sig1 * sig2

def scale_signal(signal: np.ndarray, factor: float) -> np.ndarray:
    """
    Scales a signal by a constant factor.
    y(t) = c * x(t)
    """
    return signal * factor

def time_shift(t: np.ndarray, signal: np.ndarray, shift: float):
    """
    Time shifts a signal by 'shift' seconds.
    y(t) = x(t - t0)
    
    Positive shift delays the signal (shifts right).
    Negative shift advances the signal (shifts left).
    """
    t_shifted = t + shift
    return t_shifted, signal

def time_reverse(t: np.ndarray, signal: np.ndarray):
    """
    Time reverses a signal.
    y(t) = x(-t)
    """
    return -t[::-1], signal[::-1]

def even_component(t: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """
    Computes the even component of a signal.
    xe(t) = 0.5 * [x(t) + x(-t)]
    
    Uses interpolation to evaluate x(-t) on the original time grid t.
    """
    t_rev, sig_rev = time_reverse(t, signal)
    # Interpolate the reversed signal back onto the original time grid
    sig_rev_interp = np.interp(t, t_rev, sig_rev, left=0, right=0)
    return 0.5 * (signal + sig_rev_interp)

def odd_component(t: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """
    Computes the odd component of a signal.
    xo(t) = 0.5 * [x(t) - x(-t)]
    
    Uses interpolation to evaluate x(-t) on the original time grid t.
    """
    t_rev, sig_rev = time_reverse(t, signal)
    sig_rev_interp = np.interp(t, t_rev, sig_rev, left=0, right=0)
    return 0.5 * (signal - sig_rev_interp)


# ==========================================
# Standard Test Signals (Discrete)
# ==========================================

def unit_impulse(n: np.ndarray, n0: int = 0) -> np.ndarray:
    """
    Discrete unit impulse function: δ[n - n0]
    δ[k] = 1 if k == 0, else 0
    """
    return np.where(n == n0, 1.0, 0.0)

def unit_step(n: np.ndarray, n0: int = 0) -> np.ndarray:
    """
    Discrete unit step function: u[n - n0]
    u[k] = 1 if k >= 0, else 0
    """
    return np.where(n >= n0, 1.0, 0.0)

def ramp_signal(n: np.ndarray, n0: int = 0) -> np.ndarray:
    """
    Discrete ramp signal: r[n - n0] = (n - n0) * u[n - n0]
    """
    return np.maximum(0, n - n0)

def exponential_signal(n: np.ndarray, a: float, n0: int = 0) -> np.ndarray:
    """
    Discrete exponential signal: x[n] = a^(n - n0) * u[n - n0]
    """
    step = unit_step(n, n0)
    # Use np.power but safely handle n-n0 where step is 0
    shifted_n = n - n0
    sig = np.zeros_like(n, dtype=float)
    valid_idx = shifted_n >= 0
    sig[valid_idx] = np.power(a, shifted_n[valid_idx])
    return sig * step


# ==========================================
# Circular Buffer
# ==========================================

class CircularBuffer:
    """
    A fixed-size circular buffer for real-time streaming data.
    Overwrites the oldest data when the buffer is full.
    """
    def __init__(self, size: int):
        self.size = size
        self.buffer = np.zeros(size)
        self.index = 0
        self.filled = False

    def push(self, value: float):
        """Adds a single value to the buffer."""
        self.buffer[self.index] = value
        self.index += 1
        if self.index >= self.size:
            self.index = 0
            self.filled = True

    def get_data(self) -> np.ndarray:
        """Returns the data chronologically (oldest to newest)."""
        if not self.filled:
            return self.buffer[:self.index]
        return np.concatenate((self.buffer[self.index:], self.buffer[:self.index]))


if __name__ == "__main__":
    # Test Block and Visualization
    
    # 1. Continuous Waveforms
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

    # 2. Even / Odd components
    t_sym = np.linspace(-2, 2, 1000)
    # create an asymmetrical signal: u(t) * e^(-t)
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
    
    # 3. Discrete Standard Signals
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

    # 4. Circular Buffer Test
    cb = CircularBuffer(size=5)
    print("Pushing elements to circular buffer (size 5):")
    for i in range(1, 8):
        cb.push(i)
        print(f"Pushed {i}, Buffer state (chronological): {cb.get_data()}")
