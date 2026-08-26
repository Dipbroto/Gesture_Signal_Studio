import numpy as np
import time
from typing import Tuple, List
import matplotlib.pyplot as plt
from scipy.signal import get_window


def fourier_series_square(t: np.ndarray, num_harmonics: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    partial_sum = np.zeros_like(t)
    harmonics = []

    for n in range(1, num_harmonics + 1):
        k = 2 * n - 1
        harmonic = (4 / (np.pi * k)) * np.sin(2 * np.pi * k * t)
        harmonics.append(harmonic)
        partial_sum += harmonic

    return partial_sum, harmonics

def fourier_series_sawtooth(t: np.ndarray, num_harmonics: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    partial_sum = np.zeros_like(t)
    harmonics = []

    for k in range(1, num_harmonics + 1):
        harmonic = (2 / np.pi) * ((-1)**(k + 1) / k) * np.sin(2 * np.pi * k * t)
        harmonics.append(harmonic)
        partial_sum += harmonic

    return partial_sum, harmonics

def fourier_series_triangle(t: np.ndarray, num_harmonics: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    partial_sum = np.zeros_like(t)
    harmonics = []

    for n in range(1, num_harmonics + 1):
        k = 2 * n - 1
        harmonic = (8 / (np.pi**2 * k**2)) * ((-1)**((k - 1) / 2)) * np.sin(2 * np.pi * k * t)
        harmonics.append(harmonic)
        partial_sum += harmonic

    return partial_sum, harmonics

def fourier_series_general(t: np.ndarray, num_harmonics: int, target_wave: str) -> Tuple[np.ndarray, List[np.ndarray]]:
    if target_wave == 'square':
        return fourier_series_square(t, num_harmonics)
    elif target_wave == 'sawtooth':
        return fourier_series_sawtooth(t, num_harmonics)
    elif target_wave == 'triangle':
        return fourier_series_triangle(t, num_harmonics)
    else:
        raise ValueError(f"Unknown target wave: {target_wave}")


def compute_dft(signal: np.ndarray) -> np.ndarray:
    N = len(signal)
    n = np.arange(N)
    k = n.reshape((N, 1))
    e = np.exp(-2j * np.pi * k * n / N)
    return np.dot(e, signal)

def compute_dft_timed(signal: np.ndarray) -> Tuple[np.ndarray, float]:
    start = time.perf_counter()
    result = compute_dft(signal)
    end = time.perf_counter()
    return result, end - start


def compute_fft(signal: np.ndarray) -> np.ndarray:
    return np.fft.fft(signal)

def compute_fft_timed(signal: np.ndarray) -> Tuple[np.ndarray, float]:
    start = time.perf_counter()
    result = compute_fft(signal)
    end = time.perf_counter()
    return result, end - start


def magnitude_spectrum(fft_result: np.ndarray) -> np.ndarray:
    mag = np.abs(fft_result)
    mag = np.maximum(mag, 1e-10)
    return 20 * np.log10(mag)

def phase_spectrum(fft_result: np.ndarray) -> np.ndarray:
    return np.angle(fft_result, deg=True)

def frequency_axis(N: int, sample_rate: float) -> np.ndarray:
    return np.fft.fftfreq(N, d=1.0/sample_rate)


def apply_window(signal: np.ndarray, window_type: str = 'hamming') -> np.ndarray:
    N = len(signal)
    if window_type == 'rectangular':
        window = np.ones(N)
    elif window_type == 'kaiser':
        window = get_window(('kaiser', 14.0), N)
    else:
        try:
            window = get_window(window_type, N)
        except ValueError:
            window = np.ones(N)
    return signal * window


def compute_spectrogram(signal: np.ndarray, sample_rate: float, window_size: int, overlap: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.signal import spectrogram
    f, t, Sxx = spectrogram(signal, fs=sample_rate, window='hamming', nperseg=window_size, noverlap=overlap)
    return f, t, Sxx


if __name__ == "__main__":
    plt.style.use('dark_background')

    t = np.linspace(0, 2, 1000)
    fig1, ax1 = plt.subplots(figsize=(10, 4))
    wave_type = 'square'
    num_harm = 5
    sig, harmonics = fourier_series_general(t, num_harm, wave_type)

    ax1.plot(t, sig, label=f'Reconstructed {wave_type.capitalize()} ({num_harm} harmonics)', color='cyan')
    for i, h in enumerate(harmonics):
        ax1.plot(t, h, alpha=0.3, label=f'Harmonic {i+1}')
    ax1.set_title("Fourier Series Synthesis")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude")
    ax1.legend(loc='upper right', fontsize='small')
    plt.tight_layout()

    N = 1024
    test_sig = np.random.randn(N)
    _, dft_time = compute_dft_timed(test_sig)
    _, fft_time = compute_fft_timed(test_sig)
    print(f"DFT Time (N={N}): {dft_time:.5f} s")
    print(f"FFT Time (N={N}): {fft_time:.5f} s")
    print(f"Speedup: {dft_time / fft_time:.1f}x")

    fs = 1000
    t2 = np.arange(0, 1, 1/fs)
    sig2 = np.sin(2 * np.pi * 50 * t2) + 0.5 * np.sin(2 * np.pi * 120.5 * t2)

    sig2_rect = apply_window(sig2, 'rectangular')
    sig2_hamm = apply_window(sig2, 'hamming')

    fft_rect = compute_fft(sig2_rect)
    fft_hamm = compute_fft(sig2_hamm)

    mag_rect = magnitude_spectrum(fft_rect)
    mag_hamm = magnitude_spectrum(fft_hamm)
    freqs = frequency_axis(len(t2), fs)

    pos_mask = freqs > 0

    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(10, 8))

    ax2a.plot(freqs[pos_mask], mag_rect[pos_mask], label='Rectangular (Leakage)', color='red', alpha=0.7)
    ax2a.plot(freqs[pos_mask], mag_hamm[pos_mask], label='Hamming Window', color='green', alpha=0.7)
    ax2a.set_xlim(0, 150)
    ax2a.set_title("Magnitude Spectrum (dB)")
    ax2a.set_ylabel("Magnitude (dB)")
    ax2a.legend()

    phase_hamm = phase_spectrum(fft_hamm)
    ax2b.plot(freqs[pos_mask], phase_hamm[pos_mask], color='orange')
    ax2b.set_xlim(0, 150)
    ax2b.set_title("Phase Spectrum (Hamming)")
    ax2b.set_xlabel("Frequency (Hz)")
    ax2b.set_ylabel("Phase (Degrees)")

    plt.tight_layout()
    plt.show()
