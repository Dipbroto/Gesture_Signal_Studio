"""
Fourier Engine - Mode 3 (Fourier Lab)
=====================================
This module provides educational implementations and optimizations for 
Fourier analysis, including Continuous Fourier Series, Discrete Fourier 
Transform (DFT), Fast Fourier Transform (FFT), and Spectral Analysis.

It supports reconstructing signals from their harmonics, analyzing spectral 
content, and applying windowing techniques to mitigate spectral leakage.
"""

import numpy as np
import time
from typing import Tuple, List
import matplotlib.pyplot as plt
from scipy.signal import get_window

# =============================================================================
# 1. Fourier Series Synthesis
# =============================================================================

def fourier_series_square(t: np.ndarray, num_harmonics: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Reconstruct a square wave from its Fourier series harmonics.
    
    Formula:
        x(t) = (4/π) * Σ (1/k) * sin(2πkt) for odd k = 1, 3, 5, ...
        
    Args:
        t (np.ndarray): Time vector.
        num_harmonics (int): Number of harmonics to include.
        
    Returns:
        Tuple containing the reconstructed partial sum and a list of individual harmonics.
    """
    partial_sum = np.zeros_like(t)
    harmonics = []
    
    for n in range(1, num_harmonics + 1):
        k = 2 * n - 1 # odd harmonics
        harmonic = (4 / (np.pi * k)) * np.sin(2 * np.pi * k * t)
        harmonics.append(harmonic)
        partial_sum += harmonic
        
    return partial_sum, harmonics

def fourier_series_sawtooth(t: np.ndarray, num_harmonics: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Reconstruct a sawtooth wave from its Fourier series harmonics.
    
    Formula:
        x(t) = (2/π) * Σ ((-1)^(k+1) / k) * sin(2πkt) for k = 1, 2, 3, ...
        
    Args:
        t (np.ndarray): Time vector.
        num_harmonics (int): Number of harmonics to include.
        
    Returns:
        Tuple containing the reconstructed partial sum and a list of individual harmonics.
    """
    partial_sum = np.zeros_like(t)
    harmonics = []
    
    for k in range(1, num_harmonics + 1):
        harmonic = (2 / np.pi) * ((-1)**(k + 1) / k) * np.sin(2 * np.pi * k * t)
        harmonics.append(harmonic)
        partial_sum += harmonic
        
    return partial_sum, harmonics

def fourier_series_triangle(t: np.ndarray, num_harmonics: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Reconstruct a triangle wave from its Fourier series harmonics.
    
    Formula:
        x(t) = (8/π^2) * Σ ((-1)^((k-1)/2) / k^2) * sin(2πkt) for odd k = 1, 3, 5, ...
        
    Args:
        t (np.ndarray): Time vector.
        num_harmonics (int): Number of harmonics to include.
        
    Returns:
        Tuple containing the reconstructed partial sum and a list of individual harmonics.
    """
    partial_sum = np.zeros_like(t)
    harmonics = []
    
    for n in range(1, num_harmonics + 1):
        k = 2 * n - 1
        harmonic = (8 / (np.pi**2 * k**2)) * ((-1)**((k - 1) / 2)) * np.sin(2 * np.pi * k * t)
        harmonics.append(harmonic)
        partial_sum += harmonic
        
    return partial_sum, harmonics

def fourier_series_general(t: np.ndarray, num_harmonics: int, target_wave: str) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Dispatcher to synthesize different waveforms from their Fourier Series.
    
    Args:
        t (np.ndarray): Time vector.
        num_harmonics (int): Number of harmonics to include.
        target_wave (str): Target waveform ('square', 'sawtooth', 'triangle').
        
    Returns:
        Tuple containing the reconstructed partial sum and a list of individual harmonics.
    """
    if target_wave == 'square':
        return fourier_series_square(t, num_harmonics)
    elif target_wave == 'sawtooth':
        return fourier_series_sawtooth(t, num_harmonics)
    elif target_wave == 'triangle':
        return fourier_series_triangle(t, num_harmonics)
    else:
        raise ValueError(f"Unknown target wave: {target_wave}")

# =============================================================================
# 2. DFT Computation
# =============================================================================

def compute_dft(signal: np.ndarray) -> np.ndarray:
    """
    Compute the N-point Discrete Fourier Transform (DFT) manually.
    
    Formula:
        X[k] = Σ (n=0 to N-1) x[n] * e^(-j * 2π * k * n / N)
        
    Args:
        signal (np.ndarray): 1D input array in the time domain.
        
    Returns:
        np.ndarray: Complex DFT output of the same length.
    """
    N = len(signal)
    n = np.arange(N)
    k = n.reshape((N, 1))
    e = np.exp(-2j * np.pi * k * n / N)
    return np.dot(e, signal)

def compute_dft_timed(signal: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Compute DFT and record execution time.
    """
    start = time.perf_counter()
    result = compute_dft(signal)
    end = time.perf_counter()
    return result, end - start

# =============================================================================
# 3. FFT Computation
# =============================================================================

def compute_fft(signal: np.ndarray) -> np.ndarray:
    """
    Compute the Fast Fourier Transform (FFT).
    
    Args:
        signal (np.ndarray): 1D input array.
        
    Returns:
        np.ndarray: Complex FFT output.
    """
    return np.fft.fft(signal)

def compute_fft_timed(signal: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Compute FFT and record execution time.
    """
    start = time.perf_counter()
    result = compute_fft(signal)
    end = time.perf_counter()
    return result, end - start

# =============================================================================
# 4. Spectral Analysis
# =============================================================================

def magnitude_spectrum(fft_result: np.ndarray) -> np.ndarray:
    """
    Compute the magnitude spectrum in decibels (dB).
    
    Formula:
        Mag_dB[k] = 20 * log10(|X[k]|)
    """
    mag = np.abs(fft_result)
    # Avoid log of zero
    mag = np.maximum(mag, 1e-10)
    return 20 * np.log10(mag)

def phase_spectrum(fft_result: np.ndarray) -> np.ndarray:
    """
    Compute the phase spectrum in degrees.
    
    Formula:
        Phase[k] = (180/π) * arctan2(Im(X[k]), Re(X[k]))
    """
    return np.angle(fft_result, deg=True)

def frequency_axis(N: int, sample_rate: float) -> np.ndarray:
    """
    Generate frequency values for each DFT/FFT bin.
    """
    return np.fft.fftfreq(N, d=1.0/sample_rate)

# =============================================================================
# 5. Windowing
# =============================================================================

def apply_window(signal: np.ndarray, window_type: str = 'hamming') -> np.ndarray:
    """
    Apply a window function to mitigate spectral leakage.
    
    Supported: 'rectangular', 'hamming', 'hanning', 'blackman', 'kaiser'.
    (For kaiser, a beta of 14 is used by default).
    """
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

# =============================================================================
# 6. Spectrogram
# =============================================================================

def compute_spectrogram(signal: np.ndarray, sample_rate: float, window_size: int, overlap: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute a Short-Time Fourier Transform (STFT) based spectrogram.
    
    Args:
        signal: Input 1D signal.
        sample_rate: Sampling frequency.
        window_size: Size of the sliding window.
        overlap: Number of overlapping samples between segments.
        
    Returns:
        f: Array of sample frequencies.
        t: Array of segment times.
        Sxx: Spectrogram matrix (magnitude).
    """
    from scipy.signal import spectrogram
    f, t, Sxx = spectrogram(signal, fs=sample_rate, window='hamming', nperseg=window_size, noverlap=overlap)
    return f, t, Sxx

# =============================================================================
# Testing Block
# =============================================================================

if __name__ == "__main__":
    plt.style.use('dark_background')

    # 1. Fourier Series Reconstruction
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

    # 2. DFT vs FFT Speed Comparison
    N = 1024
    test_sig = np.random.randn(N)
    _, dft_time = compute_dft_timed(test_sig)
    _, fft_time = compute_fft_timed(test_sig)
    print(f"DFT Time (N={N}): {dft_time:.5f} s")
    print(f"FFT Time (N={N}): {fft_time:.5f} s")
    print(f"Speedup: {dft_time / fft_time:.1f}x")

    # 3. Spectral Analysis & Windowing Effects
    fs = 1000
    t2 = np.arange(0, 1, 1/fs)
    # Signal with frequencies 50Hz and 120Hz
    sig2 = np.sin(2 * np.pi * 50 * t2) + 0.5 * np.sin(2 * np.pi * 120.5 * t2)
    
    # Rectangular vs Hamming window
    sig2_rect = apply_window(sig2, 'rectangular')
    sig2_hamm = apply_window(sig2, 'hamming')

    fft_rect = compute_fft(sig2_rect)
    fft_hamm = compute_fft(sig2_hamm)
    
    mag_rect = magnitude_spectrum(fft_rect)
    mag_hamm = magnitude_spectrum(fft_hamm)
    freqs = frequency_axis(len(t2), fs)

    # We only care about positive frequencies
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
