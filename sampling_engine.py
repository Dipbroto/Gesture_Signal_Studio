"""
Sampling and Reconstruction Engine Module.

This module provides signal processing functions for continuous signal generation,
sampling, quantization, and reconstruction. It is designed for educational purposes
to demonstrate the principles of the Nyquist-Shannon Sampling Theorem.

Nyquist-Shannon Sampling Theorem:
If a function x(t) contains no frequencies higher than B hertz, it is completely
determined by giving its ordinates at a series of points spaced 1/(2B) seconds apart.
Formally: f_s > 2 * f_max (Nyquist rate)

Whittaker-Shannon Interpolation Formula (Ideal Reconstruction):
x(t) = sum_{n=-infinity}^{infinity} x[n] * sinc((t - nT_s) / T_s)
where sinc(x) = sin(pi * x) / (pi * x)

Quantization:
Mapping continuous amplitude values to a discrete set of levels.
Quantization error (noise): e(t) = x_q(t) - x(t)
For a uniform quantizer with step size Delta, the noise power is approximately (Delta^2) / 12.
"""

import numpy as np
import scipy.signal as signal
from typing import Tuple, Dict, Any

def generate_continuous(signal_type: str, freq: float, duration: float, oversample_rate: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a highly oversampled signal to approximate a continuous-time signal.

    Args:
        signal_type: Type of signal ('sine', 'multi_sine', 'square', 'chirp').
        freq: Fundamental frequency in Hz.
        duration: Duration of the signal in seconds.
        oversample_rate: Sampling rate for the "continuous" approximation (Hz).

    Returns:
        t_cont: Time array for the continuous signal.
        x_cont: Amplitude array for the continuous signal.
    """
    t_cont = np.linspace(0, duration, int(duration * oversample_rate), endpoint=False)
    
    if signal_type == 'sine':
        x_cont = np.sin(2 * np.pi * freq * t_cont)
    elif signal_type == 'multi_sine':
        # Sum of 3 frequencies: f, 2f, and 3f
        x_cont = (np.sin(2 * np.pi * freq * t_cont) +
                  0.5 * np.sin(2 * np.pi * 2 * freq * t_cont) +
                  0.25 * np.sin(2 * np.pi * 3 * freq * t_cont))
    elif signal_type == 'square':
        x_cont = signal.square(2 * np.pi * freq * t_cont)
    elif signal_type == 'chirp':
        x_cont = signal.chirp(t_cont, f0=freq/2, t1=duration, f1=freq*2)
    else:
        # Default to sine if unknown
        x_cont = np.sin(2 * np.pi * freq * t_cont)
        
    return t_cont, x_cont

def sample_signal(t_cont: np.ndarray, x_cont: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample a "continuous" signal at a specified sampling rate.

    Args:
        t_cont: Time array of the continuous signal.
        x_cont: Amplitude array of the continuous signal.
        fs: Sampling frequency in Hz.

    Returns:
        t_sampled: Time array of sampled points.
        x_sampled: Amplitude array of sampled points.
        sample_indices: Indices of the sampled points in the continuous array.
    """
    # Assuming uniform spacing in t_cont
    dt = t_cont[1] - t_cont[0]
    continuous_fs = 1.0 / dt
    
    # Calculate step size for sampling
    step = int(continuous_fs / fs)
    if step < 1:
        step = 1  # Cannot sample faster than the continuous signal
        
    sample_indices = np.arange(0, len(t_cont), step)
    t_sampled = t_cont[sample_indices]
    x_sampled = x_cont[sample_indices]
    
    return t_sampled, x_sampled, sample_indices

def nyquist_rate(freq: float) -> float:
    """
    Calculate the Nyquist rate for a given maximum frequency.
    
    Args:
        freq: Maximum frequency component of the signal (Hz).
        
    Returns:
        Minimum required sampling rate (2 * freq) to avoid aliasing.
    """
    return 2.0 * freq

def compute_alias_frequency(signal_freq: float, sampling_rate: float) -> float:
    """
    Compute the apparent (aliased) frequency of a signal sampled at a given rate.
    
    Args:
        signal_freq: Actual frequency of the signal (Hz).
        sampling_rate: Sampling frequency (Hz).
        
    Returns:
        The apparent frequency observed after sampling (Hz).
    """
    # Folding frequency (Nyquist frequency)
    fn = sampling_rate / 2.0
    
    # Normalize signal frequency to sampling rate
    n = np.round(signal_freq / sampling_rate)
    alias_freq = np.abs(signal_freq - n * sampling_rate)
    
    return alias_freq

def check_aliasing(signal_freq: float, sampling_rate: float) -> Tuple[bool, float, str]:
    """
    Check if aliasing will occur for a given signal frequency and sampling rate.
    
    Args:
        signal_freq: Maximum frequency of the signal (Hz).
        sampling_rate: Sampling frequency (Hz).
        
    Returns:
        is_aliased: True if aliasing occurs, False otherwise.
        alias_freq: The apparent frequency due to aliasing.
        message: Explanatory text.
    """
    is_aliased = sampling_rate <= nyquist_rate(signal_freq)
    alias_freq = compute_alias_frequency(signal_freq, sampling_rate)
    
    if is_aliased:
        message = (f"Aliasing OCCURS! fs ({sampling_rate} Hz) <= Nyquist rate ({nyquist_rate(signal_freq)} Hz). "
                   f"Signal of {signal_freq} Hz will appear as {alias_freq} Hz.")
    else:
        message = (f"No aliasing. fs ({sampling_rate} Hz) > Nyquist rate ({nyquist_rate(signal_freq)} Hz). "
                   f"Signal frequency {signal_freq} Hz is perfectly preserved.")
        
    return is_aliased, alias_freq, message

def sinc_interpolation(t_sampled: np.ndarray, x_sampled: np.ndarray, t_recon: np.ndarray) -> np.ndarray:
    """
    Reconstruct a continuous signal from its samples using ideal Whittaker-Shannon sinc interpolation.
    
    Formula: x(t) = sum_{n} x[n] * sinc((t - n*Ts)/Ts)
    
    Args:
        t_sampled: Time array of sampled points.
        x_sampled: Amplitude array of sampled points.
        t_recon: Time array over which to reconstruct the signal.
        
    Returns:
        x_reconstructed: Reconstructed signal amplitudes.
    """
    if len(t_sampled) < 2:
        return np.zeros_like(t_recon)
        
    Ts = t_sampled[1] - t_sampled[0]
    
    # Initialize output array
    x_recon = np.zeros_like(t_recon)
    
    # Calculate sinc interpolation using broadcasting
    # Note: np.sinc in numpy is defined as sin(pi*x)/(pi*x)
    for i, t_n in enumerate(t_sampled):
        x_recon += x_sampled[i] * np.sinc((t_recon - t_n) / Ts)
        
    return x_recon

def zero_order_hold(t_sampled: np.ndarray, x_sampled: np.ndarray, t_recon: np.ndarray) -> np.ndarray:
    """
    Reconstruct using Zero-Order Hold (ZOH) - piece-wise constant (sample and hold).
    
    Args:
        t_sampled: Time array of sampled points.
        x_sampled: Amplitude array of sampled points.
        t_recon: Time array over which to reconstruct the signal.
        
    Returns:
        x_zoh: Reconstructed signal amplitudes.
    """
    if len(t_sampled) == 0:
        return np.zeros_like(t_recon)
        
    # Find the indices to insert t_recon into t_sampled
    # For each element in t_recon, finding the last t_sampled <= t
    idx = np.searchsorted(t_sampled, t_recon, side='right') - 1
    
    # Handle values before the first sample
    idx = np.clip(idx, 0, len(x_sampled) - 1)
    
    return x_sampled[idx]

def first_order_hold(t_sampled: np.ndarray, x_sampled: np.ndarray, t_recon: np.ndarray) -> np.ndarray:
    """
    Reconstruct using First-Order Hold (FOH) - linear interpolation.
    
    Args:
        t_sampled: Time array of sampled points.
        x_sampled: Amplitude array of sampled points.
        t_recon: Time array over which to reconstruct the signal.
        
    Returns:
        x_foh: Reconstructed signal amplitudes.
    """
    return np.interp(t_recon, t_sampled, x_sampled)

def quantize(signal: np.ndarray, num_bits: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply uniform quantization to a signal.
    
    Args:
        signal: Input continuous amplitude signal.
        num_bits: Number of bits for quantization (defines 2^num_bits levels).
        
    Returns:
        quantized_signal: The signal quantized to discrete levels.
        quantization_levels: Array of the unique levels used.
        quantization_error: Difference between quantized and original signal (noise).
    """
    levels = 2 ** num_bits
    
    # Determine signal range
    min_val = np.min(signal)
    max_val = np.max(signal)
    
    # If the signal is constant, return it as is
    if min_val == max_val:
        return signal.copy(), np.array([min_val]), np.zeros_like(signal)
        
    # Normalize signal to [0, 1]
    normalized_sig = (signal - min_val) / (max_val - min_val)
    
    # Quantize to integer levels [0, levels - 1]
    # Round to nearest level
    quantized_int = np.round(normalized_sig * (levels - 1))
    
    # Map back to original amplitude range
    quantized_signal = (quantized_int / (levels - 1)) * (max_val - min_val) + min_val
    
    # Calculate error
    quantization_error = quantized_signal - signal
    
    # Calculate unique levels used
    quantization_levels = np.unique(quantized_signal)
    
    return quantized_signal, quantization_levels, quantization_error

def get_sampling_plot_data(signal_type: str, signal_freq: float, sampling_rate: float, 
                           duration: float, num_bits: int) -> Dict[str, Any]:
    """
    Helper function to generate all data needed for visualization.
    
    Args:
        signal_type: Type of signal (e.g., 'sine').
        signal_freq: Signal fundamental frequency in Hz.
        sampling_rate: Sampling frequency in Hz.
        duration: Time duration in seconds.
        num_bits: Bit depth for quantization.
        
    Returns:
        Dictionary containing all signals, arrays, and analysis results for plotting.
    """
    # 1. Continuous Signal
    t_cont, x_cont = generate_continuous(signal_type, signal_freq, duration)
    
    # 2. Sampling
    t_samp, x_samp, _ = sample_signal(t_cont, x_cont, sampling_rate)
    
    # 3. Quantization
    x_quant, levels, q_error = quantize(x_samp, num_bits)
    
    # 4. Reconstruction from quantized samples
    x_recon_sinc = sinc_interpolation(t_samp, x_quant, t_cont)
    x_recon_zoh = zero_order_hold(t_samp, x_quant, t_cont)
    x_recon_foh = first_order_hold(t_samp, x_quant, t_cont)
    
    # 5. Analysis
    is_aliased, alias_freq, alias_msg = check_aliasing(signal_freq, sampling_rate)
    
    return {
        't_cont': t_cont,
        'x_cont': x_cont,
        't_samp': t_samp,
        'x_samp': x_samp,
        'x_quant': x_quant,
        'levels': levels,
        'q_error': q_error,
        'x_recon_sinc': x_recon_sinc,
        'x_recon_zoh': x_recon_zoh,
        'x_recon_foh': x_recon_foh,
        'is_aliased': is_aliased,
        'alias_freq': alias_freq,
        'alias_msg': alias_msg,
        'params': {
            'signal_type': signal_type,
            'signal_freq': signal_freq,
            'sampling_rate': sampling_rate,
            'duration': duration,
            'num_bits': num_bits
        }
    }


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Test cases
    scenarios = [
        # freq, fs, bits, title
        (5.0, 20.0, 8, "Proper Sampling (fs > 2f) - High bit depth"),
        (5.0, 20.0, 3, "Proper Sampling (fs > 2f) - Low bit depth (Quantization effects)"),
        (9.0, 10.0, 8, "Aliasing (fs < 2f) - Appears as 1 Hz signal")
    ]
    
    for i, (freq, fs, bits, title) in enumerate(scenarios):
        data = get_sampling_plot_data('sine', freq, fs, 1.0, bits)
        
        fig = plt.figure(figsize=(12, 10))
        fig.suptitle(title + f"\n{data['alias_msg']}", fontsize=14)
        
        # Subplot 1: Continuous vs Sampled
        ax1 = plt.subplot(3, 1, 1)
        ax1.plot(data['t_cont'], data['x_cont'], 'k-', label='Continuous Signal', alpha=0.7)
        ax1.stem(data['t_samp'], data['x_samp'], linefmt='C0-', markerfmt='C0o', basefmt='k-', label='Sampled Points')
        ax1.set_title(f"Sampling: f_signal = {freq} Hz, f_sample = {fs} Hz")
        ax1.set_ylabel("Amplitude")
        ax1.legend()
        ax1.grid(True)
        
        # Subplot 2: Quantization Effects
        ax2 = plt.subplot(3, 1, 2)
        ax2.plot(data['t_cont'], data['x_cont'], 'k-', alpha=0.3, label='Original')
        ax2.stem(data['t_samp'], data['x_quant'], linefmt='C1-', markerfmt='C1s', basefmt='k-', label=f'Quantized ({bits}-bit)')
        # Add horizontal lines for quantization levels
        for level in data['levels']:
            ax2.axhline(y=level, color='gray', linestyle=':', alpha=0.5)
        ax2.set_title(f"Quantization: {bits}-bit ({len(data['levels'])} levels)")
        ax2.set_ylabel("Amplitude")
        ax2.legend()
        ax2.grid(True)
        
        # Subplot 3: Reconstruction comparison
        ax3 = plt.subplot(3, 1, 3)
        ax3.plot(data['t_cont'], data['x_cont'], 'k-', alpha=0.5, label='Original Signal')
        ax3.plot(data['t_cont'], data['x_recon_sinc'], 'C2-', label='Sinc Interpolation (Ideal)')
        ax3.plot(data['t_cont'], data['x_recon_zoh'], 'C3--', label='Zero-Order Hold', alpha=0.8)
        ax3.plot(data['t_cont'], data['x_recon_foh'], 'C4-.', label='First-Order Hold', alpha=0.8)
        ax3.set_title("Reconstruction Methods (from quantized samples)")
        ax3.set_xlabel("Time (s)")
        ax3.set_ylabel("Amplitude")
        ax3.legend()
        ax3.grid(True)
        
        plt.tight_layout()
        plt.show()
