import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt

def design_filter(filter_type, response_type, order, cutoff, fs, bandwidth=None):
    nyquist = 0.5 * fs

    if response_type in ['bandpass', 'bandstop']:
        if bandwidth is None:
            raise ValueError("Bandwidth must be provided for bandpass/bandstop filters.")

        if isinstance(cutoff, (list, tuple, np.ndarray)) and len(cutoff) == 2:
            Wn = [c / nyquist for c in cutoff]
        else:
            low_cut = max(0.1, cutoff - bandwidth / 2)
            high_cut = min(nyquist - 0.1, cutoff + bandwidth / 2)
            Wn = [low_cut / nyquist, high_cut / nyquist]

        if Wn[0] <= 0 or Wn[1] >= 1:
            raise ValueError("Cutoff frequencies must be between 0 and Nyquist.")
    else:
        if isinstance(cutoff, (list, tuple, np.ndarray)):
            cutoff = cutoff[0]
        if cutoff <= 0 or cutoff >= nyquist:
            raise ValueError("Cutoff frequency must be strictly between 0 and Nyquist.")
        Wn = cutoff / nyquist

    try:
        if filter_type == 'butter':
            b, a = signal.butter(order, Wn, btype=response_type, analog=False)
        elif filter_type == 'cheby1':
            rp = 1.0
            b, a = signal.cheby1(order, rp, Wn, btype=response_type, analog=False)
        elif filter_type == 'cheby2':
            rs = 40.0
            b, a = signal.cheby2(order, rs, Wn, btype=response_type, analog=False)
        elif filter_type == 'ellip':
            rp, rs = 1.0, 40.0
            b, a = signal.ellip(order, rp, rs, Wn, btype=response_type, analog=False)
        elif filter_type == 'bessel':
            b, a = signal.bessel(order, Wn, btype=response_type, analog=False)
        else:
            raise ValueError(f"Unknown filter type: {filter_type}")
        return b, a
    except ValueError as e:
        print(f"Filter design error: {e}")
        return np.array([1.0]), np.array([1.0])


def compute_frequency_response(b, a, fs, num_points=1024):
    w, h = signal.freqz(b, a, worN=num_points)
    freq = w * fs / (2 * np.pi)
    magnitude_db = 20 * np.log10(np.maximum(np.abs(h), 1e-10))
    phase_deg = np.angle(h, deg=True)
    return freq, magnitude_db, phase_deg

def compute_group_delay(b, a, fs, num_points=1024):
    w, gd = signal.group_delay((b, a), w=num_points)
    freq = w * fs / (2 * np.pi)
    gd = np.clip(gd, -1000, 1000)
    return freq, gd

def compute_poles_zeros(b, a):
    zeros, poles, gain = signal.tf2zpk(b, a)
    return zeros, poles, gain

def check_stability(poles):
    if len(poles) == 0:
         return True, "Stable: No poles (FIR filter or degenerate)."
    max_pole_mag = np.max(np.abs(poles))
    is_stable = max_pole_mag < 1.0
    if is_stable:
        msg = f"Stable: Maximum pole magnitude is {max_pole_mag:.4f} (< 1)."
    else:
        msg = f"Unstable: Maximum pole magnitude is {max_pole_mag:.4f} (>= 1)."
    return is_stable, msg

def impulse_response(b, a, num_points=100):
    impulse = np.zeros(num_points)
    impulse[0] = 1.0
    h = signal.lfilter(b, a, impulse)
    n = np.arange(num_points)
    return n, h

def step_response(b, a, num_points=100):
    step = np.ones(num_points)
    s = signal.lfilter(b, a, step)
    n = np.arange(num_points)
    return n, s

def apply_filter(signal_data, b, a):
    return signal.lfilter(b, a, signal_data)

def apply_filter_zerophase(signal_data, b, a):
    return signal.filtfilt(b, a, signal_data)

def generate_noisy_signal(freq, noise_level, duration, fs):
    t = np.arange(int(duration * fs)) / fs
    clean = np.sin(2 * np.pi * freq * t)
    noise = noise_level * np.random.randn(len(t))
    noisy = clean + noise
    return t, clean, noisy

def get_bode_data(b, a, fs):
    freq, mag_db, phase_deg = compute_frequency_response(b, a, fs)
    return {
        'frequency': freq,
        'magnitude_db': mag_db,
        'phase_deg': phase_deg
    }

def get_filter_plot_data(filter_type, response_type, order, cutoff, fs, bandwidth=None):
    b, a = design_filter(filter_type, response_type, order, cutoff, fs, bandwidth)
    freq, mag_db, phase_deg = compute_frequency_response(b, a, fs)
    freq_gd, gd = compute_group_delay(b, a, fs)
    zeros, poles, gain = compute_poles_zeros(b, a)
    is_stable, stability_msg = check_stability(poles)
    n_imp, h_imp = impulse_response(b, a)
    n_step, s_step = step_response(b, a)

    t, clean, noisy = generate_noisy_signal(freq=cutoff/2 if cutoff > 0 else 5.0, 
                                            noise_level=0.5, duration=1.0, fs=fs)
    filtered = apply_filter_zerophase(noisy, b, a)

    return {
        'b': b, 'a': a,
        'frequency': freq,
        'magnitude_db': mag_db,
        'phase_deg': phase_deg,
        'freq_gd': freq_gd,
        'group_delay': gd,
        'zeros': zeros,
        'poles': poles,
        'is_stable': is_stable,
        'stability_msg': stability_msg,
        'n_impulse': n_imp,
        'h_impulse': h_imp,
        'n_step': n_step,
        's_step': s_step,
        't': t,
        'clean_signal': clean,
        'noisy_signal': noisy,
        'filtered_signal': filtered
    }


if __name__ == "__main__":
    fs = 1000.0
    cutoff = 100.0
    order = 4

    filter_types = ['butter', 'cheby1', 'cheby2', 'ellip']

    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Lowpass Filter Design Comparison (Order 4, Cutoff 100Hz)')

    for i, ftype in enumerate(filter_types):
        ax = axs[i//2, i%2]
        data = get_filter_plot_data(ftype, 'lowpass', order, cutoff, fs)

        ax.plot(data['frequency'], data['magnitude_db'], label='Magnitude (dB)')
        ax.axvline(cutoff, color='r', linestyle='--', alpha=0.5, label='Cutoff')
        ax.set_title(f"{ftype.capitalize()} Filter")
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Magnitude (dB)')
        ax.grid(True)
        ax.set_ylim(-100, 10)
        ax.legend()

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 6))
    data = get_filter_plot_data('ellip', 'lowpass', order, cutoff, fs)
    unit_circle = plt.Circle((0, 0), 1, color='black', fill=False, linestyle='--')
    plt.gca().add_patch(unit_circle)
    plt.scatter(np.real(data['zeros']), np.imag(data['zeros']), marker='o', color='blue', label='Zeros', s=100)
    plt.scatter(np.real(data['poles']), np.imag(data['poles']), marker='x', color='red', label='Poles', s=100)
    plt.title(f"Pole-Zero Plot - Elliptic Filter\n{data['stability_msg']}")
    plt.xlabel("Real Part")
    plt.ylabel("Imaginary Part")
    plt.axhline(0, color='black', linewidth=0.5)
    plt.axvline(0, color='black', linewidth=0.5)
    plt.grid(True)
    plt.axis('equal')
    plt.xlim(-1.5, 1.5)
    plt.ylim(-1.5, 1.5)
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(data['t'], data['noisy_signal'], label='Noisy Signal', alpha=0.5)
    plt.plot(data['t'], data['clean_signal'], label='Clean Signal', linewidth=2)
    plt.plot(data['t'], data['filtered_signal'], label='Filtered Signal (Zero-phase)', linewidth=2, color='red')
    plt.title('Filter Application (Elliptic Lowpass)')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
