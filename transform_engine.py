import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Union

class TransformState:
    """
    Manages the poles and zeros of a system's transfer function.
    Automatically handles complex conjugates to ensure real-valued coefficients.
    """
    def __init__(self):
        self.poles: List[complex] = []
        self.zeros: List[complex] = []

    def add_pole(self, real: float, imag: float) -> None:
        """
        Adds a pole to the system. If the pole is complex (imag != 0),
        its complex conjugate is also added.
        """
        self.poles.append(complex(real, imag))
        if imag != 0:
            self.poles.append(complex(real, -imag))

    def add_zero(self, real: float, imag: float) -> None:
        """
        Adds a zero to the system. If the zero is complex (imag != 0),
        its complex conjugate is also added.
        """
        self.zeros.append(complex(real, imag))
        if imag != 0:
            self.zeros.append(complex(real, -imag))

    def remove_nearest(self, real: float, imag: float, ptype: str) -> None:
        """
        Removes the pole or zero nearest to the specified coordinates.
        Also removes its conjugate if it was added as a pair.
        """
        target = complex(real, imag)
        items = self.poles if ptype == 'pole' else self.zeros
        if not items:
            return
        
        distances = [abs(p - target) for p in items]
        min_idx = int(np.argmin(distances))
        val = items[min_idx]
        
        items.pop(min_idx)
        if val.imag != 0:
            conj = val.conjugate()
            if conj in items:
                items.remove(conj)

    def clear(self) -> None:
        """Removes all poles and zeros."""
        self.poles = []
        self.zeros = []

    def get_transfer_function(self) -> Tuple[List[float], List[float]]:
        """
        Computes the transfer function coefficients from poles and zeros.
        Returns (numerator_coeffs, denominator_coeffs).
        """
        if not self.poles and not self.zeros:
            return [1.0], [1.0]
        num, den = signal.zpk2tf(self.zeros, self.poles, 1.0)
        return num.tolist(), den.tolist()


# ==========================================
# Laplace Domain Analysis (s-plane)
# ==========================================
def compute_transfer_function_s(zeros: List[complex], poles: List[complex], gain: float = 1.0) -> signal.TransferFunction:
    """
    Computes the continuous-time transfer function H(s).
    The Laplace Transform converts a time-domain signal f(t) into a complex frequency domain signal F(s):
    F(s) = \\int_{0}^{\\infty} f(t) e^{-st} dt
    """
    num, den = signal.zpk2tf(zeros, poles, gain)
    return signal.TransferFunction(num, den)

def impulse_response_s(tf: signal.TransferFunction, duration: float, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Computes the continuous-time impulse response h(t)."""
    t = np.linspace(0, duration, num_points)
    t, h = signal.impulse(tf, T=t)
    return t, h

def step_response_s(tf: signal.TransferFunction, duration: float, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Computes the continuous-time step response."""
    t = np.linspace(0, duration, num_points)
    t, s = signal.step(tf, T=t)
    return t, s

def bode_s(tf: signal.TransferFunction, freq_range: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the Bode plot (magnitude and phase) for the s-domain system."""
    w = np.logspace(np.log10(freq_range[0]), np.log10(freq_range[1]), 500)
    w, mag, phase = signal.bode(tf, w=w)
    return w, mag, phase

def stability_analysis_s(poles: List[complex]) -> Dict[str, Union[bool, str]]:
    """
    Evaluates system stability in the s-plane.
    A continuous-time LTI system is:
    - Stable if all poles lie in the open left half-plane (Re(s) < 0).
    - Marginally stable if there are non-repeated poles on the jw-axis (Re(s) = 0) and all other poles have Re(s) < 0.
    - Unstable if any pole has Re(s) > 0 or if there are repeated poles on the jw-axis.
    """
    if not poles:
        return {"is_stable": True, "is_marginally_stable": False, "roc_description": "Entire s-plane"}
        
    real_parts = np.array([p.real for p in poles])
    
    is_stable = np.all(real_parts < -1e-6)
    is_unstable = np.any(real_parts > 1e-6)
    is_marginally_stable = not is_stable and not is_unstable
    
    # Simple check for repeated poles on imaginary axis
    if is_marginally_stable:
        imag_axis_poles = [p for p in poles if abs(p.real) <= 1e-6]
        # Very naive check for multiplicity
        unique_poles = set(np.round([p.imag for p in imag_axis_poles], decimals=4))
        if len(unique_poles) < len(imag_axis_poles):
            is_unstable = True
            is_marginally_stable = False
            
    roc_desc = f"Re(s) > {np.max(real_parts):.2f}" if poles else "Entire s-plane"
    
    return {
        "is_stable": bool(is_stable),
        "is_marginally_stable": bool(is_marginally_stable),
        "roc_description": roc_desc
    }

# ==========================================
# Z-Domain Analysis (z-plane)
# ==========================================
def compute_transfer_function_z(zeros: List[complex], poles: List[complex], gain: float = 1.0, dt: float = 1.0) -> signal.TransferFunction:
    """
    Computes the discrete-time transfer function H(z).
    The Z-Transform converts a discrete-time signal x[n] into a complex frequency domain signal X(z):
    X(z) = \\sum_{n=-\\infty}^{\\infty} x[n] z^{-n}
    """
    num, den = signal.zpk2tf(zeros, poles, gain)
    return signal.TransferFunction(num, den, dt=dt)

def impulse_response_z(tf: signal.TransferFunction, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Computes the discrete-time impulse response h[n]."""
    n = np.arange(num_points)
    # TransferFunction discrete step/impulse expects different tuple unpacking from scipy
    t, h = signal.dimpulse(tf, n=num_points)
    return n, h[0].flatten()

def step_response_z(tf: signal.TransferFunction, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Computes the discrete-time step response."""
    n = np.arange(num_points)
    t, s = signal.dstep(tf, n=num_points)
    return n, s[0].flatten()

def frequency_response_z(tf: signal.TransferFunction, num_points: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the frequency response of the z-domain system along the unit circle."""
    w, h = signal.freqz(tf.num, tf.den, worN=num_points)
    mag_db = 20 * np.log10(np.abs(h) + 1e-12)
    phase_deg = np.degrees(np.unwrap(np.angle(h)))
    return w, mag_db, phase_deg

def stability_analysis_z(poles: List[complex]) -> Dict[str, Union[bool, str]]:
    """
    Evaluates system stability in the z-plane.
    A discrete-time LTI system is:
    - Stable if all poles lie strictly inside the unit circle (|z| < 1).
    - Marginally stable if there are non-repeated poles on the unit circle (|z| = 1) and all other poles have |z| < 1.
    - Unstable if any pole has |z| > 1 or if there are repeated poles on the unit circle.
    """
    if not poles:
        return {"is_stable": True, "is_marginally_stable": False, "roc_description": "Entire z-plane except z=0"}
        
    magnitudes = np.array([abs(p) for p in poles])
    
    is_stable = np.all(magnitudes < 1.0 - 1e-6)
    is_unstable = np.any(magnitudes > 1.0 + 1e-6)
    is_marginally_stable = not is_stable and not is_unstable
    
    roc_desc = f"|z| > {np.max(magnitudes):.2f}" if poles else "Entire z-plane"
    
    return {
        "is_stable": bool(is_stable),
        "is_marginally_stable": bool(is_marginally_stable),
        "roc_description": roc_desc
    }

# ==========================================
# 3D Surface Data
# ==========================================
def compute_3d_surface_s(zeros: List[complex], poles: List[complex], real_range: Tuple[float, float], imag_range: Tuple[float, float], resolution: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the magnitude surface |H(s)| over the s-plane grid."""
    real_grid = np.linspace(real_range[0], real_range[1], resolution)
    imag_grid = np.linspace(imag_range[0], imag_range[1], resolution)
    X, Y = np.meshgrid(real_grid, imag_grid)
    S = X + 1j * Y
    
    num = np.ones_like(S, dtype=complex)
    for z in zeros:
        num *= (S - z)
        
    den = np.ones_like(S, dtype=complex)
    for p in poles:
        den *= (S - p)
        
    den[np.abs(den) < 1e-12] = 1e-12
    mag = np.abs(num / den)
    mag = np.clip(mag, 0, 50)  # Clip to prevent extreme peaks at poles
    return X, Y, mag

def compute_3d_surface_z(zeros: List[complex], poles: List[complex], resolution: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the magnitude surface |H(z)| over the z-plane grid (-2 to 2)."""
    return compute_3d_surface_s(zeros, poles, (-2, 2), (-2, 2), resolution)

# ==========================================
# Helpers
# ==========================================
def format_transfer_function(num_coeffs: List[float], den_coeffs: List[float], variable: str = 's') -> str:
    """Formats a transfer function as a readable polynomial string."""
    def poly_str(coeffs):
        degree = len(coeffs) - 1
        terms = []
        for i, c in enumerate(coeffs):
            if abs(c) < 1e-6:
                continue
            power = degree - i
            term = f"{c:.2g}"
            if power > 1:
                term += f"*{variable}^{power}"
            elif power == 1:
                term += f"*{variable}"
            terms.append(term)
        return " + ".join(terms) if terms else "0"
        
    num_str = poly_str(num_coeffs)
    den_str = poly_str(den_coeffs)
    return f"H({variable}) = ({num_str}) / ({den_str})"

def get_transform_plot_data(state: TransformState, plane: str) -> dict:
    """
    Gathers all necessary data for plotting the transform based on the plane ('s' or 'z').
    """
    num, den = state.get_transfer_function()
    
    data = {
        "poles": [(p.real, p.imag) for p in state.poles],
        "zeros": [(z.real, z.imag) for z in state.zeros],
    }
    
    if plane == 's':
        tf = compute_transfer_function_s(state.zeros, state.poles)
        t_imp, h_imp = impulse_response_s(tf, 10, 200)
        t_step, s_step = step_response_s(tf, 10, 200)
        w, mag, phase = bode_s(tf, (0.1, 100.0))
        
        data.update({
            "tf_string": format_transfer_function(num, den, 's'),
            "impulse_response": (t_imp, h_imp),
            "step_response": (t_step, s_step),
            "freq_response": (w, mag, phase),
            "stability": stability_analysis_s(state.poles),
            "surface": compute_3d_surface_s(state.zeros, state.poles, (-3, 3), (-3, 3))
        })
    elif plane == 'z':
        tf = compute_transfer_function_z(state.zeros, state.poles)
        n_imp, h_imp = impulse_response_z(tf, 50)
        n_step, s_step = step_response_z(tf, 50)
        w, mag, phase = frequency_response_z(tf)
        
        data.update({
            "tf_string": format_transfer_function(num, den, 'z'),
            "impulse_response": (n_imp, h_imp),
            "step_response": (n_step, s_step),
            "freq_response": (w, mag, phase),
            "stability": stability_analysis_z(state.poles),
            "surface": compute_3d_surface_z(state.zeros, state.poles)
        })
        
    return data

# ==========================================
# Testing / Demonstration
# ==========================================
if __name__ == "__main__":
    print("Testing Transform Engine...")
    state = TransformState()
    
    # Add some poles and zeros (stable in s-plane, stable in z-plane)
    state.add_pole(-1.0, 2.0)
    state.add_pole(-2.0, 0.0)
    state.add_zero(-0.5, 0.0)
    
    # 1. S-Plane Test
    print("\\n--- Laplace Domain (s-plane) ---")
    s_data = get_transform_plot_data(state, 's')
    print("Transfer Function:", s_data['tf_string'])
    print("Stability:", s_data['stability'])
    
    plt.figure(figsize=(12, 8))
    
    # Pole-Zero Plot (S-plane)
    plt.subplot(2, 2, 1)
    poles = np.array(state.poles)
    zeros = np.array(state.zeros)
    if len(poles) > 0:
        plt.plot(poles.real, poles.imag, 'rx', markersize=10, label='Poles')
    if len(zeros) > 0:
        plt.plot(zeros.real, zeros.imag, 'bo', markersize=10, fillstyle='none', label='Zeros')
    plt.axvline(x=0, color='k', linestyle='--', label='jω axis')
    plt.axhline(y=0, color='k', linestyle='-')
    plt.title('Pole-Zero Plot (s-plane)')
    plt.xlabel('Real')
    plt.ylabel('Imaginary')
    plt.grid(True)
    plt.legend()
    
    # Impulse Response
    plt.subplot(2, 2, 2)
    t, h = s_data['impulse_response']
    plt.plot(t, h)
    plt.title('Impulse Response h(t)')
    plt.xlabel('Time (t)')
    plt.grid(True)
    
    # Bode Plot (Magnitude)
    plt.subplot(2, 2, 3)
    w, mag, _ = s_data['freq_response']
    plt.semilogx(w, mag)
    plt.title('Bode Plot (Magnitude)')
    plt.xlabel('Frequency (rad/s)')
    plt.ylabel('Magnitude (dB)')
    plt.grid(True)
    
    # 3D Surface
    ax = plt.subplot(2, 2, 4, projection='3d')
    X, Y, Z = s_data['surface']
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none', alpha=0.8)
    ax.set_title('Magnitude Surface |H(s)|')
    ax.set_xlabel('Re(s)')
    ax.set_ylabel('Im(s)')
    
    plt.tight_layout()
    plt.show()

    # 2. Z-Plane Test
    state.clear()
    state.add_pole(0.5, 0.5)  # Inside unit circle
    state.add_zero(0.8, 0.0)
    
    print("\\n--- Z-Domain (z-plane) ---")
    z_data = get_transform_plot_data(state, 'z')
    print("Transfer Function:", z_data['tf_string'])
    print("Stability:", z_data['stability'])
    
    plt.figure(figsize=(12, 8))
    
    # Pole-Zero Plot (Z-plane)
    plt.subplot(2, 2, 1)
    poles = np.array(state.poles)
    zeros = np.array(state.zeros)
    if len(poles) > 0:
        plt.plot(poles.real, poles.imag, 'rx', markersize=10, label='Poles')
    if len(zeros) > 0:
        plt.plot(zeros.real, zeros.imag, 'bo', markersize=10, fillstyle='none', label='Zeros')
    
    # Unit circle
    theta = np.linspace(0, 2*np.pi, 100)
    plt.plot(np.cos(theta), np.sin(theta), 'k--', label='Unit Circle')
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    plt.title('Pole-Zero Plot (z-plane)')
    plt.xlabel('Real')
    plt.ylabel('Imaginary')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    
    # Step Response
    plt.subplot(2, 2, 2)
    n, s = z_data['step_response']
    plt.stem(n, s)
    plt.title('Step Response s[n]')
    plt.xlabel('Samples (n)')
    plt.grid(True)
    
    # Frequency Response
    plt.subplot(2, 2, 3)
    w, mag, phase = z_data['freq_response']
    plt.plot(w, mag)
    plt.title('Frequency Response Magnitude')
    plt.xlabel('Normalized Frequency (rad/sample)')
    plt.ylabel('Magnitude (dB)')
    plt.grid(True)
    
    # 3D Surface
    ax = plt.subplot(2, 2, 4, projection='3d')
    X, Y, Z = z_data['surface']
    ax.plot_surface(X, Y, Z, cmap='plasma', edgecolor='none', alpha=0.8)
    ax.set_title('Magnitude Surface |H(z)|')
    ax.set_xlabel('Re(z)')
    ax.set_ylabel('Im(z)')
    
    plt.tight_layout()
    plt.show()
