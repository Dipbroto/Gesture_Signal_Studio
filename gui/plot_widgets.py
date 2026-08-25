"""
gui/plot_widgets.py — Matplotlib-Embedded Plot Panels for PySide6

Each widget embeds a matplotlib Figure inside a PySide6 layout and
provides an `update_plot(data)` method called from the main loop.

Plots are styled with a dark background to match the application theme.
"""

import numpy as np
import matplotlib
matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtWidgets import QWidget, QVBoxLayout, QSizePolicy


# ── Dark theme for all matplotlib figures ───────────────────────

DARK_BG     = "#1a1a2e"
PLOT_BG     = "#12122a"
GRID_COLOR  = "#2a2a44"
TEXT_COLOR  = "#c8c8d8"
ACCENT_1    = "#00d4ff"   # cyan
ACCENT_2    = "#ff6b6b"   # coral
ACCENT_3    = "#ffd93d"   # gold
ACCENT_4    = "#6bff6b"   # lime
ACCENT_5    = "#c084fc"   # purple
ACCENT_6    = "#ff9f43"   # orange
LINE_COLORS = [ACCENT_1, ACCENT_2, ACCENT_3, ACCENT_4, ACCENT_5, ACCENT_6]


def apply_dark_style(ax, title=""):
    """Apply dark theme to a matplotlib Axes."""
    ax.set_facecolor(PLOT_BG)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    ax.title.set_fontsize(10)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, alpha=0.4, linewidth=0.5)
    if title:
        ax.set_title(title, fontsize=10, color=TEXT_COLOR, fontweight='bold')


class BasePlotWidget(QWidget):
    """Base class for all plot widgets."""

    def __init__(self, nrows=1, ncols=1, parent=None):
        super().__init__(parent)
        self.figure = Figure(facecolor=DARK_BG, tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding,
                                  QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

        self.axes = []
        for i in range(nrows * ncols):
            ax = self.figure.add_subplot(nrows, ncols, i + 1)
            apply_dark_style(ax)
            self.axes.append(ax)

    def clear_all(self):
        for ax in self.axes:
            ax.cla()
            apply_dark_style(ax)

    def redraw(self):
        self.canvas.draw_idle()


# ═══════════════════════════════════════════════════════════════
#  MODE 1: SIGNAL GENERATOR PLOTS
# ═══════════════════════════════════════════════════════════════

class SignalGeneratorPlot(BasePlotWidget):
    """
    3-panel plot:
      [0] Signal A
      [1] Signal B
      [2] Result (A+B or A×B)
    """

    def __init__(self, parent=None):
        super().__init__(nrows=3, ncols=1, parent=parent)

    def update_plot(self, data):
        self.clear_all()

        t = data.get("t", np.linspace(0, 1, 500))

        # Signal A
        if "signal_a" in data:
            self.axes[0].plot(t, data["signal_a"], color=ACCENT_1, linewidth=1.2)
            self.axes[0].set_title(
                f'Signal A: {data.get("waveform_a", "?")}  '
                f'f={data.get("freq_a", 0):.1f} Hz  '
                f'A={data.get("amp_a", 0):.2f}  '
                f'φ={data.get("phase_a", 0):.0f}°',
                fontsize=9, color=ACCENT_1)
        self.axes[0].set_ylabel("Amplitude", fontsize=8)

        # Signal B
        if "signal_b" in data:
            self.axes[1].plot(t, data["signal_b"], color=ACCENT_2, linewidth=1.2)
            self.axes[1].set_title(
                f'Signal B: {data.get("waveform_b", "?")}  '
                f'f={data.get("freq_b", 0):.1f} Hz  '
                f'A={data.get("amp_b", 0):.2f}  '
                f'φ={data.get("phase_b", 0):.0f}°',
                fontsize=9, color=ACCENT_2)
        self.axes[1].set_ylabel("Amplitude", fontsize=8)

        # Result
        if "result" in data:
            op = data.get("operation", "add")
            color = ACCENT_3
            self.axes[2].plot(t, data["result"], color=color, linewidth=1.2)
            self.axes[2].set_title(
                f'Result: A {"+" if op == "add" else "×"} B',
                fontsize=9, color=color)
        self.axes[2].set_ylabel("Amplitude", fontsize=8)
        self.axes[2].set_xlabel("Time (s)", fontsize=8)

        self.redraw()


# ═══════════════════════════════════════════════════════════════
#  MODE 2: CONVOLUTION PLOTS
# ═══════════════════════════════════════════════════════════════

class ConvolutionPlot(BasePlotWidget):
    """
    4-panel plot:
      [0] Input signal x[n]
      [1] Kernel h[n] (and flipped h[-k] at current position)
      [2] Overlap / product at current slide position
      [3] Output y[n] (convolution result, partial or full)
    """

    def __init__(self, parent=None):
        super().__init__(nrows=4, ncols=1, parent=parent)

    def update_plot(self, data):
        self.clear_all()

        if "input" in data:
            n_in = np.arange(len(data["input"]))
            m, s, b = self.axes[0].stem(n_in, data["input"], basefmt=GRID_COLOR)
            m.set_color(ACCENT_1)
            s.set_color(ACCENT_1)
            self.axes[0].set_title(f'x[n] — {data.get("input_shape", "")}',
                                   fontsize=9, color=ACCENT_1)

        if "kernel" in data:
            n_k = np.arange(len(data["kernel"]))
            m, s, b = self.axes[1].stem(n_k, data["kernel"], basefmt=GRID_COLOR)
            m.set_color(ACCENT_2)
            s.set_color(ACCENT_2)
            title = f'h[n] — {data.get("kernel_shape", "")}'
            if "kernel_flipped" in data and data.get("slide_pos") is not None:
                n_flipped = data.get("flipped_indices",
                                     np.arange(len(data["kernel_flipped"])))
                m, s, b = self.axes[1].stem(n_flipped, data["kernel_flipped"], basefmt=GRID_COLOR)
                m.set_color(ACCENT_3)
                m.set_marker('^')
                s.set_color(ACCENT_3)
                s.set_linestyle('--')
                title += f'  |  h[{data["slide_pos"]}-k] (flipped)'
            self.axes[1].set_title(title, fontsize=9, color=ACCENT_2)

        if "overlap_product" in data and data["overlap_product"] is not None:
            n_ov = data.get("overlap_indices",
                            np.arange(len(data["overlap_product"])))
            self.axes[2].fill_between(n_ov, data["overlap_product"],
                                       alpha=0.5, color=ACCENT_5)
            m, s, b = self.axes[2].stem(n_ov, data["overlap_product"], basefmt=GRID_COLOR)
            m.set_color(ACCENT_5)
            s.set_color(ACCENT_5)
            area = np.sum(data["overlap_product"])
            self.axes[2].set_title(f'x[k]·h[n-k]  Σ = {area:.2f}',
                                   fontsize=9, color=ACCENT_5)

        if "output" in data:
            n_out = np.arange(len(data["output"]))
            self.axes[3].plot(n_out, data["output"], color=ACCENT_4,
                              linewidth=1.5)
            if "partial_output" in data:
                n_partial = np.arange(len(data["partial_output"]))
                m, s, b = self.axes[3].stem(n_partial, data["partial_output"], basefmt=GRID_COLOR)
                m.set_color(ACCENT_6)
                s.set_color(ACCENT_6)
            self.axes[3].set_title('y[n] = x[n] * h[n] (convolution)',
                                   fontsize=9, color=ACCENT_4)

        self.axes[3].set_xlabel("n", fontsize=8)
        self.redraw()


# ═══════════════════════════════════════════════════════════════
#  MODE 3: FOURIER ANALYSIS PLOTS
# ═══════════════════════════════════════════════════════════════

class FourierPlot(BasePlotWidget):
    """
    4-panel plot:
      [0] Time-domain signal + Fourier series reconstruction
      [1] Individual harmonics
      [2] Magnitude spectrum |X[k]|
      [3] Phase spectrum ∠X[k]
    """

    def __init__(self, parent=None):
        super().__init__(nrows=2, ncols=2, parent=parent)

    def update_plot(self, data):
        self.clear_all()

        t = data.get("t", np.linspace(0, 1, 500))

        # Top-left: original + reconstruction
        ax = self.axes[0]
        if "original" in data:
            ax.plot(t, data["original"], color=ACCENT_2, linewidth=1,
                    alpha=0.6, label="Original")
        if "reconstruction" in data:
            ax.plot(t, data["reconstruction"], color=ACCENT_1, linewidth=1.5,
                    label=f'{data.get("num_harmonics", "?")} harmonics')
        ax.legend(fontsize=7, loc='upper right',
                  facecolor=PLOT_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
        ax.set_title('Fourier Series Reconstruction', fontsize=9, color=ACCENT_1)
        ax.set_xlabel("Time (s)", fontsize=8)

        # Top-right: individual harmonics
        ax = self.axes[1]
        harmonics = data.get("harmonics", [])
        for i, h in enumerate(harmonics[:6]):
            c = LINE_COLORS[i % len(LINE_COLORS)]
            ax.plot(t, h, color=c, linewidth=0.8, alpha=0.7,
                    label=f'H{i+1}')
        if harmonics:
            ax.legend(fontsize=6, loc='upper right', ncol=2,
                      facecolor=PLOT_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
        ax.set_title('Individual Harmonics', fontsize=9, color=ACCENT_3)

        # Bottom-left: magnitude spectrum
        ax = self.axes[2]
        if "freq" in data and "magnitude_db" in data:
            ax.plot(data["freq"], data["magnitude_db"], color=ACCENT_1,
                    linewidth=1.2)
            ax.set_title('Magnitude Spectrum |X(f)| dB', fontsize=9,
                         color=ACCENT_1)
            ax.set_xlabel("Frequency (Hz)", fontsize=8)
            ax.set_ylabel("dB", fontsize=8)

        # Bottom-right: phase spectrum
        ax = self.axes[3]
        if "freq" in data and "phase_deg" in data:
            ax.plot(data["freq"], data["phase_deg"], color=ACCENT_2,
                    linewidth=1.2)
            ax.set_title('Phase Spectrum ∠X(f)', fontsize=9, color=ACCENT_2)
            ax.set_xlabel("Frequency (Hz)", fontsize=8)
            ax.set_ylabel("Degrees", fontsize=8)

        # DFT vs FFT speed comparison overlay
        if data.get("show_dft_comparison"):
            dft_time = data.get("dft_time", 0)
            fft_time = data.get("fft_time", 0)
            ax = self.axes[2]
            ax.text(0.95, 0.95,
                    f'DFT: {dft_time*1000:.2f} ms\nFFT: {fft_time*1000:.4f} ms\n'
                    f'Speedup: {dft_time/max(fft_time, 1e-9):.0f}×',
                    transform=ax.transAxes, fontsize=8, color=ACCENT_3,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor=DARK_BG, alpha=0.8))

        self.redraw()


# ═══════════════════════════════════════════════════════════════
#  MODE 4: SAMPLING PLOTS
# ═══════════════════════════════════════════════════════════════

class SamplingPlot(BasePlotWidget):
    """
    3-panel plot:
      [0] Continuous signal + sampled points + reconstruction
      [1] Aliasing visualisation (spectrum or aliased waveform)
      [2] Quantization: quantized signal + error
    """

    def __init__(self, parent=None):
        super().__init__(nrows=3, ncols=1, parent=parent)

    def update_plot(self, data):
        self.clear_all()

        # Top: Continuous + Sampled + Reconstruction
        ax = self.axes[0]
        if "t_continuous" in data and "x_continuous" in data:
            ax.plot(data["t_continuous"], data["x_continuous"],
                    color=ACCENT_1, linewidth=1, alpha=0.5, label="Continuous")
        if "t_sampled" in data and "x_sampled" in data:
            m, s, b = ax.stem(data["t_sampled"], data["x_sampled"], basefmt=GRID_COLOR, label="Sampled")
            m.set_color(ACCENT_2)
            s.set_color(ACCENT_2)
        if "t_reconstructed" in data and "x_reconstructed" in data:
            ax.plot(data["t_reconstructed"], data["x_reconstructed"],
                    color=ACCENT_3, linewidth=1.2, linestyle='--',
                    label="Reconstructed")
        ax.legend(fontsize=7, loc='upper right',
                  facecolor=PLOT_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

        fs = data.get("sampling_rate", "?")
        freq = data.get("signal_freq", "?")
        aliased = data.get("is_aliased", False)
        status_color = ACCENT_2 if aliased else ACCENT_4
        status_text = "⚠ ALIASED" if aliased else "✓ OK"
        ax.set_title(
            f'Sampling: fs={fs:.0f} Hz | f_signal={freq:.1f} Hz | '
            f'Nyquist={2*freq:.0f} Hz | {status_text}',
            fontsize=9, color=status_color)
        ax.set_xlabel("Time (s)", fontsize=8)

        # Middle: Aliasing detail
        ax = self.axes[1]
        if aliased:
            alias_freq = data.get("alias_freq", 0)
            msg = data.get("alias_message", "")
            ax.text(0.5, 0.5, f'⚠ ALIASING DETECTED ⚠\n\n'
                    f'Signal frequency: {freq:.1f} Hz\n'
                    f'Sampling rate: {fs:.0f} Hz\n'
                    f'Nyquist rate: {2*freq:.0f} Hz\n'
                    f'Aliased frequency: {alias_freq:.1f} Hz\n\n'
                    f'{msg}',
                    transform=ax.transAxes, fontsize=10, color=ACCENT_2,
                    verticalalignment='center', horizontalalignment='center',
                    bbox=dict(boxstyle='round,pad=0.8', facecolor='#2a1010',
                              edgecolor=ACCENT_2, alpha=0.9),
                    fontfamily='monospace')
            ax.set_title('Aliasing Analysis', fontsize=9, color=ACCENT_2)
        else:
            # Show ZOH vs reconstruction comparison
            if "x_zoh" in data and "t_reconstructed" in data:
                ax.plot(data["t_reconstructed"], data["x_zoh"],
                        color=ACCENT_6, linewidth=1, label="Zero-Order Hold")
            if "x_foh" in data and "t_reconstructed" in data:
                ax.plot(data["t_reconstructed"], data["x_foh"],
                        color=ACCENT_5, linewidth=1, label="First-Order Hold")
            if "t_continuous" in data and "x_continuous" in data:
                ax.plot(data["t_continuous"], data["x_continuous"],
                        color=ACCENT_1, linewidth=0.8, alpha=0.4, label="Original")
            ax.legend(fontsize=7, loc='upper right',
                      facecolor=PLOT_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
            ax.set_title('Reconstruction Comparison', fontsize=9, color=ACCENT_5)
        ax.set_xlabel("Time (s)", fontsize=8)

        # Bottom: Quantization
        ax = self.axes[2]
        if "x_quantized" in data:
            t_q = data.get("t_continuous", np.arange(len(data["x_quantized"])))
            x_orig = data.get("x_continuous", data["x_quantized"])
            ax.plot(t_q, x_orig, color=ACCENT_1, linewidth=0.8,
                    alpha=0.4, label="Original")
            ax.step(t_q, data["x_quantized"], color=ACCENT_3,
                    linewidth=1.2, where='mid', label="Quantized")
            bits = data.get("quant_bits", "?")
            levels = data.get("quant_levels", 0)
            ax.set_title(f'Quantization: {bits} bits ({levels} levels)',
                         fontsize=9, color=ACCENT_3)
            ax.legend(fontsize=7, loc='upper right',
                      facecolor=PLOT_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
        if "quant_error" in data:
            ax2 = ax.twinx()
            t_q = data.get("t_continuous", np.arange(len(data["quant_error"])))
            ax2.plot(t_q, data["quant_error"], color=ACCENT_2,
                     linewidth=0.6, alpha=0.5)
            ax2.set_ylabel("Error", fontsize=7, color=ACCENT_2)
            ax2.tick_params(colors=ACCENT_2, labelsize=7)
        ax.set_xlabel("Time (s)", fontsize=8)

        self.redraw()


# ═══════════════════════════════════════════════════════════════
#  MODE 5: FILTER DESIGN PLOTS
# ═══════════════════════════════════════════════════════════════

class FilterPlot(BasePlotWidget):
    """
    2×2 panel plot:
      [0] Bode magnitude
      [1] Bode phase
      [2] Pole-zero plot
      [3] Impulse + step response
    """

    def __init__(self, parent=None):
        super().__init__(nrows=2, ncols=2, parent=parent)

    def update_plot(self, data):
        self.clear_all()

        # Top-left: Magnitude response (Bode)
        ax = self.axes[0]
        if "freq" in data and "magnitude_db" in data:
            ax.semilogx(data["freq"], data["magnitude_db"],
                        color=ACCENT_1, linewidth=1.5)
            if "cutoff_freq" in data:
                ax.axvline(data["cutoff_freq"], color=ACCENT_2,
                           linestyle='--', alpha=0.7, linewidth=1)
                ax.axhline(-3, color=ACCENT_3, linestyle=':',
                           alpha=0.5, linewidth=0.8)
        info = (f'{data.get("filter_design", "").capitalize()} '
                f'{data.get("filter_response", "")}  '
                f'Order: {data.get("filter_order", "?")}  '
                f'fc: {data.get("cutoff_freq", 0):.0f} Hz')
        ax.set_title(f'Magnitude Response — {info}', fontsize=8, color=ACCENT_1)
        ax.set_ylabel("dB", fontsize=8)
        ax.set_xlabel("Frequency (Hz)", fontsize=8)

        # Top-right: Phase response
        ax = self.axes[1]
        if "freq" in data and "phase_deg" in data:
            ax.semilogx(data["freq"], data["phase_deg"],
                        color=ACCENT_2, linewidth=1.5)
        ax.set_title('Phase Response', fontsize=9, color=ACCENT_2)
        ax.set_ylabel("Degrees", fontsize=8)
        ax.set_xlabel("Frequency (Hz)", fontsize=8)

        # Bottom-left: Pole-zero plot
        ax = self.axes[2]
        # Unit circle
        theta = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(theta), np.sin(theta), color=GRID_COLOR,
                linewidth=0.8, linestyle='--')
        ax.axhline(0, color=GRID_COLOR, linewidth=0.5)
        ax.axvline(0, color=GRID_COLOR, linewidth=0.5)

        if "zeros" in data:
            z = np.array(data["zeros"])
            if len(z) > 0:
                ax.scatter(z.real, z.imag, marker='o', s=80,
                           facecolors='none', edgecolors=ACCENT_1,
                           linewidths=2, label='Zeros', zorder=5)
        if "poles" in data:
            p = np.array(data["poles"])
            if len(p) > 0:
                ax.scatter(p.real, p.imag, marker='x', s=80,
                           color=ACCENT_2, linewidths=2, label='Poles', zorder=5)

        stable = data.get("is_stable", True)
        stability_color = ACCENT_4 if stable else ACCENT_2
        stability_text = "STABLE" if stable else "UNSTABLE"
        ax.set_title(f'Pole-Zero Plot — {stability_text}',
                     fontsize=9, color=stability_color)
        ax.set_aspect('equal')
        ax.legend(fontsize=7, loc='upper right',
                  facecolor=PLOT_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

        # Bottom-right: Impulse + Step response
        ax = self.axes[3]
        if "impulse_n" in data and "impulse_h" in data:
            ax.plot(data["impulse_n"], data["impulse_h"],
                    color=ACCENT_1, linewidth=1.2, label="Impulse h[n]")
        if "step_n" in data and "step_s" in data:
            ax.plot(data["step_n"], data["step_s"],
                    color=ACCENT_3, linewidth=1.2, label="Step s[n]")
        ax.legend(fontsize=7, loc='upper right',
                  facecolor=PLOT_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
        ax.set_title('Time Domain Response', fontsize=9, color=ACCENT_1)
        ax.set_xlabel("n", fontsize=8)

        self.redraw()


# ═══════════════════════════════════════════════════════════════
#  MODE 6: TRANSFORM EXPLORER PLOTS
# ═══════════════════════════════════════════════════════════════

class TransformPlot(BasePlotWidget):
    """
    2×2 panel plot:
      [0] Pole-zero plot (s-plane or z-plane)
      [1] Impulse response
      [2] Step response
      [3] Magnitude response / Bode
    """

    def __init__(self, parent=None):
        super().__init__(nrows=2, ncols=2, parent=parent)

    def update_plot(self, data):
        self.clear_all()

        plane = data.get("plane", "s")

        # Top-left: Pole-zero plot
        ax = self.axes[0]
        if plane == "z":
            # Unit circle
            theta = np.linspace(0, 2 * np.pi, 200)
            ax.plot(np.cos(theta), np.sin(theta), color=ACCENT_3,
                    linewidth=1, linestyle='--', alpha=0.6, label='|z|=1')
        else:
            # jω axis
            ax.axvline(0, color=ACCENT_3, linewidth=1, linestyle='--',
                       alpha=0.6, label='jω axis')
            # Shade stable region
            ax.axvspan(-10, 0, alpha=0.05, color=ACCENT_4)

        ax.axhline(0, color=GRID_COLOR, linewidth=0.5)
        ax.axvline(0, color=GRID_COLOR, linewidth=0.5)

        if "zeros" in data:
            z = np.array(data["zeros"]) if len(data["zeros"]) > 0 else np.array([])
            if len(z) > 0:
                ax.scatter(z.real, z.imag, marker='o', s=100,
                           facecolors='none', edgecolors=ACCENT_1,
                           linewidths=2.5, label='Zeros', zorder=5)
        if "poles" in data:
            p = np.array(data["poles"]) if len(data["poles"]) > 0 else np.array([])
            if len(p) > 0:
                ax.scatter(p.real, p.imag, marker='x', s=100,
                           color=ACCENT_2, linewidths=2.5, label='Poles', zorder=5)

        stable = data.get("is_stable", True)
        margin = data.get("is_marginally_stable", False)
        if stable:
            stab_text, stab_color = "STABLE", ACCENT_4
        elif margin:
            stab_text, stab_color = "MARGINALLY STABLE", ACCENT_3
        else:
            stab_text, stab_color = "UNSTABLE", ACCENT_2

        var = "z" if plane == "z" else "s"
        ax.set_title(f'{var}-plane  |  {stab_text}', fontsize=9, color=stab_color)
        ax.set_aspect('equal')
        ax.set_xlabel(f"Re({var})", fontsize=8)
        ax.set_ylabel(f"Im({var})", fontsize=8)
        ax.legend(fontsize=7, loc='upper right',
                  facecolor=PLOT_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

        # Transfer function text
        tf_str = data.get("tf_string", "")
        if tf_str:
            ax.text(0.05, 0.05, tf_str, transform=ax.transAxes,
                    fontsize=7, color=TEXT_COLOR, fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor=DARK_BG, alpha=0.8))

        # Top-right: Impulse response
        ax = self.axes[1]
        if "impulse_t" in data and "impulse_h" in data:
            ax.plot(data["impulse_t"], data["impulse_h"],
                    color=ACCENT_1, linewidth=1.2)
        ax.set_title('Impulse Response h(t)', fontsize=9, color=ACCENT_1)
        ax.set_xlabel("Time" if plane == "s" else "n", fontsize=8)

        # Bottom-left: Step response
        ax = self.axes[2]
        if "step_t" in data and "step_s" in data:
            ax.plot(data["step_t"], data["step_s"],
                    color=ACCENT_3, linewidth=1.2)
        ax.set_title('Step Response', fontsize=9, color=ACCENT_3)
        ax.set_xlabel("Time" if plane == "s" else "n", fontsize=8)

        # Bottom-right: Magnitude response
        ax = self.axes[3]
        if "bode_freq" in data and "bode_mag" in data:
            ax.semilogx(data["bode_freq"], data["bode_mag"],
                        color=ACCENT_5, linewidth=1.2)
        ax.set_title('Magnitude Response', fontsize=9, color=ACCENT_5)
        ax.set_xlabel("Frequency (rad/s)" if plane == "s" else "Frequency (Hz)",
                      fontsize=8)
        ax.set_ylabel("dB", fontsize=8)

        self.redraw()
