"""
gui/plot_widgets.py — PyQtGraph Real-Time Plot Panels

GPU-accelerated plotting using PyQtGraph for smooth real-time updates.
Replaces matplotlib for 50-100× faster rendering.

Each widget provides an update_plot(data) method called from the main loop.
"""

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QWidget, QVBoxLayout, QGridLayout
from PySide6.QtGui import QFont
from PySide6.QtCore import Qt

# Global config
pg.setConfigOptions(antialias=True)

# ── Theme ───────────────────────────────────────────────────────

DARK_BG    = "#1a1a2e"
PLOT_BG    = "#12122a"
GRID_COLOR = "#2a2a44"
TEXT_COLOR = "#c8c8d8"
ACCENT_1   = "#00d4ff"   # cyan
ACCENT_2   = "#ff6b6b"   # coral
ACCENT_3   = "#ffd93d"   # gold
ACCENT_4   = "#6bff6b"   # lime
ACCENT_5   = "#c084fc"   # purple
ACCENT_6   = "#ff9f43"   # orange
LINE_COLORS = [ACCENT_1, ACCENT_2, ACCENT_3, ACCENT_4, ACCENT_5, ACCENT_6]

_DASH = Qt.PenStyle.DashLine
_DOT  = Qt.PenStyle.DotLine


def _pw():
    """Create a dark-themed PlotWidget."""
    pw = pg.PlotWidget(background=DARK_BG)
    for name in ('bottom', 'left'):
        ax = pw.getAxis(name)
        ax.setPen(pg.mkPen(GRID_COLOR))
        ax.setTextPen(pg.mkPen(TEXT_COLOR))
    pw.showGrid(x=True, y=True, alpha=0.15)
    return pw


# ═══════════════════════════════════════════════════════════════

class BasePlotWidget(QWidget):
    """Base: creates a grid of pg.PlotWidget panels."""

    def __init__(self, nrows=1, ncols=1, parent=None):
        super().__init__(parent)
        use_grid = ncols > 1
        layout = QGridLayout(self) if use_grid else QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.plots = []
        for r in range(nrows):
            for c in range(ncols):
                pw = _pw()
                if use_grid:
                    layout.addWidget(pw, r, c)
                else:
                    layout.addWidget(pw)
                self.plots.append(pw)


# ═══════════════════════════════════════════════════════════════
#  MODE 1: SIGNAL GENERATOR
# ═══════════════════════════════════════════════════════════════

class SignalGeneratorPlot(BasePlotWidget):
    """
    3-panel: Signal A, Signal B, Result.
    Persistent PlotDataItems updated via setData() — fastest path.
    """

    def __init__(self, parent=None):
        super().__init__(nrows=3, ncols=1, parent=parent)
        self._la = self.plots[0].plot(pen=pg.mkPen(ACCENT_1, width=2))
        self._lb = self.plots[1].plot(pen=pg.mkPen(ACCENT_2, width=2))
        self._lr = self.plots[2].plot(pen=pg.mkPen(ACCENT_3, width=2))
        self.plots[0].setLabel('left', 'Amplitude', color=TEXT_COLOR)
        self.plots[1].setLabel('left', 'Amplitude', color=TEXT_COLOR)
        self.plots[2].setLabel('left', 'Amplitude', color=TEXT_COLOR)
        self.plots[2].setLabel('bottom', 'Time (s)', color=TEXT_COLOR)

    def update_plot(self, data):
        t = data.get("t", np.linspace(0, 1, 400))

        if "signal_a" in data:
            self._la.setData(t, data["signal_a"])
            self.plots[0].setTitle(
                f'Signal A: {data.get("waveform_a","?")}  '
                f'f={data.get("freq_a",0):.1f}Hz  '
                f'A={data.get("amp_a",0):.2f}  '
                f'φ={data.get("phase_a",0):.0f}°',
                color=ACCENT_1, size='9pt')

        if "signal_b" in data:
            self._lb.setData(t, data["signal_b"])
            self.plots[1].setTitle(
                f'Signal B: {data.get("waveform_b","?")}  '
                f'f={data.get("freq_b",0):.1f}Hz  '
                f'A={data.get("amp_b",0):.2f}  '
                f'φ={data.get("phase_b",0):.0f}°',
                color=ACCENT_2, size='9pt')

        if "result" in data:
            op = data.get("operation", "add")
            self._lr.setData(t, data["result"])
            self.plots[2].setTitle(
                f'Result: A {"+" if op == "add" else "×"} B',
                color=ACCENT_3, size='9pt')


# ═══════════════════════════════════════════════════════════════
#  MODE 2: CONVOLUTION
# ═══════════════════════════════════════════════════════════════

class ConvolutionPlot(BasePlotWidget):
    """4-panel: input x[n], kernel h[n], overlap product, output y[n]."""

    def __init__(self, parent=None):
        super().__init__(nrows=4, ncols=1, parent=parent)

    def update_plot(self, data):
        for pw in self.plots:
            pw.clear()
            pw.showGrid(x=True, y=True, alpha=0.15)

        if "input" in data:
            x = data["input"]
            n = np.arange(len(x))
            self.plots[0].addItem(pg.BarGraphItem(
                x=n, height=x, width=0.6, brush=ACCENT_1))
            self.plots[0].setTitle(
                f'x[n] — {data.get("input_shape","")}',
                color=ACCENT_1, size='9pt')

        if "kernel" in data:
            h = data["kernel"]
            n = np.arange(len(h))
            self.plots[1].addItem(pg.BarGraphItem(
                x=n, height=h, width=0.6, brush=ACCENT_2))
            title = f'h[n] — {data.get("kernel_shape","")}'
            if "kernel_flipped" in data and data.get("slide_pos") is not None:
                hf = data["kernel_flipped"]
                nf = data.get("flipped_indices", np.arange(len(hf)))
                self.plots[1].addItem(pg.BarGraphItem(
                    x=nf, height=hf, width=0.35, brush=ACCENT_3))
                title += f'  |  h[{data["slide_pos"]}-k]'
            self.plots[1].setTitle(title, color=ACCENT_2, size='9pt')

        if "overlap_product" in data and data["overlap_product"] is not None:
            op = data["overlap_product"]
            n_ov = data.get("overlap_indices", np.arange(len(op)))
            self.plots[2].addItem(pg.BarGraphItem(
                x=n_ov, height=op, width=0.6, brush=ACCENT_5))
            area = float(np.sum(op))
            self.plots[2].setTitle(
                f'x[k]·h[n-k]  Σ = {area:.2f}',
                color=ACCENT_5, size='9pt')

        if "output" in data:
            out = data["output"]
            n_out = np.arange(len(out))
            self.plots[3].plot(n_out, out, pen=pg.mkPen(ACCENT_4, width=2))
            if "partial_output" in data:
                po = data["partial_output"]
                self.plots[3].addItem(pg.BarGraphItem(
                    x=np.arange(len(po)), height=po,
                    width=0.6, brush=pg.mkBrush(ACCENT_6 + '88')))
            self.plots[3].setTitle(
                'y[n] = x[n] * h[n]', color=ACCENT_4, size='9pt')
        self.plots[3].setLabel('bottom', 'n', color=TEXT_COLOR)


# ═══════════════════════════════════════════════════════════════
#  MODE 3: FOURIER LAB
# ═══════════════════════════════════════════════════════════════

class FourierPlot(BasePlotWidget):
    """2×2: reconstruction, harmonics, magnitude spectrum, phase spectrum."""

    def __init__(self, parent=None):
        super().__init__(nrows=2, ncols=2, parent=parent)

    def update_plot(self, data):
        for pw in self.plots:
            pw.clear()
            pw.showGrid(x=True, y=True, alpha=0.15)

        t = data.get("t", np.linspace(0, 1, 500))

        # Top-left: original + reconstruction
        pw = self.plots[0]
        if "original" in data:
            pw.plot(t, data["original"],
                    pen=pg.mkPen(ACCENT_2, width=1, style=_DASH))
        if "reconstruction" in data:
            pw.plot(t, data["reconstruction"],
                    pen=pg.mkPen(ACCENT_1, width=2))
        pw.setTitle(
            f'Fourier Series — {data.get("num_harmonics","?")} harmonics',
            color=ACCENT_1, size='9pt')
        pw.setLabel('bottom', 'Time (s)', color=TEXT_COLOR)

        # Top-right: individual harmonics
        pw = self.plots[1]
        for i, h in enumerate(data.get("harmonics", [])[:6]):
            pw.plot(t, h, pen=pg.mkPen(LINE_COLORS[i % 6], width=1))
        pw.setTitle('Individual Harmonics', color=ACCENT_3, size='9pt')

        # Bottom-left: magnitude spectrum
        pw = self.plots[2]
        if "freq" in data and "magnitude_db" in data:
            pw.plot(data["freq"], data["magnitude_db"],
                    pen=pg.mkPen(ACCENT_1, width=1.5))
            if data.get("show_dft_comparison"):
                dt = data.get("dft_time", 0)
                ft = data.get("fft_time", 0)
                txt = pg.TextItem(
                    f'DFT: {dt*1000:.2f}ms\n'
                    f'FFT: {ft*1000:.4f}ms\n'
                    f'Speedup: {dt/max(ft,1e-9):.0f}×',
                    color=ACCENT_3, anchor=(1, 0))
                pw.addItem(txt)
        pw.setTitle('|X(f)| dB', color=ACCENT_1, size='9pt')
        pw.setLabel('bottom', 'Freq (Hz)', color=TEXT_COLOR)
        pw.setLabel('left', 'dB', color=TEXT_COLOR)

        # Bottom-right: phase spectrum
        pw = self.plots[3]
        if "freq" in data and "phase_deg" in data:
            pw.plot(data["freq"], data["phase_deg"],
                    pen=pg.mkPen(ACCENT_2, width=1.5))
        pw.setTitle('∠X(f)', color=ACCENT_2, size='9pt')
        pw.setLabel('bottom', 'Freq (Hz)', color=TEXT_COLOR)
        pw.setLabel('left', 'Degrees', color=TEXT_COLOR)


# ═══════════════════════════════════════════════════════════════
#  MODE 4: SAMPLING
# ═══════════════════════════════════════════════════════════════

class SamplingPlot(BasePlotWidget):
    """3-panel: sampling+reconstruction, aliasing info, quantization."""

    def __init__(self, parent=None):
        super().__init__(nrows=3, ncols=1, parent=parent)

    def update_plot(self, data):
        for pw in self.plots:
            pw.clear()
            pw.showGrid(x=True, y=True, alpha=0.15)

        fs   = data.get("sampling_rate", 0)
        freq = data.get("signal_freq", 0)
        aliased = data.get("is_aliased", False)

        # ── Top: Continuous + sampled + reconstruction ──
        pw = self.plots[0]
        if "t_continuous" in data and "x_continuous" in data:
            pw.plot(data["t_continuous"], data["x_continuous"],
                    pen=pg.mkPen(ACCENT_1, width=1))
        if "t_sampled" in data and "x_sampled" in data:
            pw.addItem(pg.ScatterPlotItem(
                data["t_sampled"], data["x_sampled"],
                symbol='o', size=6,
                pen=pg.mkPen(ACCENT_2), brush=pg.mkBrush(ACCENT_2)))
        if "t_reconstructed" in data and "x_reconstructed" in data:
            pw.plot(data["t_reconstructed"], data["x_reconstructed"],
                    pen=pg.mkPen(ACCENT_3, width=1.5, style=_DASH))

        status = "⚠ ALIASED" if aliased else "✓ OK"
        sc = ACCENT_2 if aliased else ACCENT_4
        pw.setTitle(
            f'fs={fs:.0f}Hz | f={freq:.1f}Hz | '
            f'Nyquist={2*freq:.0f}Hz | {status}',
            color=sc, size='9pt')
        pw.setLabel('bottom', 'Time (s)', color=TEXT_COLOR)

        # ── Middle: Aliasing detail / reconstruction comparison ──
        pw = self.plots[1]
        if aliased:
            alias_freq = data.get("alias_freq", 0)
            txt = pg.TextItem(
                f'⚠ ALIASING DETECTED ⚠\n\n'
                f'Signal: {freq:.1f} Hz\n'
                f'Sampling: {fs:.0f} Hz\n'
                f'Nyquist: {2*freq:.0f} Hz\n'
                f'Aliased freq: {alias_freq:.1f} Hz',
                color=ACCENT_2, anchor=(0.5, 0.5))
            txt.setFont(QFont('Consolas', 11))
            pw.addItem(txt)
            pw.setXRange(-1, 1)
            pw.setYRange(-1, 1)
            txt.setPos(0, 0)
            pw.setTitle('Aliasing Analysis', color=ACCENT_2, size='9pt')
        else:
            if "x_zoh" in data and "t_reconstructed" in data:
                pw.plot(data["t_reconstructed"], data["x_zoh"],
                        pen=pg.mkPen(ACCENT_6, width=1))
            if "x_foh" in data and "t_reconstructed" in data:
                pw.plot(data["t_reconstructed"], data["x_foh"],
                        pen=pg.mkPen(ACCENT_5, width=1))
            if "t_continuous" in data and "x_continuous" in data:
                pw.plot(data["t_continuous"], data["x_continuous"],
                        pen=pg.mkPen(ACCENT_1, width=0.8))
            pw.setTitle('Reconstruction Comparison', color=ACCENT_5, size='9pt')
        pw.setLabel('bottom', 'Time (s)', color=TEXT_COLOR)

        # ── Bottom: Quantization ──
        pw = self.plots[2]
        if "x_quantized" in data:
            t_q = data.get("t_continuous",
                           np.arange(len(data["x_quantized"])))
            x_orig = data.get("x_continuous", data["x_quantized"])
            pw.plot(t_q, x_orig,
                    pen=pg.mkPen(ACCENT_1, width=0.8))
            pw.plot(t_q, data["x_quantized"],
                    pen=pg.mkPen(ACCENT_3, width=1.5))
            bits = data.get("quant_bits", "?")
            levels = data.get("quant_levels", 0)
            pw.setTitle(f'Quantization: {bits} bits ({levels} levels)',
                        color=ACCENT_3, size='9pt')
        if "quant_error" in data:
            t_q = data.get("t_continuous",
                           np.arange(len(data["quant_error"])))
            pw.plot(t_q, data["quant_error"],
                    pen=pg.mkPen(ACCENT_2, width=0.5))
        pw.setLabel('bottom', 'Time (s)', color=TEXT_COLOR)


# ═══════════════════════════════════════════════════════════════
#  MODE 5: FILTER DESIGN
# ═══════════════════════════════════════════════════════════════

class FilterPlot(BasePlotWidget):
    """2×2: Bode magnitude, Bode phase, pole-zero, impulse+step."""

    def __init__(self, parent=None):
        super().__init__(nrows=2, ncols=2, parent=parent)

    def update_plot(self, data):
        for pw in self.plots:
            pw.clear()
            pw.setLogMode(x=False, y=False)
            pw.showGrid(x=True, y=True, alpha=0.15)

        # ── Top-left: Magnitude (Bode) ──
        pw = self.plots[0]
        if "freq" in data and "magnitude_db" in data:
            f = np.asarray(data["freq"], dtype=float)
            m = np.asarray(data["magnitude_db"], dtype=float)
            good = f > 0
            if np.any(good):
                pw.setLogMode(x=True, y=False)
                pw.plot(f[good], m[good],
                        pen=pg.mkPen(ACCENT_1, width=2))
                if "cutoff_freq" in data and data["cutoff_freq"] > 0:
                    fc = data["cutoff_freq"]
                    pw.addItem(pg.InfiniteLine(
                        pos=np.log10(fc), angle=90,
                        pen=pg.mkPen(ACCENT_2, width=1, style=_DASH)))
                    pw.addItem(pg.InfiniteLine(
                        pos=-3, angle=0,
                        pen=pg.mkPen(ACCENT_3, width=1, style=_DOT)))
        info = (f'{data.get("filter_design","").capitalize()} '
                f'{data.get("filter_response","")}  '
                f'Order:{data.get("filter_order","?")}  '
                f'fc:{data.get("cutoff_freq",0):.0f}Hz')
        pw.setTitle(f'Magnitude — {info}', color=ACCENT_1, size='8pt')
        pw.setLabel('left', 'dB', color=TEXT_COLOR)
        pw.setLabel('bottom', 'Freq (Hz)', color=TEXT_COLOR)

        # ── Top-right: Phase (Bode) ──
        pw = self.plots[1]
        if "freq" in data and "phase_deg" in data:
            f = np.asarray(data["freq"], dtype=float)
            p = np.asarray(data["phase_deg"], dtype=float)
            good = f > 0
            if np.any(good):
                pw.setLogMode(x=True, y=False)
                pw.plot(f[good], p[good],
                        pen=pg.mkPen(ACCENT_2, width=2))
        pw.setTitle('Phase Response', color=ACCENT_2, size='9pt')
        pw.setLabel('left', 'Degrees', color=TEXT_COLOR)
        pw.setLabel('bottom', 'Freq (Hz)', color=TEXT_COLOR)

        # ── Bottom-left: Pole-Zero ──
        pw = self.plots[2]
        theta = np.linspace(0, 2 * np.pi, 100)
        pw.plot(np.cos(theta), np.sin(theta),
                pen=pg.mkPen(GRID_COLOR, width=1, style=_DASH))
        pw.addItem(pg.InfiniteLine(
            pos=0, angle=0, pen=pg.mkPen(GRID_COLOR, width=0.5)))
        pw.addItem(pg.InfiniteLine(
            pos=0, angle=90, pen=pg.mkPen(GRID_COLOR, width=0.5)))

        if "zeros" in data:
            z = np.asarray(data["zeros"])
            if z.size > 0:
                pw.addItem(pg.ScatterPlotItem(
                    z.real, z.imag, symbol='o', size=12,
                    pen=pg.mkPen(ACCENT_1, width=2), brush=pg.mkBrush(None)))
        if "poles" in data:
            p = np.asarray(data["poles"])
            if p.size > 0:
                pw.addItem(pg.ScatterPlotItem(
                    p.real, p.imag, symbol='x', size=12,
                    pen=pg.mkPen(ACCENT_2, width=2), brush=pg.mkBrush(None)))

        stable = data.get("is_stable", True)
        sc = ACCENT_4 if stable else ACCENT_2
        st = "STABLE" if stable else "UNSTABLE"
        pw.setTitle(f'Pole-Zero — {st}', color=sc, size='9pt')
        pw.setAspectLocked(True)

        # ── Bottom-right: Impulse + Step ──
        pw = self.plots[3]
        if "impulse_n" in data and "impulse_h" in data:
            pw.plot(data["impulse_n"], data["impulse_h"],
                    pen=pg.mkPen(ACCENT_1, width=1.5), name='Impulse')
        if "step_n" in data and "step_s" in data:
            pw.plot(data["step_n"], data["step_s"],
                    pen=pg.mkPen(ACCENT_3, width=1.5), name='Step')
        pw.setTitle('Time Response', color=ACCENT_1, size='9pt')
        pw.setLabel('bottom', 'n', color=TEXT_COLOR)


# ═══════════════════════════════════════════════════════════════
#  MODE 6: TRANSFORM EXPLORER
# ═══════════════════════════════════════════════════════════════

class TransformPlot(BasePlotWidget):
    """2×2: pole-zero (s/z-plane), impulse, step, magnitude."""

    def __init__(self, parent=None):
        super().__init__(nrows=2, ncols=2, parent=parent)

    def update_plot(self, data):
        for pw in self.plots:
            pw.clear()
            pw.setLogMode(x=False, y=False)
            pw.showGrid(x=True, y=True, alpha=0.15)

        plane = data.get("plane", "s")

        # ── Top-left: Pole-Zero ──
        pw = self.plots[0]
        if plane == "z":
            theta = np.linspace(0, 2 * np.pi, 100)
            pw.plot(np.cos(theta), np.sin(theta),
                    pen=pg.mkPen(ACCENT_3, width=1, style=_DASH))
        else:
            pw.addItem(pg.InfiniteLine(
                pos=0, angle=90,
                pen=pg.mkPen(ACCENT_3, width=1, style=_DASH)))
            # Shade stable (left-half) region
            region = pg.LinearRegionItem(
                values=[-10, 0], movable=False,
                brush=pg.mkBrush(ACCENT_4 + '0D'))
            region.setZValue(-10)
            pw.addItem(region)

        pw.addItem(pg.InfiniteLine(
            pos=0, angle=0, pen=pg.mkPen(GRID_COLOR, width=0.5)))
        pw.addItem(pg.InfiniteLine(
            pos=0, angle=90, pen=pg.mkPen(GRID_COLOR, width=0.5)))

        if "zeros" in data and len(data["zeros"]) > 0:
            z = np.asarray(data["zeros"])
            pw.addItem(pg.ScatterPlotItem(
                z.real, z.imag, symbol='o', size=14,
                pen=pg.mkPen(ACCENT_1, width=2.5), brush=pg.mkBrush(None)))
        if "poles" in data and len(data["poles"]) > 0:
            p = np.asarray(data["poles"])
            pw.addItem(pg.ScatterPlotItem(
                p.real, p.imag, symbol='x', size=14,
                pen=pg.mkPen(ACCENT_2, width=2.5), brush=pg.mkBrush(None)))

        stable = data.get("is_stable", True)
        margin = data.get("is_marginally_stable", False)
        if stable:
            st, sc = "STABLE", ACCENT_4
        elif margin:
            st, sc = "MARGINALLY STABLE", ACCENT_3
        else:
            st, sc = "UNSTABLE", ACCENT_2

        var = "z" if plane == "z" else "s"
        pw.setTitle(f'{var}-plane  |  {st}', color=sc, size='9pt')
        pw.setAspectLocked(True)
        pw.setLabel('bottom', f'Re({var})', color=TEXT_COLOR)
        pw.setLabel('left', f'Im({var})', color=TEXT_COLOR)

        tf_str = data.get("tf_string", "")
        if tf_str:
            txt = pg.TextItem(tf_str, color=TEXT_COLOR, anchor=(0, 1))
            txt.setFont(QFont('Consolas', 7))
            pw.addItem(txt)

        # ── Top-right: Impulse response ──
        pw = self.plots[1]
        if "impulse_t" in data and "impulse_h" in data:
            pw.plot(data["impulse_t"], data["impulse_h"],
                    pen=pg.mkPen(ACCENT_1, width=1.5))
        pw.setTitle('Impulse Response h(t)', color=ACCENT_1, size='9pt')
        pw.setLabel('bottom', 'Time' if plane == 's' else 'n',
                    color=TEXT_COLOR)

        # ── Bottom-left: Step response ──
        pw = self.plots[2]
        if "step_t" in data and "step_s" in data:
            pw.plot(data["step_t"], data["step_s"],
                    pen=pg.mkPen(ACCENT_3, width=1.5))
        pw.setTitle('Step Response', color=ACCENT_3, size='9pt')
        pw.setLabel('bottom', 'Time' if plane == 's' else 'n',
                    color=TEXT_COLOR)

        # ── Bottom-right: Magnitude response ──
        pw = self.plots[3]
        if "bode_freq" in data and "bode_mag" in data:
            f = np.asarray(data["bode_freq"], dtype=float)
            m = np.asarray(data["bode_mag"], dtype=float)
            good = f > 0
            if np.any(good):
                pw.setLogMode(x=True, y=False)
                pw.plot(f[good], m[good],
                        pen=pg.mkPen(ACCENT_5, width=1.5))
        pw.setTitle('Magnitude', color=ACCENT_5, size='9pt')
        pw.setLabel('bottom',
                    'Freq (rad/s)' if plane == 's' else 'Freq (Hz)',
                    color=TEXT_COLOR)
        pw.setLabel('left', 'dB', color=TEXT_COLOR)


# ═══════════════════════════════════════════════════════════════
#  MODE 7: SIGNAL MATCH GAME
# ═══════════════════════════════════════════════════════════════

class SignalMatchPlot(BasePlotWidget):
    """
    2-panel: Main view (target vs user signal), Progress/Score view.
    """

    def __init__(self, parent=None):
        super().__init__(nrows=2, ncols=1, parent=parent)
        
        # Panel 1: Signals
        self._l_target = self.plots[0].plot(pen=pg.mkPen(TEXT_COLOR, width=2, style=_DASH))
        self._l_user = self.plots[0].plot(pen=pg.mkPen(ACCENT_4, width=3))
        self.plots[0].setLabel('left', 'Amplitude', color=TEXT_COLOR)
        self.plots[0].setYRange(-2.5, 2.5)
        
        self._solution_text = pg.TextItem("", color=ACCENT_3, anchor=(0, 0))
        self._solution_text.setFont(QFont('Consolas', 11))
        self.plots[0].addItem(self._solution_text)

        # Panel 2: Score bar (using a BarGraphItem)
        self._bar = pg.BarGraphItem(x=[0], height=[0], width=0.5, brush=ACCENT_2)
        self.plots[1].addItem(self._bar)
        self.plots[1].setYRange(0, 100)
        self.plots[1].setXRange(-1, 1)
        self.plots[1].hideAxis('bottom')
        self.plots[1].setLabel('left', 'Match %', color=TEXT_COLOR)
        
        self._score_text = pg.TextItem("0%", color=TEXT_COLOR, anchor=(0.5, 0.5))
        self._score_text.setFont(QFont('Consolas', 24, QFont.Weight.Bold))
        self.plots[1].addItem(self._score_text)
        self._score_text.setPos(0, 50)

    def update_plot(self, data):
        t = data.get("t", np.linspace(0, 1, 400))
        
        if "target" in data:
            self._l_target.setData(t, data["target"])
            
        if "user" in data:
            self._l_user.setData(t, data["user"])
            
        score = data.get("score", 0)
        self._bar.setOpts(height=[score])
        self._score_text.setText(f"{score:.1f}%")
        
        if score > 95:
            self._bar.setOpts(brush=ACCENT_4) # Green
            self._score_text.setColor(ACCENT_4)
        elif score > 80:
            self._bar.setOpts(brush=ACCENT_3) # Yellow
            self._score_text.setColor(ACCENT_3)
        else:
            self._bar.setOpts(brush=ACCENT_2) # Red
            self._score_text.setColor(TEXT_COLOR)
            
        if data.get("view_solution", False) and "target_params" in data:
            tp = data["target_params"]
            self._solution_text.setText(
                f"TARGET SOLUTION:\n"
                f"Waveform: {tp.get('waveform', '')}\n"
                f"Freq: {tp.get('freq', 0):.1f} Hz\n"
                f"Amp: {tp.get('amp', 0):.2f}\n"
                f"Phase: {tp.get('phase', 0):.0f}°"
            )
            self._solution_text.setVisible(True)
        else:
            self._solution_text.setVisible(False)
            
        self.plots[0].setTitle(
            f'Match the Target Signal!  |  Current Freq: {data.get("user_freq", 0):.1f}Hz',
            color=ACCENT_1, size='10pt'
        )

# ═══════════════════════════════════════════════════════════════
#  MODE 8: IMAGE FILTER LAB
# ═══════════════════════════════════════════════════════════════

class ImageFilterPlot(BasePlotWidget):
    """
    Shows two image panels side-by-side:
    Left: Original snapshot
    Right: Real-time filtered image
    """
    def __init__(self, parent=None):
        super().__init__(nrows=1, ncols=2, parent=parent)
        
        self.plots[0].setTitle("Original Snapshot", color=ACCENT_1, size='10pt')
        self.plots[1].setTitle("Filtered Result", color=ACCENT_4, size='10pt')
        
        # Hide axes for image display
        for p in self.plots:
            p.hideAxis('bottom')
            p.hideAxis('left')
            p.setAspectLocked(True)
            p.invertY(True) # Images usually have origin at top-left
            
        self.img_orig = pg.ImageItem()
        self.img_filt = pg.ImageItem()
        
        self.plots[0].addItem(self.img_orig)
        self.plots[1].addItem(self.img_filt)

    def update_plot(self, data):
        # We expect data to contain 'original' and 'filtered' as numpy arrays
        # OpenCV uses BGR natively, but PyQtGraph ImageItem needs (W, H, C) RGB
        
        if "original" in data and data["original"] is not None:
            # OpenCV shape is (H, W, C), pyqtgraph expects (W, H, C)
            orig_rgb = data["original"][..., ::-1] # BGR to RGB
            orig_rgb = np.swapaxes(orig_rgb, 0, 1)
            self.img_orig.setImage(orig_rgb, autoLevels=False)
            
        if "filtered" in data and data["filtered"] is not None:
            filt_rgb = data["filtered"][..., ::-1] # BGR to RGB
            filt_rgb = np.swapaxes(filt_rgb, 0, 1)
            self.img_filt.setImage(filt_rgb, autoLevels=False)
            
        filter_type = data.get("filter_type", "None")
        intensity = data.get("intensity", 0.0)
        self.plots[1].setTitle(f"Filter: {filter_type} (Intensity: {intensity:.2f})", color=ACCENT_4, size='10pt')
