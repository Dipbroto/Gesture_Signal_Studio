"""
main.py — Gesture Signal Studio Entry Point

Wires together:
  • VideoWorker  → camera + hand tracking (QThread)
  • AudioWorker  → real-time audio filtering (QThread)
  • ModeManager  → gesture → DSP parameter mapping
  • 6 DSP Engines → signal processing computation
  • MainWindow   → PySide6 GUI with live plots

Run:
    python main.py
"""

import sys
import os
import numpy as np

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer

from gui.main_window import MainWindow
from workers.video_worker import VideoWorker
from workers.audio_worker import AudioWorker
from gesture_mapping import Mode, GestureState

# Import all DSP engines
from signal_engine import SignalGenerator
from convolution_engine import make_signal, convolve_signals, ConvolutionAnimator
from fourier_engine import (
    fourier_series_general, compute_fft, compute_fft_timed,
    compute_dft_timed, magnitude_spectrum, phase_spectrum,
    frequency_axis, apply_window,
)
from sampling_engine import (
    generate_continuous, sample_signal, check_aliasing,
    sinc_interpolation, zero_order_hold, first_order_hold, quantize,
)
from filter_engine import (
    design_filter, compute_frequency_response, compute_poles_zeros,
    check_stability, impulse_response, step_response,
)
from transform_engine import (
    TransformState, compute_transfer_function_s,
    compute_transfer_function_z, stability_analysis_s,
    stability_analysis_z, format_transfer_function,
)
from image_engine import apply_image_filter
import random


# ═══════════════════════════════════════════════════════════════
#  APPLICATION CONTROLLER
# ═══════════════════════════════════════════════════════════════

class AppController:
    """
    Central controller that:
      1. Receives gesture updates from VideoWorker
      2. Extracts mode-specific DSP parameters
      3. Runs the appropriate DSP engine
      4. Pushes plot data to the active plot widget
    """

    def __init__(self, window: MainWindow, video_worker: VideoWorker):
        self.window = window
        self.video_worker = video_worker
        self.sig_gen = SignalGenerator()

        # Convolution state
        self._conv_x = make_signal("rect_pulse", 10, 64)
        self._conv_h = make_signal("rect_pulse", 5, 64)
        self.conv_animator = ConvolutionAnimator(self._conv_x, self._conv_h)

        # Transform state
        self.transform_state = TransformState()
        self._prev_pole_pos = None
        self._prev_zero_pos = None

        # Game state
        self._game_target = self._generate_random_target()
        self._game_cooldown = 0
        
        # Image Filter state
        self._image_snapshot = None

        # Latest gesture state (updated by video worker, consumed by timer)
        self._latest_gs = GestureState()
        self._latest_params = {}
        self._is_processing = False

        # Plot update timer — decoupled from camera at ~8 FPS
        from PySide6.QtCore import QTimer
        self._plot_timer = QTimer()
        self._plot_timer.setInterval(125)  # 125ms = 8 FPS
        self._plot_timer.timeout.connect(self._on_plot_tick)
        self._plot_timer.start()

    def on_gesture_updated(self, gs: GestureState):
        """Called each time VideoWorker emits new gesture data.
        Only stores the latest state — actual DSP runs on the timer."""
        self._latest_gs = gs
        self.window.update_hand_status(gs)
        params = self.window.mode_manager.extract_parameters(gs)
        self.window._update_param_display(params)
        self._latest_params = params

    def _on_plot_tick(self):
        """Timer-driven DSP + plot update — decoupled from camera FPS."""
        if self._is_processing:
            return
        self._is_processing = True

        params = self._latest_params
        if not params:
            self._is_processing = False
            return

        try:
            mode = self.window.mode_manager.current_mode

            if mode == Mode.SIGNAL_GENERATOR:
                self._process_signal_generator(params)
            elif mode == Mode.CONVOLUTION:
                self._process_convolution(params)
            elif mode == Mode.FOURIER_LAB:
                self._process_fourier(params)
            elif mode == Mode.SAMPLING:
                self._process_sampling(params)
            elif mode == Mode.FILTER_DESIGN:
                self._process_filter(params)
            elif mode == Mode.TRANSFORM_EXPLORER:
                self._process_transform(params)
            elif mode == Mode.SIGNAL_MATCH_GAME:
                self._process_game(params)
            elif mode == Mode.IMAGE_FILTER:
                self._process_image_filter(params)
        except Exception:
            pass
        finally:
            self._is_processing = False

    # ── Mode 1: Signal Generator ────────────────────────────────

    def _process_signal_generator(self, params):
        duration = 1.0
        sr = 400

        # Convert phase from degrees to radians for signal_engine
        phase_a_rad = np.radians(params["phase_a"])
        phase_b_rad = np.radians(params["phase_b"])

        t, sig_a = self.sig_gen.generate(
            params["waveform_a"], params["freq_a"],
            params["amp_a"], phase_a_rad, duration, sr
        )
        _, sig_b = self.sig_gen.generate(
            params["waveform_b"], params["freq_b"],
            params["amp_b"], phase_b_rad, duration, sr
        )

        if params["operation"] == "add":
            result = sig_a + sig_b
        else:
            result = sig_a * sig_b

        plot_data = {
            "t": t, "signal_a": sig_a, "signal_b": sig_b,
            "result": result, "operation": params["operation"],
            "waveform_a": params["waveform_a"],
            "waveform_b": params["waveform_b"],
            "freq_a": params["freq_a"], "amp_a": params["amp_a"],
            "phase_a": params["phase_a"],
            "freq_b": params["freq_b"], "amp_b": params["amp_b"],
            "phase_b": params["phase_b"],
        }
        self.window.plot_widgets[Mode.SIGNAL_GENERATOR].update_plot(plot_data)

    # ── Mode 2: Convolution ─────────────────────────────────────

    def _process_convolution(self, params):
        N = 64

        # Update signals based on hand gestures
        self._conv_x = make_signal(params["input_shape"],
                                    params["input_width"], N)
        self._conv_h = make_signal(params["kernel_shape"],
                                    params["kernel_width"], N)

        # Advance animation (unless frozen)
        if not params["freeze"]:
            self.conv_animator.step()

        if self.conv_animator.is_complete:
            # Recreate animator with current signals
            self.conv_animator = ConvolutionAnimator(self._conv_x, self._conv_h)

        # Get plot data
        pos = self.conv_animator.current_position
        full_output = convolve_signals(self._conv_x, self._conv_h)

        # Compute overlap at current position
        x = self._conv_x
        h = self._conv_h
        h_flipped = h[::-1]
        L_y = len(x) + len(h) - 1

        # Kernel flipped and shifted
        flipped_indices = np.arange(len(h_flipped)) + pos - len(h) + 1
        overlap_start = max(0, pos - len(h) + 1)
        overlap_end = min(len(x), pos + 1)

        overlap_product = None
        overlap_indices = None
        if overlap_start < overlap_end:
            overlap_indices = np.arange(overlap_start, overlap_end)
            # product of x and shifted-flipped h in the overlap region
            product = []
            for k in overlap_indices:
                h_idx = pos - k
                if 0 <= h_idx < len(h):
                    product.append(x[k] * h[h_idx])
                else:
                    product.append(0.0)
            overlap_product = np.array(product)

        # Partial output (up to current position)
        partial_output = full_output[:pos + 1] if pos < len(full_output) else full_output

        plot_data = {
            "input": self._conv_x,
            "kernel": self._conv_h,
            "input_shape": params["input_shape"],
            "kernel_shape": params["kernel_shape"],
            "kernel_flipped": h_flipped,
            "flipped_indices": flipped_indices,
            "slide_pos": pos,
            "overlap_product": overlap_product,
            "overlap_indices": overlap_indices,
            "partial_output": partial_output,
            "output": full_output,
        }
        self.window.plot_widgets[Mode.CONVOLUTION].update_plot(plot_data)

    # ── Mode 3: Fourier Lab ─────────────────────────────────────

    def _process_fourier(self, params):
        sr = 500
        duration = 1.0
        N = int(sr * duration)
        t = np.linspace(0, duration, N, endpoint=False)

        # Generate target waveform and Fourier series reconstruction
        freq = params["signal_freq"]
        amp = params["amplitude"]
        n_harm = params["num_harmonics"]

        # Original waveform
        target = params.get("target_wave", "square")
        reconstruction, harmonics = fourier_series_general(
            t * freq, n_harm, target
        )
        reconstruction = reconstruction * amp

        # Scale harmonics
        harmonics_scaled = [h * amp for h in harmonics]

        # Generate the "ideal" target for comparison
        from signal_engine import SignalGenerator
        gen = SignalGenerator()
        wave_map = {"square": "square", "sawtooth": "sawtooth",
                    "triangle": "triangle", "pulse": "square"}
        wf = wave_map.get(target, "square")
        _, original = gen.generate(wf, freq, amp, 0, duration, sr)

        # FFT of the reconstruction
        windowed = apply_window(reconstruction, params["window_type"])
        fft_result = compute_fft(windowed)
        freq_ax = frequency_axis(N, sr)
        mag_db = magnitude_spectrum(fft_result)
        phase_deg = phase_spectrum(fft_result)

        # Only show positive frequencies
        half = N // 2
        freq_pos = freq_ax[:half]
        mag_pos = mag_db[:half]
        phase_pos = phase_deg[:half]

        plot_data = {
            "t": t, "original": original, "reconstruction": reconstruction,
            "harmonics": harmonics_scaled[:6],
            "num_harmonics": n_harm,
            "freq": freq_pos, "magnitude_db": mag_pos, "phase_deg": phase_pos,
            "show_dft_comparison": params["show_dft_comparison"],
        }

        # DFT vs FFT speed comparison
        if params["show_dft_comparison"]:
            short_signal = reconstruction[:128]  # use short signal for DFT
            _, dft_time = compute_dft_timed(short_signal)
            _, fft_time = compute_fft_timed(short_signal)
            plot_data["dft_time"] = dft_time
            plot_data["fft_time"] = fft_time

        self.window.plot_widgets[Mode.FOURIER_LAB].update_plot(plot_data)

    # ── Mode 4: Sampling ────────────────────────────────────────

    def _process_sampling(self, params):
        duration = 0.5
        freq = params["signal_freq"]
        fs = params["sampling_rate"]

        # Generate continuous signal
        t_cont, x_cont = generate_continuous(
            params["signal_type"], freq, duration, oversample_rate=2000
        )

        # Sample it
        t_samp, x_samp, _ = sample_signal(t_cont, x_cont, fs)

        # Check aliasing
        is_aliased, alias_freq, alias_msg = check_aliasing(freq, fs)

        # Reconstruction
        t_recon = t_cont  # reconstruct at the continuous time points
        try:
            x_recon = sinc_interpolation(t_samp, x_samp, t_recon)
        except Exception:
            x_recon = np.zeros_like(t_recon)

        try:
            x_zoh = zero_order_hold(t_samp, x_samp, t_recon)
        except Exception:
            x_zoh = np.zeros_like(t_recon)

        try:
            x_foh = first_order_hold(t_samp, x_samp, t_recon)
        except Exception:
            x_foh = np.zeros_like(t_recon)

        # Quantization
        bits = params["quant_bits"]
        x_quant, q_levels, q_error = quantize(x_cont, bits)

        plot_data = {
            "t_continuous": t_cont, "x_continuous": x_cont,
            "t_sampled": t_samp, "x_sampled": x_samp,
            "t_reconstructed": t_recon, "x_reconstructed": x_recon,
            "x_zoh": x_zoh, "x_foh": x_foh,
            "sampling_rate": fs, "signal_freq": freq,
            "is_aliased": is_aliased, "alias_freq": alias_freq,
            "alias_message": alias_msg,
            "x_quantized": x_quant, "quant_bits": bits,
            "quant_levels": len(q_levels) if hasattr(q_levels, '__len__') else 2**bits,
            "quant_error": q_error,
        }
        self.window.plot_widgets[Mode.SAMPLING].update_plot(plot_data)

    # ── Mode 5: Filter Design ──────────────────────────────────

    def _process_filter(self, params):
        fs = 44100
        cutoff = min(params["cutoff_freq"], fs / 2 - 1)
        order = params["filter_order"]
        ftype = params["filter_design"]
        response = params["filter_response"]
        bw = params["bandwidth"]

        # For bandpass/bandstop, need two cutoff frequencies
        bandwidth = min(bw, fs / 2 - cutoff - 1)
        if bandwidth < 10:
            bandwidth = 10

        try:
            b, a = design_filter(ftype, response, order, cutoff, fs,
                                  bandwidth=bandwidth)
        except Exception:
            # Fallback to simple butterworth lowpass
            b, a = design_filter("butter", "lowpass", 4, 1000, fs)

        # Frequency response
        try:
            freq, mag_db, phase_deg = compute_frequency_response(b, a, fs)
        except Exception:
            freq = np.array([1])
            mag_db = np.array([0])
            phase_deg = np.array([0])

        # Pole-zero
        try:
            zeros, poles, gain = compute_poles_zeros(b, a)
            is_stable, stab_msg = check_stability(poles)
        except Exception:
            zeros, poles = np.array([]), np.array([])
            is_stable = True

        # Time domain responses
        try:
            imp_n, imp_h = impulse_response(b, a, num_points=100)
            stp_n, stp_s = step_response(b, a, num_points=100)
        except Exception:
            imp_n, imp_h = np.arange(100), np.zeros(100)
            stp_n, stp_s = np.arange(100), np.zeros(100)

        plot_data = {
            "freq": freq, "magnitude_db": mag_db, "phase_deg": phase_deg,
            "zeros": zeros, "poles": poles, "is_stable": is_stable,
            "impulse_n": imp_n, "impulse_h": imp_h,
            "step_n": stp_n, "step_s": stp_s,
            "cutoff_freq": cutoff, "filter_order": order,
            "filter_design": ftype, "filter_response": response,
        }
        self.window.plot_widgets[Mode.FILTER_DESIGN].update_plot(plot_data)

        # Optionally apply filter to live audio
        # (handled by AudioWorker — update coefficients)
        # This is triggered from the main loop if apply_to_audio is True

    # ── Mode 6: Transform Explorer ─────────────────────────────

    def _process_transform(self, params):
        plane = params["plane"]

        # Clear all poles/zeros if requested
        if params["clear_all"]:
            self.transform_state.clear()
            self._prev_pole_pos = None
            self._prev_zero_pos = None

        # Add poles (from left hand pinch)
        pole_pos = params["pole_pos"]
        if pole_pos is not None and pole_pos != self._prev_pole_pos:
            self.transform_state.add_pole(pole_pos[0], pole_pos[1])
            self._prev_pole_pos = pole_pos
        elif pole_pos is None:
            self._prev_pole_pos = None

        # Add zeros (from right hand pinch)
        zero_pos = params["zero_pos"]
        if zero_pos is not None and zero_pos != self._prev_zero_pos:
            self.transform_state.add_zero(zero_pos[0], zero_pos[1])
            self._prev_zero_pos = zero_pos
        elif zero_pos is None:
            self._prev_zero_pos = None

        # Get poles and zeros
        poles = self.transform_state.poles.copy()
        zeros = self.transform_state.zeros.copy()

        plot_data = {
            "plane": plane,
            "poles": poles,
            "zeros": zeros,
            "is_stable": True,
            "is_marginally_stable": False,
            "tf_string": "",
        }

        if len(poles) > 0 or len(zeros) > 0:
            try:
                if plane == "s":
                    # Continuous-time (Laplace)
                    tf = compute_transfer_function_s(zeros, poles)
                    num, den = tf.num, tf.den
                    stab = stability_analysis_s(poles)

                    plot_data["is_stable"] = stab.get("is_stable", True)
                    plot_data["is_marginally_stable"] = stab.get(
                        "is_marginally_stable", False)
                    plot_data["tf_string"] = format_transfer_function(
                        num, den, variable='s')

                    # Impulse & step response
                    from scipy import signal as sp_signal
                    try:
                        t_imp, h_imp = sp_signal.impulse(tf, T=np.linspace(0, 5, 500))
                        t_stp, s_stp = sp_signal.step(tf, T=np.linspace(0, 5, 500))
                        plot_data["impulse_t"] = t_imp
                        plot_data["impulse_h"] = h_imp
                        plot_data["step_t"] = t_stp
                        plot_data["step_s"] = s_stp
                    except Exception:
                        pass

                    # Bode
                    try:
                        w, mag, phase = sp_signal.bode(tf)
                        plot_data["bode_freq"] = w / (2 * np.pi)
                        plot_data["bode_mag"] = mag
                    except Exception:
                        pass

                else:
                    # Discrete-time (Z-transform)
                    tf = compute_transfer_function_z(zeros, poles, dt=1.0)
                    num, den = tf.num, tf.den
                    stab = stability_analysis_z(poles)

                    plot_data["is_stable"] = stab.get("is_stable", True)
                    plot_data["is_marginally_stable"] = stab.get(
                        "is_marginally_stable", False)
                    plot_data["tf_string"] = format_transfer_function(
                        num, den, variable='z')

                    # Impulse & step response
                    from scipy import signal as sp_signal
                    try:
                        t_imp, h_imp = sp_signal.dimpulse(tf, n=100)
                        t_stp, s_stp = sp_signal.dstep(tf, n=100)
                        plot_data["impulse_t"] = np.arange(len(h_imp[0].flatten()))
                        plot_data["impulse_h"] = h_imp[0].flatten()
                        plot_data["step_t"] = np.arange(len(s_stp[0].flatten()))
                        plot_data["step_s"] = s_stp[0].flatten()
                    except Exception:
                        pass

                    # Frequency response
                    try:
                        w, h_freq = sp_signal.freqz(num, den, worN=512)
                        plot_data["bode_freq"] = w / np.pi
                        plot_data["bode_mag"] = 20 * np.log10(
                            np.abs(h_freq) + 1e-12)
                    except Exception:
                        pass

            except Exception:
                pass

        self.window.plot_widgets[Mode.TRANSFORM_EXPLORER].update_plot(plot_data)

    # ── Mode 7: Signal Match Game ──────────────────────────────

    def _generate_random_target(self):
        """Generate a random target signal for the user to match."""
        waveforms = ["sine", "square", "triangle", "sawtooth"]
        # Use discrete values so it's easier to match
        freq = random.choice([2.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0])
        amp = random.choice([0.5, 1.0, 1.5, 2.0])
        phase = random.choice([-90.0, 0.0, 90.0, 180.0])
        
        return {
            "waveform": random.choice(waveforms),
            "freq": freq,
            "amp": amp,
            "phase": phase
        }

    def _process_game(self, params):
        import time
        now = time.time()
        
        if params.get("new_target") and now - self._game_cooldown > 1.0:
            self._game_target = self._generate_random_target()
            self._game_cooldown = now

        duration = 1.0
        sr = 400

        # Generate User Signal
        user_phase_rad = np.radians(params["phase"])
        t, user_sig = self.sig_gen.generate(
            params["waveform"], params["freq"],
            params["amp"], user_phase_rad, duration, sr
        )
        
        # Generate Target Signal
        target = self._game_target
        target_phase_rad = np.radians(target["phase"])
        _, target_sig = self.sig_gen.generate(
            target["waveform"], target["freq"],
            target["amp"], target_phase_rad, duration, sr
        )

        # Compute Score (MSE to percentage)
        mse = np.mean((user_sig - target_sig) ** 2)
        score = max(0, 100 * (1 - (mse / 4.0)))
        
        # Auto-advance if perfect match
        if score > 98.0 and now - self._game_cooldown > 2.0:
            self._game_target = self._generate_random_target()
            self._game_cooldown = now

        plot_data = {
            "t": t,
            "user": user_sig,
            "target": target_sig,
            "score": score,
            "view_solution": params.get("view_solution", False),
            "target_params": target,
            "user_freq": params["freq"]
        }
        self.window.plot_widgets[Mode.SIGNAL_MATCH_GAME].update_plot(plot_data)

    # ── Mode 8: Image Filter Lab ───────────────────────────────

    def _process_image_filter(self, params):
        if params.get("snapshot_requested", False) or self._image_snapshot is None:
            # Capture new frame from video worker
            raw_frame = self.video_worker.get_raw_frame()
            if raw_frame is not None:
                self._image_snapshot = raw_frame

        filtered = apply_image_filter(
            self._image_snapshot,
            filter_type=params.get("filter_type", "None"),
            intensity=params.get("intensity", 0.0)
        )

        plot_data = {
            "original": self._image_snapshot,
            "filtered": filtered,
            "filter_type": params.get("filter_type", "None"),
            "intensity": params.get("intensity", 0.0)
        }
        self.window.plot_widgets[Mode.IMAGE_FILTER].update_plot(plot_data)


# ═══════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Gesture Signal Studio")

    # Create main window
    window = MainWindow()

    # Create workers
    video_worker = VideoWorker(camera_index=0)
    audio_worker = AudioWorker(sample_rate=44100, block_size=1024)

    # Create controller
    controller = AppController(window, video_worker)

    # Connect video worker signals (QueuedConnection prevents video thread blocking)
    from PySide6.QtCore import Qt
    video_worker.frame_ready.connect(
        window.video_widget.update_frame, Qt.ConnectionType.QueuedConnection)
    video_worker.gesture_updated.connect(
        controller.on_gesture_updated, Qt.ConnectionType.QueuedConnection)

    # Start workers
    video_worker.start()
    # Audio worker starts on demand (Mode 5 with apply_to_audio)
    # audio_worker.start()

    # Show window
    window.show()

    # Clean shutdown
    def cleanup():
        video_worker.stop()
        video_worker.wait(3000)
        audio_worker.stop()
        audio_worker.wait(3000)

    app.aboutToQuit.connect(cleanup)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
