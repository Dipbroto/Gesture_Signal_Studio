from dataclasses import dataclass, field
from enum import IntEnum
import time


class Mode(IntEnum):
    SIGNAL_GENERATOR   = 1
    CONVOLUTION        = 2
    FOURIER_LAB        = 3
    SAMPLING           = 4
    FILTER_DESIGN      = 5
    TRANSFORM_EXPLORER = 6
    SIGNAL_MATCH_GAME  = 7
    IMAGE_FILTER       = 8
    VIDEO_FILTER       = 9


MODE_NAMES = {
    Mode.SIGNAL_GENERATOR:   "Signal Generator",
    Mode.CONVOLUTION:        "Convolution",
    Mode.FOURIER_LAB:        "Fourier Lab",
    Mode.SAMPLING:           "Sampling",
    Mode.FILTER_DESIGN:      "Filter Design",
    Mode.TRANSFORM_EXPLORER: "Transform Explorer",
    Mode.SIGNAL_MATCH_GAME:  "Signal Match Game",
    Mode.IMAGE_FILTER:       "Image Filter",
    Mode.VIDEO_FILTER:       "Video Filter Lab",
}

MODE_ICONS = {
    Mode.SIGNAL_GENERATOR:   "\U0001f3b5",
    Mode.CONVOLUTION:        "\U0001f504",
    Mode.FOURIER_LAB:        "\U0001f4ca",
    Mode.SAMPLING:           "\U0001f39a",
    Mode.FILTER_DESIGN:      "\U0001f527",
    Mode.TRANSFORM_EXPLORER: "\U0001f4d0",
    Mode.SIGNAL_MATCH_GAME:  "\U0001f3ae",
    Mode.IMAGE_FILTER:       "\U0001f3dd",
    Mode.VIDEO_FILTER:       "\U0001f3a5",
}

MODE_COLORS_BGR = {
    Mode.SIGNAL_GENERATOR:   (0, 200, 255),
    Mode.CONVOLUTION:        (255, 100, 100),
    Mode.FOURIER_LAB:        (100, 255, 100),
    Mode.SAMPLING:           (255, 255, 100),
    Mode.FILTER_DESIGN:      (100, 100, 255),
    Mode.TRANSFORM_EXPLORER: (200, 100, 255),
    Mode.SIGNAL_MATCH_GAME:  (50, 255, 200),
    Mode.IMAGE_FILTER:       (255, 200, 100),
    Mode.VIDEO_FILTER:       (100, 255, 255),
}

MODE_COLORS_HEX = {
    Mode.SIGNAL_GENERATOR:   "#FFC800",
    Mode.CONVOLUTION:        "#6464FF",
    Mode.FOURIER_LAB:        "#64FF64",
    Mode.SAMPLING:           "#64FFFF",
    Mode.FILTER_DESIGN:      "#FF6464",
    Mode.TRANSFORM_EXPLORER: "#FF64C8",
    Mode.SIGNAL_MATCH_GAME:  "#C8FF32",
    Mode.IMAGE_FILTER:       "#64C8FF",
    Mode.VIDEO_FILTER:       "#FFFF64",
}


@dataclass
class HandState:
    detected: bool = False
    x: float = 0.5
    y: float = 0.5
    pinch_distance: float = 100.0
    pinching: bool = False
    pinch_point: tuple = (0, 0)
    finger_count: int = 0
    wrist_angle: float = 0.0
    fist_closed: bool = False
    center: tuple = (0, 0)


@dataclass
class GestureState:
    left: HandState  = field(default_factory=HandState)
    right: HandState = field(default_factory=HandState)
    frame_width: int  = 640
    frame_height: int = 480


def map_range(value, in_min, in_max, out_min, out_max):
    value = max(in_min, min(in_max, value))
    if in_max == in_min:
        return out_min
    normalised = (value - in_min) / (in_max - in_min)
    return out_min + normalised * (out_max - out_min)


def map_range_log(value, in_min, in_max, out_min, out_max):
    value = max(in_min, min(in_max, value))
    if in_max == in_min:
        return out_min
    normalised = (value - in_min) / (in_max - in_min)
    if out_min <= 0:
        out_min = 1e-6
    return out_min * (out_max / out_min) ** normalised


class GestureDebouncer:
    def __init__(self, hold_time=0.3):
        self.hold_time = hold_time
        self._values = {}

    def update(self, key, raw_value):
        now = time.time()

        if key not in self._values:
            self._values[key] = (raw_value, raw_value, now)
            return raw_value

        stable, candidate, ts = self._values[key]

        if raw_value == candidate:
            if now - ts >= self.hold_time:
                stable = candidate
        else:
            candidate = raw_value
            ts = now

        self._values[key] = (stable, candidate, ts)
        return stable


class ModeManager:
    def __init__(self):
        self.current_mode = Mode.SIGNAL_GENERATOR
        self.debouncer = GestureDebouncer(hold_time=0.3)

    def set_mode(self, mode_number):
        try:
            self.current_mode = Mode(mode_number)
        except ValueError:
            pass

    @property
    def mode_name(self):
        return MODE_NAMES[self.current_mode]

    @property
    def mode_icon(self):
        return MODE_ICONS[self.current_mode]

    @property
    def mode_color_bgr(self):
        return MODE_COLORS_BGR[self.current_mode]

    @property
    def mode_color_hex(self):
        return MODE_COLORS_HEX[self.current_mode]

    def extract_parameters(self, gesture_state: GestureState) -> dict:
        extractors = {
            Mode.SIGNAL_GENERATOR:   self._params_signal_generator,
            Mode.CONVOLUTION:        self._params_convolution,
            Mode.FOURIER_LAB:        self._params_fourier,
            Mode.SAMPLING:           self._params_sampling,
            Mode.FILTER_DESIGN:      self._params_filter,
            Mode.TRANSFORM_EXPLORER: self._params_transform,
            Mode.SIGNAL_MATCH_GAME:  self._params_game,
            Mode.IMAGE_FILTER:       self._params_image_filter,
            Mode.VIDEO_FILTER:       self._params_video_filter,
        }
        return extractors.get(self.current_mode, lambda gs: {})(gesture_state)


    def _params_signal_generator(self, gs: GestureState) -> dict:
        left, right = gs.left, gs.right

        freq_a  = map_range_log(1.0 - left.y, 0, 1, 1, 50) if left.detected else 5.0
        amp_a   = map_range(left.pinch_distance, 0, 200, 0, 2)  if left.detected else 1.0
        phase_a = map_range(left.wrist_angle, -90, 90, -180, 180) if left.detected else 0.0

        freq_b  = map_range_log(1.0 - right.y, 0, 1, 1, 50) if right.detected else 5.0
        amp_b   = map_range(right.pinch_distance, 0, 200, 0, 2)  if right.detected else 1.0
        phase_b = map_range(right.wrist_angle, -90, 90, -180, 180) if right.detected else 0.0

        wave_map = {0: "sine", 1: "sine", 2: "square",
                    3: "triangle", 4: "sawtooth", 5: "sawtooth"}
        wf_a = wave_map.get(
            self.debouncer.update("wave_L", left.finger_count if left.detected else 1), "sine")
        wf_b = wave_map.get(
            self.debouncer.update("wave_R", right.finger_count if right.detected else 1), "sine")

        operation = "multiply" if (left.detected and left.fist_closed) else "add"

        return dict(
            freq_a=freq_a, amp_a=amp_a, phase_a=phase_a, waveform_a=wf_a,
            freq_b=freq_b, amp_b=amp_b, phase_b=phase_b, waveform_b=wf_b,
            operation=operation,
            left_detected=left.detected, right_detected=right.detected,
        )


    def _params_convolution(self, gs: GestureState) -> dict:
        left, right = gs.left, gs.right

        input_pos  = (left.x, left.y)   if left.detected  else None
        kernel_pos = (right.x, right.y) if right.detected else None

        freeze = ((left.detected and left.pinching) or
                  (right.detected and right.pinching))

        shape_map = {0: "impulse", 1: "rect_pulse", 2: "triangle",
                     3: "exponential", 4: "gaussian", 5: "sinc"}
        input_shape = shape_map.get(
            self.debouncer.update("cI", left.finger_count if left.detected else 1),
            "rect_pulse")
        kernel_shape = shape_map.get(
            self.debouncer.update("cK", right.finger_count if right.detected else 1),
            "rect_pulse")

        input_width = map_range(1.0 - left.y, 0, 1, 3, 30) if left.detected else 10
        kernel_width = map_range(1.0 - right.y, 0, 1, 3, 30) if right.detected else 5

        return dict(
            input_pos=input_pos, kernel_pos=kernel_pos, freeze=freeze,
            input_shape=input_shape, kernel_shape=kernel_shape,
            input_width=int(input_width), kernel_width=int(kernel_width),
            left_detected=left.detected, right_detected=right.detected,
        )


    def _params_fourier(self, gs: GestureState) -> dict:
        left, right = gs.left, gs.right

        signal_freq = map_range_log(1.0 - left.y, 0, 1, 1, 50) if left.detected else 5.0
        amplitude   = map_range(1.0 - right.y, 0, 1, 0.1, 2)    if right.detected else 1.0

        num_harmonics = max(1, self.debouncer.update(
            "harm", right.finger_count if right.detected else 1))

        zoom = map_range(left.pinch_distance, 0, 200, 1, 10) if left.detected else 5.0

        show_dft = right.detected and right.pinching

        win_map = {0: "rectangular", 1: "rectangular", 2: "hamming",
                   3: "hanning", 4: "blackman", 5: "kaiser"}
        window = win_map.get(
            self.debouncer.update("win", left.finger_count if left.detected else 0),
            "rectangular")

        wave_map = {0: "square", 1: "square", 2: "sawtooth",
                    3: "triangle", 4: "pulse", 5: "custom"}
        target_wave = wave_map.get(
            self.debouncer.update("fwave", right.finger_count if right.detected else 1),
            "square")

        return dict(
            signal_freq=signal_freq, amplitude=amplitude,
            num_harmonics=num_harmonics, zoom=zoom,
            show_dft_comparison=show_dft, window_type=window,
            target_wave=target_wave,
            left_detected=left.detected, right_detected=right.detected,
        )


    def _params_sampling(self, gs: GestureState) -> dict:
        left, right = gs.left, gs.right

        sampling_rate = map_range(1.0 - left.y, 0, 1, 5, 500) if left.detected else 100
        signal_freq   = map_range_log(1.0 - right.y, 0, 1, 1, 100) if right.detected else 10.0
        quant_bits    = int(map_range(left.pinch_distance, 0, 200, 2, 16)) if left.detected else 8

        show_reconstruction = right.detected and right.pinching

        sig_map = {0: "sine", 1: "sine", 2: "multi_sine",
                   3: "square", 4: "chirp", 5: "custom"}
        signal_type = sig_map.get(
            self.debouncer.update("ss", left.finger_count if left.detected else 1), "sine")

        return dict(
            sampling_rate=sampling_rate, signal_freq=signal_freq,
            quant_bits=quant_bits, show_reconstruction=show_reconstruction,
            signal_type=signal_type,
            left_detected=left.detected, right_detected=right.detected,
        )


    def _params_filter(self, gs: GestureState) -> dict:
        left, right = gs.left, gs.right

        cutoff   = map_range_log(left.x, 0, 1, 10, 10000) if left.detected else 1000
        order    = int(map_range(1.0 - left.y, 0, 1, 1, 10)) if left.detected else 4
        bandwidth = map_range_log(right.x, 0, 1, 100, 5000) if right.detected else 1000

        resp_map = {0: "lowpass", 1: "lowpass", 2: "highpass",
                    3: "bandpass", 4: "bandstop", 5: "bandstop"}
        response = resp_map.get(
            self.debouncer.update("fr", left.finger_count if left.detected else 1), "lowpass")

        design_map = {0: "butter", 1: "butter", 2: "cheby1",
                      3: "cheby2", 4: "ellip", 5: "bessel"}
        design = design_map.get(
            self.debouncer.update("fd", right.finger_count if right.detected else 1), "butter")

        apply_audio = right.detected and right.pinching

        return dict(
            cutoff_freq=cutoff, filter_order=order,
            filter_response=response, filter_design=design,
            bandwidth=bandwidth, apply_to_audio=apply_audio,
            left_detected=left.detected, right_detected=right.detected,
        )


    def _params_transform(self, gs: GestureState) -> dict:
        left, right = gs.left, gs.right

        pole_pos = None
        zero_pos = None

        if left.detected and left.pinching:
            pole_pos = (
                map_range(left.x, 0, 1, -3, 3),
                map_range(left.y, 0, 1, 3, -3),
            )

        if right.detected and right.pinching:
            zero_pos = (
                map_range(right.x, 0, 1, -3, 3),
                map_range(right.y, 0, 1, 3, -3),
            )

        plane_idx = self.debouncer.update(
            "plane", left.finger_count if left.detected else 1)
        plane = "z" if plane_idx >= 3 else "s"

        clear_all = right.detected and right.fist_closed
        show_3d   = left.detected  and left.fist_closed

        return dict(
            pole_pos=pole_pos, zero_pos=zero_pos, plane=plane,
            clear_all=clear_all, show_3d=show_3d,
            left_detected=left.detected, right_detected=right.detected,
        )


    def _params_game(self, gs: GestureState) -> dict:
        left, right = gs.left, gs.right

        freq  = map_range_log(1.0 - left.y, 0, 1, 1, 50) if left.detected else 5.0
        amp   = map_range(left.pinch_distance, 0, 200, 0.1, 2.0)  if left.detected else 1.0
        phase = map_range(left.wrist_angle, -90, 90, -180, 180) if left.detected else 0.0

        wave_map = {0: "sine", 1: "sine", 2: "square",
                    3: "triangle", 4: "sawtooth", 5: "sawtooth"}
        waveform = wave_map.get(
            self.debouncer.update("g_wave", left.finger_count if left.detected else 1), "sine")

        view_solution = right.detected and right.pinching
        new_target = right.detected and right.fist_closed

        return dict(
            freq=freq, amp=amp, phase=phase, waveform=waveform,
            view_solution=view_solution, new_target=new_target,
            left_detected=left.detected, right_detected=right.detected,
        )


    def _params_image_filter(self, gs: GestureState) -> dict:
        params = {
            "filter_type": "None",
            "intensity": 0.5,
            "snapshot_requested": False
        }

        if gs.left.detected:
            fingers = gs.left.finger_count
            if fingers == 0:
                params["filter_type"] = "None"
            elif fingers == 1:
                params["filter_type"] = "Blur"
            elif fingers == 2:
                params["filter_type"] = "Sharpen"
            elif fingers == 3:
                params["filter_type"] = "Edge"
            elif fingers == 4:
                params["filter_type"] = "Emboss"
            elif fingers >= 5:
                params["filter_type"] = "Grayscale"

            params["intensity"] = map_range(1.0 - gs.left.y, 0.0, 1.0, 0.0, 1.0)

        if gs.right.detected:
            params["snapshot_requested"] = gs.right.fist_closed

        return params


    def _params_video_filter(self, gs: GestureState) -> dict:
        params = {
            "filter_type": "None",
            "intensity": 0.5,
            "right_pinching": False,
            "right_x": 0.5,
            "right_y": 0.5
        }

        if gs.left.detected:
            fingers = gs.left.finger_count
            if fingers == 0:
                params["filter_type"] = "None"
            elif fingers == 1:
                params["filter_type"] = "Blur"
            elif fingers == 2:
                params["filter_type"] = "Sharpen"
            elif fingers == 3:
                params["filter_type"] = "Edge"
            elif fingers == 4:
                params["filter_type"] = "Emboss"
            elif fingers >= 5:
                params["filter_type"] = "Grayscale"

            params["intensity"] = map_range(1.0 - gs.left.y, 0.0, 1.0, 0.0, 1.0)

        if gs.right.detected:
            params["right_pinching"] = gs.right.pinching
            params["right_x"] = gs.right.x
            params["right_y"] = gs.right.y

        return params
