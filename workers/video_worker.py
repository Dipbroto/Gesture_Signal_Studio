"""
workers/video_worker.py — Camera + MediaPipe QThread Worker

Runs the camera capture and hand-tracking loop on a background thread,
emitting PySide6 signals with each processed frame and gesture state.
"""

import time
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from PySide6.QtCore import QThread, Signal, QMutex
from PySide6.QtGui import QImage

from hand_tracker import (
    get_landmark_points, get_handedness_labels, smooth_landmarks,
    get_pinch_distance, get_pinch_point, is_pinching,
    count_fingers, get_wrist_angle, is_fist_closed,
    get_hand_center, get_normalized_position,
    draw_landmarks, draw_gesture_info,
    HAND_CONNECTIONS
)
from gesture_mapping import GestureState, HandState


class VideoWorker(QThread):
    """
    Background thread: camera → MediaPipe → gesture state + annotated frame.

    Signals emitted:
        frame_ready(QImage)      — annotated camera frame for display
        gesture_updated(GestureState) — latest gesture data for DSP engines
    """

    frame_ready = Signal(QImage)
    gesture_updated = Signal(object)   # GestureState

    def __init__(self, camera_index=0, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self._running = False
        self._mode_name = "Signal Generator"
        self._mode_color = (0, 200, 255)
        self._mutex = QMutex()
        self._frame_buf = None
        self._latest_raw_frame = None

        # MediaPipe detector (created in run() so it lives in the worker thread)
        self._detector = None

    def set_mode_info(self, name, color_bgr):
        """Thread-safe update of mode overlay text."""
        self._mutex.lock()
        self._mode_name = name
        self._mode_color = color_bgr
        self._mutex.unlock()

    def stop(self):
        self._running = False

    def get_raw_frame(self):
        """Returns a copy of the latest raw BGR frame from the camera."""
        self._mutex.lock()
        frame = self._latest_raw_frame.copy() if self._latest_raw_frame is not None else None
        self._mutex.unlock()
        return frame

    def run(self):
        """Main loop — runs on the worker thread."""
        # Create MediaPipe detector on this thread
        base_options = python.BaseOptions(
            model_asset_path="hand_landmarker.task"
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)

        camera = cv.VideoCapture(self.camera_index)
        camera.set(cv.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
        if not camera.isOpened():
            print("VideoWorker: camera not opened")
            return

        self._running = True
        prev_left = None
        prev_right = None

        while self._running:
            t_start = time.perf_counter()

            ret, frame = camera.read()
            if not ret:
                continue

            frame = cv.flip(frame, 1)
            h, w, _ = frame.shape
            
            self._mutex.lock()
            self._latest_raw_frame = frame.copy()
            self._mutex.unlock()

            # Detect hands — MediaPipe needs RGB
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._detector.detect(mp_image)

            all_hands = get_landmark_points(frame, result)
            labels = get_handedness_labels(result)

            # Build gesture state
            gs = GestureState(frame_width=w, frame_height=h)
            smoothed_hands = []

            for points, label in zip(all_hands, labels):
                # Smooth landmarks (IIR low-pass filter)
                if label == "Left":
                    points = smooth_landmarks(points, prev_left, alpha=0.6)
                    prev_left = points
                else:
                    points = smooth_landmarks(points, prev_right, alpha=0.6)
                    prev_right = points
                smoothed_hands.append(points)

                # Populate HandState
                nx, ny = get_normalized_position(points, w, h)
                hand = HandState(
                    detected=True,
                    x=nx, y=ny,
                    pinch_distance=get_pinch_distance(points),
                    pinching=is_pinching(points),
                    pinch_point=get_pinch_point(points),
                    finger_count=count_fingers(points, label),
                    wrist_angle=get_wrist_angle(points),
                    fist_closed=is_fist_closed(points),
                    center=get_hand_center(points),
                )

                if label == "Left":
                    gs.left = hand
                else:
                    gs.right = hand

            # Draw annotations on BGR frame (correct colors for OpenCV)
            annotated = draw_landmarks(frame, smoothed_hands)

            for i, (points, label) in enumerate(zip(smoothed_hands, labels)):
                x_off = 10 if i == 0 else w // 2
                draw_gesture_info(annotated, points, label, x_offset=x_off)

            # Mode overlay
            self._mutex.lock()
            mode_name = self._mode_name
            mode_color = self._mode_color
            self._mutex.unlock()

            cv.putText(annotated,
                       f"Mode: {mode_name}",
                       (w // 2 - 100, h - 20),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2, cv.LINE_AA)

            # Single BGR→RGB conversion at the end for QImage
            self._frame_buf = cv.cvtColor(annotated, cv.COLOR_BGR2RGB)
            qimg = QImage(self._frame_buf.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            self.frame_ready.emit(qimg)

            # Emit gesture state
            self.gesture_updated.emit(gs)

            # Frame rate limiter (~30 fps / min 33ms per frame)
            elapsed = time.perf_counter() - t_start
            sleep_time = 0.033 - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        camera.release()
        self._detector.close()
