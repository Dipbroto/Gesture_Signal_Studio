import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Initialize the detector
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
]


def get_landmark_points(image, detection_result):
    h, w, _ = image.shape
    all_hands = []

    if not detection_result.hand_landmarks:
        return all_hands

    for hand_landmarks in detection_result.hand_landmarks:
        points = []
        for landmark in hand_landmarks:
            px = int(landmark.x * w)
            py = int(landmark.y * h)
            in_frame = (0.0 <= landmark.x <= 1.0) and (0.0 <= landmark.y <= 1.0)
            points.append((px, py, in_frame))
        all_hands.append(points)

    return all_hands


def draw_landmarks(image, all_hands):
    for points in all_hands:
        for start, end in HAND_CONNECTIONS:
            if points[start][2] and points[end][2]:
                pt1 = points[start][:2]
                pt2 = points[end][:2]
                cv.line(image, pt1, pt2, (0, 255, 0), 2, cv.LINE_AA)

        for px, py, visible in points:
            if visible:
                cv.circle(image, (px, py), 5, (0, 0, 255), -1, cv.LINE_AA)

    return image

def run_camera_loop():
    camera = cv.VideoCapture(0)

    if not camera.isOpened():
        print("Camera not opened")
        return

    while True:
        ret, frame = camera.read()
        if not ret:
            continue

        frame = cv.flip(frame, 1)

        # Convert BGR (OpenCV) to RGB (MediaPipe) 
        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        # Convert NumPy array to MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        detection_result = detector.detect(mp_image)

        # Extract pixel-space points once, reuse for drawing (and later, gestures)
        all_hands = get_landmark_points(frame, detection_result)

        annotated_frame = draw_landmarks(frame, all_hands)

        cv.imshow("MediaPipe Hand Detection", annotated_frame)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break
        if cv.getWindowProperty("MediaPipe Hand Detection", cv.WND_PROP_VISIBLE) < 1:
            break

    camera.release()
    cv.destroyAllWindows()
    detector.close()

if __name__ == "__main__":
    run_camera_loop()