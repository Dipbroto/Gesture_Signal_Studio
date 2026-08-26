import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2 as cv
import numpy as np


base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = vision.HandLandmarker.create_from_options(options)


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_TIPS = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_PIPS = [INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]
FINGER_MCPS = [INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

PINCH_THRESHOLD = 40


def get_landmark_points(image, detection_result):
    h, w, _ = image.shape
    all_hands = []

    if not detection_result.hand_landmarks:
        return all_hands

    for hand_landmarks in detection_result.hand_landmarks:
        points = []
        for lm in hand_landmarks:
            px = int(lm.x * w)
            py = int(lm.y * h)
            in_frame = (0.0 <= lm.x <= 1.0) and (0.0 <= lm.y <= 1.0)
            points.append((px, py, in_frame))
        all_hands.append(points)

    return all_hands


def get_handedness_labels(detection_result):
    return [hand[0].category_name for hand in detection_result.handedness]


def get_pinch_distance(points):
    x1, y1, _ = points[THUMB_TIP]
    x2, y2, _ = points[INDEX_TIP]
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def get_pinch_point(points):
    x1, y1, _ = points[THUMB_TIP]
    x2, y2, _ = points[INDEX_TIP]
    return (int((x1 + x2) / 2), int((y1 + y2) / 2))


def is_pinching(points):
    return get_pinch_distance(points) < PINCH_THRESHOLD


def count_fingers(points, handedness_label):
    count = 0

    if handedness_label == "Right":
        if points[THUMB_TIP][0] > points[THUMB_IP][0]:
            count += 1
    else:
        if points[THUMB_TIP][0] < points[THUMB_IP][0]:
            count += 1

    for tip_id, pip_id in zip(FINGER_TIPS, FINGER_PIPS):
        if points[tip_id][1] < points[pip_id][1]:
            count += 1

    return count


def get_wrist_angle(points):
    wx, wy, _ = points[WRIST]
    mx, my, _ = points[MIDDLE_MCP]
    dx = mx - wx
    dy = wy - my
    return np.degrees(np.arctan2(dx, dy))


def is_fist_closed(points):
    curled = sum(
        1 for tip_id, mcp_id in zip(FINGER_TIPS, FINGER_MCPS)
        if points[tip_id][1] > points[mcp_id][1]
    )
    return curled >= 3


def get_hand_center(points):
    ids = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
    xs = [points[i][0] for i in ids]
    ys = [points[i][1] for i in ids]
    return (int(np.mean(xs)), int(np.mean(ys)))


def get_normalized_position(points, frame_w, frame_h):
    cx, cy = get_hand_center(points)
    return (cx / frame_w, cy / frame_h)


def smooth_landmarks(current_points, prev_points, alpha=0.6):
    if prev_points is None:
        return current_points

    smoothed = []
    for (cx, cy, cv_flag), (px, py, _) in zip(current_points, prev_points):
        sx = int(alpha * cx + (1 - alpha) * px)
        sy = int(alpha * cy + (1 - alpha) * py)
        smoothed.append((sx, sy, cv_flag))

    return smoothed


def draw_landmarks(image, all_hands):
    for points in all_hands:
        for start, end in HAND_CONNECTIONS:
            if points[start][2] and points[end][2]:
                pt1 = points[start][:2]
                pt2 = points[end][:2]
                cv.line(image, pt1, pt2, (0, 255, 0), 2, cv.LINE_AA)

        for px, py, visible in points:
            if visible:
                cv.circle(image, (px, py), 4, (0, 0, 255), -1, cv.LINE_AA)

    return image


def draw_gesture_info(image, points, handedness_label, x_offset=10):
    fingers = count_fingers(points, handedness_label)
    pinch_dist = get_pinch_distance(points)
    pinching = is_pinching(points)
    angle = get_wrist_angle(points)
    fist = is_fist_closed(points)
    cx, cy = get_hand_center(points)

    color = (255, 200, 0)
    y = 30

    lines = [
        f"{handedness_label} Hand",
        f"Fingers: {fingers}",
        f"Pinch: {'YES' if pinching else 'no'} ({pinch_dist:.0f}px)",
        f"Angle: {angle:.1f} deg",
        f"Fist: {'CLOSED' if fist else 'open'}",
        f"Center: ({cx}, {cy})",
    ]

    for txt in lines:
        cv.putText(image, txt, (x_offset, y),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv.LINE_AA)
        y += 22

    return image


def run_camera_loop():
    camera = cv.VideoCapture(0)

    if not camera.isOpened():
        print("Camera not opened")
        return

    prev_left = None
    prev_right = None

    print("=== Hand Tracker — Gesture Test ===")
    print("Show one or two hands. Press 'q' to quit.")

    while True:
        ret, frame = camera.read()
        if not ret:
            continue

        frame = cv.flip(frame, 1)
        h, w, _ = frame.shape

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        all_hands = get_landmark_points(frame, detection_result)
        handedness = get_handedness_labels(detection_result)

        smoothed_hands = []
        for points, label in zip(all_hands, handedness):
            if label == "Left":
                points = smooth_landmarks(points, prev_left, alpha=0.6)
                prev_left = points
            else:
                points = smooth_landmarks(points, prev_right, alpha=0.6)
                prev_right = points
            smoothed_hands.append(points)

        annotated_frame = draw_landmarks(frame, smoothed_hands)

        for i, (points, label) in enumerate(zip(smoothed_hands, handedness)):
            x_off = 10 if i == 0 else w // 2
            draw_gesture_info(annotated_frame, points, label, x_offset=x_off)

        cv.imshow("Hand Tracker — Gesture Test", annotated_frame)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break
        if cv.getWindowProperty("Hand Tracker — Gesture Test",
                                cv.WND_PROP_VISIBLE) < 1:
            break

    camera.release()
    cv.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    run_camera_loop()
