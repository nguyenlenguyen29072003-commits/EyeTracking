
from picamera2 import Picamera2
import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =====================================
# 1. CAU HINH
# =====================================
WIDTH = 640
HEIGHT = 480

MODEL_PATH = str(
    Path(__file__).resolve().parent / "face_landmarker.task"
)

# Iris landmarks
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# =====================================
# 2. KHOI TAO MEDIAPIPE
# =====================================
options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# =====================================
# 3. KHOI TAO CAMERA
# =====================================
picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={
        "size": (WIDTH, HEIGHT),
        "format": "RGB888"
    }
)

picam2.configure(config)

# =====================================
# 4. HAM VE LANDMARK
# =====================================
def draw_points(frame, landmarks):
    h, w = frame.shape[:2]

    # Ve cac diem tren khuon mat
    for lm in landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)

        if 0 <= x < w and 0 <= y < h:
            cv2.circle(
                frame, (x, y), 1,
                (0, 255, 0), -1
            )

    # Ve tam hai mong mat
    for iris_ids, color, label in [
        (LEFT_IRIS, (255, 0, 0), "LEFT"),
        (RIGHT_IRIS, (0, 0, 255), "RIGHT")
    ]:
        if len(landmarks) <= max(iris_ids):
            continue

        points = np.array([
            [
                int(landmarks[i].x * w),
                int(landmarks[i].y * h)
            ]
            for i in iris_ids
        ])

        center = np.mean(points, axis=0).astype(int)
        cx, cy = center

        cv2.circle(
            frame, (cx, cy), 5, color, -1
        )

        cv2.putText(
            frame,
            f"{label}: ({cx},{cy})",
            (max(0, cx - 55), max(20, cy - 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, color, 1
        )

# =====================================
# 5. CHUONG TRINH CHINH
# =====================================
start_time = time.monotonic()
previous_time = start_time
frame_count = 0

try:
    with vision.FaceLandmarker.create_from_options(
        options
    ) as landmarker:

        picam2.start()
        time.sleep(2)

        print("Camera started")
        print("FaceLandmarker started")
        print("Press Q to quit")

        while True:
            # Picamera2 RGB888 -> OpenCV BGR
            frame = picam2.capture_array()

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb)
            )

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            result = landmarker.detect_for_video(
                mp_image, timestamp_ms
            )

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]

                draw_points(frame, landmarks)

                cv2.putText(
                    frame, "FACE DETECTED",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2
                )
            else:
                cv2.putText(
                    frame, "NO FACE",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2
                )

            # Tinh FPS
            current_time = time.monotonic()
            dt = current_time - previous_time
            previous_time = current_time

            fps = 1.0 / dt if dt > 0 else 0

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2
            )

            cv2.imshow(
                "EyeTracking - Face & Iris",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    picam2.stop()
    cv2.destroyAllWindows()
