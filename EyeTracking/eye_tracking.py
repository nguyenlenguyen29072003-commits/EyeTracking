
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================================
# EYE TRACKING - Raspberry Pi 5 + OV5647 + MediaPipe Tasks
# Q: Thoat | R: Bat/tat ROI | L: Bat/tat landmark
# ==========================================================
WIDTH = 640
HEIGHT = 480
MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"

RIGHT_EYE = {
    "corners": (33, 133),
    "top": 159,
    "bottom": 145,
    "iris": 468,
    "ring": (469, 470, 471, 472),
    "outline": (33, 160, 158, 133, 153, 144),
}

LEFT_EYE = {
    "corners": (362, 263),
    "top": 386,
    "bottom": 374,
    "iris": 473,
    "ring": (474, 475, 476, 477),
    "outline": (362, 385, 387, 263, 373, 380),
}


class EMAFilter:
    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.value = None

    def update(self, value):
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None


def point(landmarks, index, width, height):
    lm = landmarks[index]
    return np.array((lm.x * width, lm.y * height), dtype=np.float32)


def process_eye(frame, landmarks, eye, color, draw=True, make_roi=False):
    height, width = frame.shape[:2]
    p1 = point(landmarks, eye["corners"][0], width, height)
    p2 = point(landmarks, eye["corners"][1], width, height)
    top = point(landmarks, eye["top"], width, height)
    bottom = point(landmarks, eye["bottom"], width, height)
    iris = point(landmarks, eye["iris"], width, height)

    x_min, x_max = sorted((p1[0], p2[0]))
    y_min, y_max = sorted((top[1], bottom[1]))
    eye_width = x_max - x_min
    eye_height = y_max - y_min
    if eye_width < 1.0 or eye_height < 1.0:
        return None, None

    # Ti le theo khung anh, chua phai toa do con tro tren man hinh.
    ratio_x = float((iris[0] - x_min) / eye_width)
    ratio_y = float((iris[1] - y_min) / eye_height)

    outline = np.array(
        [point(landmarks, i, width, height) for i in eye["outline"]],
        dtype=np.int32,
    )
    ring = np.array(
        [point(landmarks, i, width, height) for i in eye["ring"]],
        dtype=np.int32,
    )

    # ROI lay tu anh goc truoc khi ve landmark, de nhin mat ro hon.
    roi = None
    if make_roi:
        all_pts = np.vstack((outline, ring))
        margin_x = 10
        margin_y = 12
        x1 = max(0, int(all_pts[:, 0].min()) - margin_x)
        x2 = min(width, int(all_pts[:, 0].max()) + margin_x)
        y1 = max(0, int(all_pts[:, 1].min()) - margin_y)
        y2 = min(height, int(all_pts[:, 1].max()) + margin_y)
        if x2 > x1 and y2 > y1:
            roi = cv2.resize(frame[y1:y2, x1:x2].copy(), (300, 110))

    if draw:
        cv2.polylines(frame, [outline], True, color, 1)
        cv2.polylines(frame, [ring], True, color, 2)
        cv2.circle(frame, tuple(np.rint(iris).astype(int)), 4, (0, 255, 255), -1)

    return (ratio_x, ratio_y), roi


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Khong tim thay model: {MODEL_PATH}\n"
            "Hay dat face_landmarker.task cung thu muc voi eye_tracking.py"
        )

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cam = Picamera2()
    config = cam.create_preview_configuration(
        main={"size": (WIDTH, HEIGHT), "format": "RGB888"},
        buffer_count=3,
    )
    cam.configure(config)

    filter_x = EMAFilter(alpha=0.35)
    filter_y = EMAFilter(alpha=0.35)
    show_roi = False
    show_landmarks = True
    fps = 0.0
    count = 0
    fps_start = time.monotonic()
    video_start = time.monotonic()
    lost_frames = 0

    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            cam.start()
            time.sleep(1.0)
            print("Eye Tracking started - Q: Quit, R: ROI, L: Landmarks")

            while True:
                # Trong cau hinh da test tren Pi, frame OpenCV la BGR.
                frame = cam.capture_array()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb),
                )
                timestamp_ms = int((time.monotonic() - video_start) * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                right_roi = None
                left_roi = None
                if result.face_landmarks and len(result.face_landmarks[0]) >= 478:
                    landmarks = result.face_landmarks[0]
                    right_data, right_roi = process_eye(
                        frame, landmarks, RIGHT_EYE, (0, 255, 0),
                        draw=show_landmarks, make_roi=show_roi,
                    )
                    left_data, left_roi = process_eye(
                        frame, landmarks, LEFT_EYE, (255, 0, 0),
                        draw=show_landmarks, make_roi=show_roi,
                    )

                    if right_data is not None and left_data is not None:
                        lost_frames = 0
                        rx, ry = right_data
                        lx, ly = left_data
                        gaze_x = filter_x.update((rx + lx) / 2.0)
                        gaze_y = filter_y.update((ry + ly) / 2.0)
                        cv2.putText(frame, f"RIGHT X:{rx:.2f} Y:{ry:.2f}",
                                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0, 255, 0), 2)
                        cv2.putText(frame, f"LEFT  X:{lx:.2f} Y:{ly:.2f}",
                                    (10, 94), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (255, 0, 0), 2)
                        cv2.putText(frame, f"SMOOTH X:{gaze_x:.3f} Y:{gaze_y:.3f}",
                                    (10, 123), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0, 255, 255), 2)
                    else:
                        lost_frames += 1
                else:
                    lost_frames += 1
                    cv2.putText(frame, "NO FACE / IRIS", (10, 65),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                if lost_frames >= 5:
                    filter_x.reset()
                    filter_y.reset()

                count += 1
                now = time.monotonic()
                elapsed = now - fps_start
                if elapsed >= 1.0:
                    fps = count / elapsed
                    fps_start = now
                    count = 0
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                if show_roi:
                    strip = np.zeros((145, WIDTH, 3), dtype=np.uint8)
                    if right_roi is not None:
                        strip[25:135, 10:310] = right_roi
                    if left_roi is not None:
                        strip[25:135, 330:630] = left_roi
                    cv2.putText(strip, "RIGHT EYE", (10, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    cv2.putText(strip, "LEFT EYE", (330, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                    display = np.vstack((frame, strip))
                else:
                    display = frame

                cv2.imshow("Eye Tracking - Optimized", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    show_roi = not show_roi
                if key == ord("l"):
                    show_landmarks = not show_landmarks
    finally:
        cam.stop()
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
