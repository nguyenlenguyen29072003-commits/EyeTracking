#!/usr/bin/env python3
"""Eye Tracking Stage 5 v3.1 — Raspberry Pi 5, OV5647, MediaPipe Tasks.

Features:
- Eye-aligned iris coordinates (both eyes), with blink/invalid landmark filtering.
- Stable image-space head position and roll proxies (not degrees).
- Nine-point fullscreen calibration and independent five-point validation.
- Compare eyes-only and eyes+head linear Ridge models using LOOCV.
- Never reuses stage 5 v1/v2 calibration or overwrites their JSON files.

Keys: C calibrate, V validate, F fullscreen, R reset smoothing, Q/Esc quit.
Requirements: picamera2, cv2, mediapipe Tasks, numpy, tkinter, face_landmarker.task.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "face_landmarker.task"
CAL_PATH = ROOT / "gaze_calibration_v31.json"
VAL_PATH = ROOT / "gaze_validation_v31.json"
WINDOW = "EyeTracking Stage 5 v3.1"
CAM_W, CAM_H = 640, 480
SETTLE_SECONDS = 1.5
COLLECT_SECONDS = 3.0
MIN_SAMPLES = 12
MAX_RETRIES = 3
EMA_ALPHA = 0.30

CAL_POINTS = [
    ("CENTER", .50, .50), ("TOP LEFT", .12, .14),
    ("TOP", .50, .14), ("TOP RIGHT", .88, .14),
    ("RIGHT", .88, .50), ("BOTTOM RIGHT", .88, .86),
    ("BOTTOM", .50, .86), ("BOTTOM LEFT", .12, .86),
    ("LEFT", .12, .50),
]
TEST_POINTS = [
    ("TEST CENTER", .50, .50), ("TEST TL", .28, .30),
    ("TEST TR", .72, .30), ("TEST BR", .72, .70),
    ("TEST BL", .28, .70),
]
FEATURE_NAMES = ["eye_x", "eye_y", "head_nose_x", "head_nose_y", "head_roll_rad"]


def get_screen_size():
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.update_idletasks()
    size = (int(root.winfo_screenwidth()), int(root.winfo_screenheight()))
    root.destroy()
    if size[0] < 640 or size[1] < 480:
        raise RuntimeError(f"Pi Connect desktop too small: {size}. Fullscreen first.")
    return size


def landmark_xy(landmarks, idx):
    lm = landmarks[idx]
    return np.array([lm.x, lm.y], dtype=np.float64)


def eye_features(landmarks, corner_a, corner_b, iris_index, upper, lower):
    a = landmark_xy(landmarks, corner_a)
    b = landmark_xy(landmarks, corner_b)
    iris = landmark_xy(landmarks, iris_index)
    upper_p = landmark_xy(landmarks, upper)
    lower_p = landmark_xy(landmarks, lower)
    if not np.isfinite(np.r_[a, b, iris, upper_p, lower_p]).all():
        return None
    # Order eye corners by horizontal IMAGE coordinate, not anatomical side.
    if a[0] > b[0]:
        a, b = b, a
    axis = b - a
    width = float(np.linalg.norm(axis))
    if width < .012:
        return None
    ex = axis / width
    ey = np.array([-ex[1], ex[0]])
    if ey[1] < 0:
        ey = -ey
    opening = abs(float(np.dot(lower_p - upper_p, ey))) / width
    if not .065 <= opening <= .65:
        return None  # closed eye or implausible landmarks
    delta = (iris - (a + b) / 2.0) / width
    rx, ry = float(np.dot(delta, ex)), float(np.dot(delta, ey))
    if abs(rx) > .8 or abs(ry) > .65:
        return None
    return np.array([rx, ry])


# Generic face model; angles are APPROXIMATE, not calibrated 3D head pose.
MODEL_FACE_3D = np.array([
    [0.0, 0.0, 0.0],           # nose tip (1)
    [0.0, -63.6, -12.5],       # chin (152)
    [-43.3, 32.7, -26.0],      # subject's right eye outer corner (33)
    [43.3, 32.7, -26.0],       # subject's left eye outer corner (263)
    [-28.9, -28.9, -24.1],     # mouth left (61)
    [28.9, -28.9, -24.1],      # mouth right (291)
], dtype=np.float64)
POSE_INDICES = (1, 152, 33, 263, 61, 291)


def approximate_head_pose(landmarks, width, height):
    pts = np.array([landmark_xy(landmarks, i) * [width, height]
                    for i in POSE_INDICES], dtype=np.float64)
    if not np.isfinite(pts).all():
        return None
    focal = float(width)  # approximate pinhole camera intrinsics
    intrinsics = np.array([[focal, 0., width / 2.],
                           [0., focal, height / 2.],
                           [0., 0., 1.]], dtype=np.float64)
    try:
        ok, rvec, tvec = cv2.solvePnP(
            MODEL_FACE_3D, pts, intrinsics, np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        projected, _ = cv2.projectPoints(
            MODEL_FACE_3D, rvec, tvec, intrinsics, np.zeros((4, 1)))
        reproj_error = np.linalg.norm(projected.reshape(-1, 2) - pts, axis=1).mean()
        if reproj_error > 20:  # px; reject severe pose inconsistencies
            return None
        rotation, _ = cv2.Rodrigues(rvec)
        angles = np.asarray(cv2.RQDecomp3x3(rotation)[0], dtype=float)
        if not np.isfinite(angles).all() or np.any(np.abs(angles) > 75):
            return None
        # RQDecomp3x3 gives rotations around x, y, z: pitch, yaw, roll.
        pitch, yaw, roll = angles
        return np.array([yaw, pitch, roll], dtype=float)
    except cv2.error:
        return None


def extract_features(result, width, height):
    if not result.face_landmarks:
        return None
    lm = result.face_landmarks[0]
    if len(lm) < 478:
        return None
    right = eye_features(lm, 33, 133, 468, 159, 145)
    left = eye_features(lm, 362, 263, 473, 386, 374)
    if right is None or left is None:
        return None
    # Image-space head proxies: nose relative to eye midpoint and inter-eye span.
    # These are NOT yaw/pitch angles; they remain defined even when solvePnP fails.
    eye_a = landmark_xy(lm, 33)
    eye_b = landmark_xy(lm, 263)
    nose = landmark_xy(lm, 1)
    span = float(np.linalg.norm(eye_b - eye_a))
    if span < .08:
        return None
    face_mid = (eye_a + eye_b) / 2.0
    nose_offset = (nose - face_mid) / span
    roll = float(np.arctan2(eye_b[1] - eye_a[1], eye_b[0] - eye_a[0]))
    pose = np.array([nose_offset[0], nose_offset[1], roll], dtype=float)
    eyes = (right + left) / 2
    feat = np.r_[eyes, pose]
    return feat if np.isfinite(feat).all() else None


def robust_record(samples, point):
    if len(samples) < MIN_SAMPLES:
        return None
    data = np.asarray(samples, dtype=float)
    med = np.median(data, axis=0)
    mad = np.median(np.abs(data - med), axis=0)
    # Separate floors for normalized eyes and approximate head angles.
    floors = np.array([.008, .008, 1.0, 1.0, 1.0])
    threshold = np.maximum(3.5 * 1.4826 * mad, floors)
    mask = np.all(np.abs(data - med) <= threshold, axis=1)
    selected = data[mask]
    if len(selected) < MIN_SAMPLES:
        return None
    return {
        "name": point[0], "target": [point[1], point[2]],
        "feature": np.median(selected, axis=0).tolist(),
        "std": np.std(selected, axis=0).tolist(),
        "n_samples": int(len(selected)),
    }


def model_columns(mode):
    return (0, 1) if mode == "eyes" else (0, 1, 2, 3, 4)


def fit_model(records, mode, regularization=2.0):
    cols = model_columns(mode)
    x = np.array([r["feature"] for r in records], dtype=float)[:, cols]
    y = np.array([r["target"] for r in records], dtype=float)
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), [0.015] * 2 + ([3.0] * 3 if mode != "eyes" else []))
    z = (x - mean) / std
    design = np.column_stack([np.ones(len(z)), z])
    ridge = np.diag([0.0] + [regularization] * len(cols))
    coef = np.linalg.solve(design.T @ design + ridge, design.T @ y)
    return {"mode": mode, "mean": mean.tolist(), "std": std.tolist(),
            "coefficients": coef.tolist(), "ridge": regularization}


def predict(features, model):
    cols = model_columns(model["mode"])
    x = np.asarray(features, dtype=float)[list(cols)]
    mean = np.asarray(model["mean"])
    std = np.asarray(model["std"])
    coeff = np.asarray(model["coefficients"])
    return np.r_[1.0, (x - mean) / std] @ coeff


def errors_px(records, model, screen):
    scale = np.asarray(screen, dtype=float)
    return [float(np.linalg.norm((predict(r["feature"], model)
                                  - np.asarray(r["target"])) * scale)) for r in records]


def loo_score(records, mode, screen):
    e = []
    for i in range(len(records)):
        training = records[:i] + records[i+1:]
        fitted = fit_model(training, mode)
        e.append(errors_px([records[i]], fitted, screen)[0])
    return float(np.mean(e))


def put_text(canvas, text, y, color=(240, 240, 240), scale=.67):
    cv2.putText(canvas, text, (22, int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv2.LINE_AA)


def paint_target(canvas, point, ordinal, total, state, elapsed, count, good):
    h, w = canvas.shape[:2]
    x = int(round(point[1] * (w-1)))
    y = int(round(point[2] * (h-1)))
    cv2.circle(canvas, (x, y), 27, (80, 215, 255), 3, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 8, (80, 215, 255), -1, cv2.LINE_AA)
    put_text(canvas, f"{state} {ordinal}/{total} - {point[0]}", 40, scale=.8)
    stage = "COLLECT" if elapsed >= SETTLE_SECONDS else "SETTLE"
    remain = max(0.0, SETTLE_SECONDS + COLLECT_SECONDS - elapsed)
    put_text(canvas, f"{stage}: {remain:.1f}s  samples={count}/{MIN_SAMPLES} min", 77)
    if not good:
        put_text(canvas, "NO VALID FACE / IRIS - check camera", h-35,
                 (70, 135, 255), .54)
    else:
        put_text(canvas, "Keep eyes on target and head relatively still", h-35,
                 scale=.52)


def read_previous(screen):
    if not CAL_PATH.exists():
        return None, None
    try:
        obj = json.loads(CAL_PATH.read_text(encoding="utf-8"))
        if obj.get("version") != 31 or obj.get("screen") != list(screen):
            print("Previous v3 calibration has different screen or version; recalibrate")
            return None, None
        return obj["selected_model"], obj["models"]
    except (ValueError, KeyError, OSError) as ex:
        print("Could not read existing v3 calibration:", ex)
        return None, None


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", path)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Missing face_landmarker.task next to this Python file")
    screen = get_screen_size()
    sw, sh = screen
    print(f"Desktop: {sw}x{sh}; keep Pi Connect fullscreen and unchanged")
    model, models = read_previous(screen)

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=.5,
        min_face_presence_confidence=.5,
        min_tracking_confidence=.5,
    )
    camera = Picamera2()
    camera.configure(camera.create_preview_configuration(
        main={"size": (CAM_W, CAM_H), "format": "RGB888"}, buffer_count=3))

    cv2.setNumThreads(2)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, sw, sh)
    cv2.moveWindow(WINDOW, 0, 0)
    cv2.imshow(WINDOW, np.zeros((sh, sw, 3), dtype=np.uint8))
    cv2.waitKey(100)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    fullscreen = True

    state, index, samples = "IDLE", 0, []
    calibration_records, validation_records = [], []
    retries = 0
    step_start = time.monotonic()
    smoothed = None
    last_valid = time.monotonic()
    start = time.monotonic()
    last_timestamp = -1
    frame_count, fps_start, fps = 0, time.monotonic(), 0.0
    last_key, last_key_at = -1, 0.0
    print("Keys: C calibrate | V validate | F fullscreen | R reset EMA | Q quit")

    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            camera.start()
            time.sleep(.6)
            while True:
                frame = camera.capture_array()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=np.ascontiguousarray(rgb))
                stamp = max(last_timestamp + 1,
                            int((time.monotonic()-start)*1000))
                last_timestamp = stamp
                result = landmarker.detect_for_video(mp_img, stamp)
                feature = extract_features(result, CAM_W, CAM_H)
                now = time.monotonic()
                if feature is not None:
                    last_valid = now
                    if smoothed is None:
                        smoothed = feature.copy()
                    else:
                        smoothed = EMA_ALPHA*feature + (1-EMA_ALPHA)*smoothed
                elif now - last_valid > .5:
                    smoothed = None

                frame_count += 1
                if now - fps_start >= 1.0:
                    fps = frame_count / (now - fps_start)
                    frame_count = 0
                    fps_start = now

                canvas = np.full((sh, sw, 3), (25, 31, 43), dtype=np.uint8)
                if state in ("CAL", "VAL"):
                    sequence = CAL_POINTS if state == "CAL" else TEST_POINTS
                    target = sequence[index]
                    elapsed = now - step_start
                    collecting = elapsed >= SETTLE_SECONDS
                    paint_target(canvas, target, index+1, len(sequence),
                                 "CALIBRATION" if state == "CAL" else "VALIDATION",
                                 elapsed, len(samples), feature is not None)
                    # Raw per-frame features, not EMA; don't blend adjacent points.
                    if collecting and feature is not None:
                        samples.append(feature.tolist())
                    if elapsed >= SETTLE_SECONDS + COLLECT_SECONDS and len(samples) < MIN_SAMPLES:
                        print(f"Low valid samples at {target[0]}: {len(samples)}/{MIN_SAMPLES}")
                    if elapsed >= SETTLE_SECONDS + COLLECT_SECONDS:
                        rec = robust_record(samples, target)
                        if rec is None:
                            retries += 1
                            print(f"{state} {target[0]} insufficient samples ({len(samples)}); "
                                  f"retry {retries}/{MAX_RETRIES}")
                            if retries >= MAX_RETRIES:
                                print("STOP: not enough valid eye samples. Check camera and restart with C/V.")
                                state = "IDLE"
                            else:
                                step_start = now
                            samples = []
                            smoothed = None
                        else:
                            output = calibration_records if state == "CAL" else validation_records
                            output.append(rec)
                            print(f"{state} {target[0]}: feature={np.round(rec['feature'], 4).tolist()} "
                                  f"n={rec['n_samples']}")
                            index += 1
                            samples = []
                            retries = 0
                            step_start = now
                            smoothed = None
                            if index == len(sequence):
                                if state == "CAL":
                                    models = {mode: fit_model(calibration_records, mode)
                                              for mode in ("eyes", "eyes_head")}
                                    loo = {mode: loo_score(calibration_records, mode, screen)
                                           for mode in models}
                                    selected = min(loo, key=loo.get)
                                    model = models[selected]
                                    train_error = errors_px(calibration_records, model, screen)
                                    payload = {
                                        "version": 31, "screen": list(screen),
                                        "feature_names": FEATURE_NAMES,
                                        "selected_mode": selected,
                                        "selected_model": model, "models": models,
                                        "loo_mean_px": loo,
                                        "train_error_px_mean": float(np.mean(train_error)),
                                        "records": calibration_records,
                                        "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    }
                                    save_json(CAL_PATH, payload)
                                    print("LOOCV (px):", {k: round(v, 1) for k, v in loo.items()})
                                    print(f"TRAIN error: {np.mean(train_error):.1f} px "
                                          f"(optimistic); selected {selected}; press V")
                                else:
                                    comparison = {}
                                    for name, fitted in models.items():
                                        e = errors_px(validation_records, fitted, screen)
                                        comparison[name] = {
                                            "errors_px": e,
                                            "mean_px": float(np.mean(e)),
                                            "max_px": float(np.max(e)),
                                        }
                                    payload = {
                                        "version": 31, "screen": list(screen),
                                        "selected_mode": model["mode"],
                                        "comparison": comparison,
                                        "points": validation_records,
                                        "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    }
                                    save_json(VAL_PATH, payload)
                                    for name, metrics in comparison.items():
                                        print(f"VALIDATION {name}: mean={metrics['mean_px']:.1f} px, "
                                              f"max={metrics['max_px']:.1f} px")
                                state, index = "IDLE", 0
                else:
                    put_text(canvas, "EYE TRACKING - STAGE 5 V3", 46, scale=.9)
                    put_text(canvas, "C: calibrate | V: validate | F: fullscreen | Q: quit", 83, scale=.58)
                    put_text(canvas, f"FPS: {fps:.1f}", 120)
                    if feature is not None:
                        put_text(canvas, f"Eye (X,Y): {feature[0]:+.3f}, {feature[1]:+.3f}", 159)
                        put_text(canvas, f"Head noseX/noseY/roll: "
                                 f"{feature[2]:+.3f}, {feature[3]:+.3f}, {feature[4]:+.3f}", 193, scale=.55)
                    else:
                        put_text(canvas, "Face / iris / pose not valid", 159,
                                 (75, 110, 255))
                    if model is None:
                        put_text(canvas, "NOT CALIBRATED: press C", 245, (80, 180, 255), .8)
                    elif smoothed is not None:
                        gaze = predict(smoothed, model)
                        gx = int(round(np.clip(gaze[0], 0., 1.) * (sw-1)))
                        gy = int(round(np.clip(gaze[1], 0., 1.) * (sh-1)))
                        cv2.circle(canvas, (gx, gy), 20, (80, 220, 100), 3)
                        cv2.circle(canvas, (gx, gy), 5, (80, 220, 100), -1)
                        put_text(canvas, f"Mode: {model['mode']}  Gaze: {gaze[0]:.3f}, {gaze[1]:.3f}", 246)
                    if sw >= 640 and sh >= 480:
                        preview = cv2.resize(frame, (240, 180))
                        canvas[sh-195:sh-15, sw-255:sw-15] = preview

                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                # Avoid unintended duplicated calibrations from repeated key events.
                if key == last_key and now - last_key_at < .65:
                    continue
                if key != 255:
                    last_key, last_key_at = key, now
                if key == ord('f'):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                    if not fullscreen:
                        cv2.resizeWindow(WINDOW, min(sw, 1050), min(sh, 690))
                elif key == ord('r'):
                    smoothed = None
                elif key == ord('c') and state == 'IDLE':
                    state, index, samples, calibration_records = "CAL", 0, [], []
                    retries = 0
                    step_start, smoothed = now, None
                    print("Starting 9-point calibration")
                elif key == ord('v') and state == 'IDLE':
                    if models is None:
                        print("Calibrate first (C).")
                    else:
                        state, index, samples, validation_records = "VAL", 0, [], []
                        retries = 0
                        step_start, smoothed = now, None
                        print("Starting independent 5-point validation")
    finally:
        try:
            camera.stop()
        finally:
            camera.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
