from picamera2 import Picamera2
import cv2
import time


# ==========================================
# CẤU HÌNH
# ==========================================

WIDTH = 640
HEIGHT = 480

# Ngưỡng ánh sáng
IR_ON_THRESHOLD = 40
IR_OFF_THRESHOLD = 60


# ==========================================
# KHỞI TẠO CAMERA
# ==========================================

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={
        "size": (WIDTH, HEIGHT),
        "format": "RGB888"
    }
)

picam2.configure(config)
picam2.start()

time.sleep(2)


# ==========================================
# TRẠNG THÁI IR
# ==========================================

ir_enabled = False


# ==========================================
# FPS
# ==========================================

prev_time = time.time()


# ==========================================
# VÒNG LẶP
# ==========================================

while True:

    # --------------------------------------
    # Đọc camera
    # --------------------------------------

    frame = picam2.capture_array()

    # RGB -> BGR
    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_RGB2BGR
    )


    # --------------------------------------
    # Tính độ sáng
    # --------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    brightness = gray.mean()


    # --------------------------------------
    # Điều khiển trạng thái IR
    # --------------------------------------

    if not ir_enabled and brightness < IR_ON_THRESHOLD:

        ir_enabled = True

    elif ir_enabled and brightness > IR_OFF_THRESHOLD:

        ir_enabled = False


    # --------------------------------------
    # FPS
    # --------------------------------------

    current_time = time.time()

    delta_time = current_time - prev_time

    if delta_time > 0:
        fps = 1.0 / delta_time
    else:
        fps = 0.0

    prev_time = current_time


    # --------------------------------------
    # Hiển thị thông tin
    # --------------------------------------

    if ir_enabled:
        ir_text = "IR: ON"
    else:
        ir_text = "IR: OFF"


    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Brightness: {brightness:.1f}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        ir_text,
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )


    # --------------------------------------
    # Hiển thị
    # --------------------------------------

    cv2.imshow(
        "Eye Tracking Camera",
        frame
    )


    # --------------------------------------
    # ESC
    # --------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break


# ==========================================
# GIẢI PHÓNG
# ==========================================

picam2.stop()

cv2.destroyAllWindows()
