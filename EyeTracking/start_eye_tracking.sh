#!/bin/bash

cd /home/lenguyen/EyeTracking || exit 1

# Cấu hình MQTT
export EYE_MQTT_HOST="192.168.1.238"
export EYE_MQTT_PORT="1883"
export EYE_MQTT_LAMP_TOPIC="eyetracking/lamp/set"
export EYE_MQTT_FAN_TOPIC="eyetracking/fan/set"

echo "===== Eye Tracking startup $(date) ====="
echo "MQTT HOST=$EYE_MQTT_HOST"

# Chạy bằng môi trường Python đã cài thư viện
exec /home/lenguyen/EyeTracking/venv/bin/python \
    /home/lenguyen/EyeTracking/Eye_Tracking.py
