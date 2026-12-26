#!/usr/bin/env bash
# Chay tren Raspberry Pi 5 (Raspberry Pi OS 64-bit), trong venv EyeTracking.
set -euo pipefail
cd "${HOME}/EyeTracking"
if [[ ! -f venv/bin/activate ]]; then
  echo 'Khong tim thay ~/EyeTracking/venv. Hay tao/kich hoat venv cua du an truoc.' >&2
  exit 1
fi
source venv/bin/activate
python -m pip install --upgrade 'piper-tts'
command -v piper >/dev/null || { echo 'Piper command khong co trong venv' >&2; exit 1; }
command -v paplay >/dev/null || { echo 'Can paplay: sudo apt install pulseaudio-utils' >&2; exit 1; }
command -v pactl >/dev/null || { echo 'Can pactl: sudo apt install pulseaudio-utils' >&2; exit 1; }
mkdir -p voices
BASE='https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/vi/vi_VN/vais1000/medium'
VOICE='vi_VN-vais1000-medium.onnx'
if [[ ! -s "voices/$VOICE" ]]; then
  curl --fail --location --retry 3 --progress-bar "${BASE}/${VOICE}" -o "voices/${VOICE}.part"
  mv "voices/${VOICE}.part" "voices/$VOICE"
fi
if [[ ! -s "voices/${VOICE}.json" ]]; then
  curl --fail --location --retry 3 --progress-bar "${BASE}/${VOICE}.json" -o "voices/${VOICE}.json.part"
  mv "voices/${VOICE}.json.part" "voices/${VOICE}.json"
fi
python - <<'PY'
import json
from pathlib import Path
p=Path('voices/vi_VN-vais1000-medium.onnx')
c=Path(str(p)+'.json')
assert p.stat().st_size > 1_000_000, 'Model ONNX nho bat thuong'
d=json.loads(c.read_text(encoding='utf-8'))
assert d.get('audio',{}).get('sample_rate'), 'Thieu sample_rate'
print('OK:', p, 'size:',p.stat().st_size,'sample rate:',d['audio']['sample_rate'])
PY
printf 'Xin chào. Tôi muốn uống nước.\n' | piper --model "voices/$VOICE" --length_scale 1.12 --noise_scale 0.55 --noise_w 0.65 --output_file /tmp/eyetracking_piper_test.wav
echo 'Da tao /tmp/eyetracking_piper_test.wav'
echo 'Thu qua loa Bluetooth (dam bao Bluetooth la sink mac dinh):'
echo '  paplay --device="$(pactl get-default-sink)" /tmp/eyetracking_piper_test.wav'
