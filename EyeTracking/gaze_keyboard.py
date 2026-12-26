#!/usr/bin/env python3
"""Stage 6.2: Full Vietnamese QWERTY gaze keyboard for Raspberry Pi 5 / OV5647.
No internet or external motor control. Bluetooth speech only.
"""
from __future__ import annotations

import csv
import json
import io
import math
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from picamera2 import Picamera2
from PIL import Image, ImageDraw, ImageFont
import unicodedata

ROOT = Path(__file__).resolve().parent
TASK_MODEL = ROOT / "face_landmarker.task"
CAL_CANDIDATES = (ROOT / "gaze_calibration_best.json", ROOT / "gaze_calibration_v31.json")
EVENTS_PATH = ROOT / "gaze_qwerty_complete_events.csv"
SUMMARY_PATH = ROOT / "gaze_qwerty_complete_summary.json"
WINDOW = "Stage 6.2 - Vietnamese QWERTY"
CAM_W, CAM_H = 640, 480
EMA_ALPHA = 0.22            # smaller -> smoother but slower response
DWELL_SECONDS = 2.2         # hold gaze in safe region to activate
COOLDOWN_SECONDS = 0.75      # delay after each activation
LOST_GRACE_SECONDS = 0.22   # brief landmark dropouts do not reset hold
PREVIEW_SIZE = (192, 144)

def load_calibration(screen):
    """Only accepts the exact feature/model format of Stage 5 V3.1."""
    for path in CAL_CANDIDATES:
        if not path.is_file():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("version") != 31:
            raise RuntimeError(f"Unsupported calibration version in {path.name}; expected 31")
        if obj.get("screen") != list(screen):
            raise RuntimeError(
                f"Calibration {path.name} screen={obj.get('screen')} but desktop={screen}. "
                "Restore the original Pi Connect desktop resolution or recalibrate."
            )
        if obj.get("feature_names") != ["eye_x", "eye_y", "head_nose_x", "head_nose_y", "head_roll_rad"]:
            raise RuntimeError(f"Wrong feature definitions in {path.name}")
        models = obj.get("models", {})
        # Eyes only has same validation score as eyes_head in the user's run.
        model = models.get("eyes") or obj.get("selected_model")
        if not isinstance(model, dict) or model.get("mode") not in ("eyes", "eyes_head"):
            raise RuntimeError(f"Missing supported fitted model in {path.name}")
        return model, path
    raise FileNotFoundError(
        "Cannot find gaze_calibration_best.json or gaze_calibration_v31.json. "
        "Calibrate with Stage 5 V3.1, then copy its calibration into this directory."
    )


def screen_size():
    """Return known calibrated screen geometry, not Tk's clipped virtual geometry.

    If Wayland's output is known and disagrees, refuse to use stale calibration.
    """
    import re
    expected = None
    for path in CAL_CANDIDATES:
        if path.exists():
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
                if obj.get("version") == 31:
                    expected = tuple(int(v) for v in obj["screen"])
                    break
            except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError):
                pass
    if not expected:
        raise RuntimeError("No valid V3.1 screen size in calibration JSON")
    try:
        p = subprocess.run(["wlr-randr"], capture_output=True, text=True, timeout=3)
        if p.returncode == 0:
            current = []
            for line in p.stdout.splitlines():
                if "current" in line.lower():
                    m = re.search(r"(\d+)\s*x\s*(\d+)", line)
                    if m:
                        current.append((int(m.group(1)), int(m.group(2))))
            if current and expected not in current:
                raise RuntimeError(f"Wayland active mode {current} does not match calibration {expected}. Set Pi Connect to {expected} first.")
    except FileNotFoundError:
        print("INFO: wlr-randr absent; using saved V3.1 calibration geometry:", expected)
    except subprocess.TimeoutExpired:
        print("INFO: wlr-randr timed out; using saved V3.1 calibration geometry:", expected)
    if expected[0] < 1000 or expected[1] < 650:
        raise RuntimeError(f"Calibration screen {expected} too small for QWERTY")
    print("UI resolution from V3.1 calibration:", expected,
          "(Tk may report clipped 1366x537; fullscreen Qt window will use saved geometry)")
    return expected


def xy(lm, index):
    p = lm[index]
    return np.array([p.x, p.y], dtype=np.float64)


def eye_feature(lm, corner_a, corner_b, iris_index, upper, lower):
    a, b, iris, up, down = (xy(lm, i) for i in (corner_a, corner_b, iris_index, upper, lower))
    if not np.isfinite(np.r_[a, b, iris, up, down]).all():
        return None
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
    opening = abs(float(np.dot(down-up, ey))) / width
    if not .065 <= opening <= .65:
        return None
    offset = (iris - (a + b)/2.0) / width
    rx, ry = float(np.dot(offset, ex)), float(np.dot(offset, ey))
    if abs(rx) > .8 or abs(ry) > .65:
        return None
    return np.array([rx, ry], dtype=np.float64)


def extract_features(result):
    if not result.face_landmarks or len(result.face_landmarks[0]) < 478:
        return None
    lm = result.face_landmarks[0]
    right = eye_feature(lm, 33, 133, 468, 159, 145)
    left = eye_feature(lm, 362, 263, 473, 386, 374)
    if right is None or left is None:
        return None
    outer1, outer2, nose = xy(lm, 33), xy(lm, 263), xy(lm, 1)
    span = float(np.linalg.norm(outer2-outer1))
    if span < .08:
        return None
    mid = (outer1+outer2)/2.0
    nose_offset = (nose-mid)/span
    roll = float(np.arctan2(outer2[1]-outer1[1], outer2[0]-outer1[0]))
    feat = np.r_[(right+left)/2.0, nose_offset, roll]
    return feat if np.isfinite(feat).all() else None


def predict(feature, model):
    idx = (0, 1) if model["mode"] == "eyes" else (0, 1, 2, 3, 4)
    x = np.asarray(feature, dtype=float)[list(idx)]
    mean = np.asarray(model["mean"], dtype=float)
    std = np.asarray(model["std"], dtype=float)
    coef = np.asarray(model["coefficients"], dtype=float)
    if coef.shape != (1+len(idx), 2) or mean.shape != x.shape or std.shape != x.shape:
        raise RuntimeError("Malformed coefficients in calibration JSON")
    if np.any(std <= 0):
        raise RuntimeError("Invalid calibration scale")
    return np.r_[1.0, (x-mean)/std] @ coef


def current_bluetooth_sink():
    """Get Bluetooth default sink. Return None rather than using HDMI by accident."""
    try:
        p = subprocess.run(["pactl", "get-default-sink"], capture_output=True,
                           text=True, timeout=3, check=True)
        sink = p.stdout.strip()
        if sink.startswith(("bluez_output.", "bluez_sink.")):
            return sink
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def tone_wav(freq=880.0, duration=0.12, level=0.20):
    sr = 22050
    data = bytearray()
    n = int(sr * duration)
    edge = max(1, int(sr * .012))
    for i in range(n):
        fade = min(1.0, i/edge, (n-1-i)/edge)
        v = int(32767*level*max(0., fade)*math.sin(2*math.pi*freq*i/sr))
        data.extend(struct.pack("<h", v))
    b = io.BytesIO()
    with wave.open(b, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(data)
    return b.getvalue()


class BluetoothAudio:
    """Single background worker, sequential sound effects and Vietnamese speech."""
    def __init__(self):
        self.enabled = bool(shutil.which("espeak-ng") and shutil.which("paplay")
                            and shutil.which("pactl"))
        self.queue = queue.Queue(maxsize=8)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def _play(self, wav_bytes, sink):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
            temp.write(wav_bytes)
            filename = temp.name
        try:
            # Explicitly set device so audio is never rerouted to HDMI/laptop.
            subprocess.run(["paplay", "--device="+sink, filename],
                           check=True, timeout=25,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        finally:
            Path(filename).unlink(missing_ok=True)

    def enqueue(self, sentence, beep=True):
        if not self.enabled:
            print("AUDIO: install espeak-ng pulseaudio-utils; no sound queued")
            return False
        if not current_bluetooth_sink():
            print("AUDIO: Bluetooth speaker is not default; sound skipped")
            return False
        try:
            self.queue.put_nowait((sentence, beep))
            return True
        except queue.Full:
            print("AUDIO: output busy, message skipped")
            return False

    def _work(self):
        while True:
            sentence, beep = self.queue.get()
            try:
                sink = current_bluetooth_sink()
                if not sink:
                    print("AUDIO: lost Bluetooth connection; sound skipped")
                    continue
                if beep:
                    self._play(tone_wav(), sink)
                if sentence:
                    result = subprocess.run(["espeak-ng", "-v", "vi", "-s", "140",
                                             "--stdout", sentence],
                                            check=True, timeout=20,
                                            stdout=subprocess.PIPE,
                                            stderr=subprocess.PIPE)
                    if result.stdout:
                        self._play(result.stdout, sink)
            except (OSError, subprocess.SubprocessError) as e:
                print("AUDIO ERROR:", e)
            finally:
                self.queue.task_done()





FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
]

# Physical QWERTY positions, 3 rows + two rows of commands.
# Each item: label, action, value, relative column-start, column-width.
ROWS = [
    [(ch, "LETTER", ch.lower(), i, 1) for i, ch in enumerate("QWERTYUIOP")],
    [(ch, "LETTER", ch.lower(), i+.5, 1) for i, ch in enumerate("ASDFGHJKL")],
    [(ch, "LETTER", ch.lower(), i+1, 1) for i, ch in enumerate("ZXCVBNM")],
    [
        ("CÁCH", "SPACE", " ", 0, 4),
        ("XÓA", "BACKSPACE", "", 4, 2),
        ("ĐỌC", "SPEAK", "", 6, 2),
        ("XÓA HẾT", "CLEAR", "", 8, 2),
    ],
    [
        ("Ă", "SHAPE", "ă", 0, 1),
        ("Â", "SHAPE", "â", 1, 1),
        ("Ê", "SHAPE", "ê", 2, 1),
        ("Ô", "SHAPE", "ô", 3, 1),
        ("Ơ", "SHAPE", "ơ", 4, 1),
        ("Ư", "SHAPE", "ư", 5, 1),
        ("Đ", "D_STROKE", "", 6, 1),
        ("DẤU", "PAGE", "TONES", 7, 2),
        ("?", "PUNCT", "?", 9, 1),
    ],
]
TONE_ROWS = [
    [
        ("SẮC", "TONE", "\\u0301", 0, 2),
        ("HUYỀN", "TONE", "\\u0300", 2, 2),
        ("HỎI", "TONE", "\\u0309", 4, 2),
        ("NGÃ", "TONE", "\\u0303", 6, 2),
        ("NẶNG", "TONE", "\\u0323", 8, 2),
    ],
    [
        ("BỎ DẤU", "TONE", "", 0, 2),
        ("DẤU .", "PUNCT", ".", 2, 2),
        ("DẤU ,", "PUNCT", ",", 4, 2),
        ("!", "PUNCT", "!", 6, 2),
        ("QWERTY", "PAGE", "HOME", 8, 2),
    ],
]
# Unicode escapes in TONE_ROWS need to become actual combining marks.
for row in TONE_ROWS:
    for i, item in enumerate(row):
        if item[1] == "TONE" and item[2]:
            row[i] = (item[0], item[1], chr(int(item[2][-4:], 16)), item[3], item[4])


def font(size):
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise RuntimeError("Install fonts-dejavu-core for Vietnamese characters")


def keyboard_geometry(w, h):
    margin = max(20, int(w * 0.024))
    colw = (w - 2 * margin) / 10.0
    top = max(205, round(h * 0.27))
    bottom = h-43
    row_gap = 11
    rowh = (bottom-top-4*row_gap)/5.0
    def convert(rows, start_row=0):
        out=[]
        for r, items in enumerate(rows):
            for label, action, value, start, width in items:
                x1 = round(margin + colw*start + 4)
                x2 = round(margin + colw*(start+width) - 4)
                y1 = round(top + (r+start_row)*(rowh+row_gap))
                y2 = round(y1+rowh)
                out.append(dict(label=label, action=action, value=value, rect=(x1,y1,x2,y2)))
        return out
    home=convert(ROWS)
    # The tone page uses ONLY TWO enlarged rows in keyboard midsection.
    tones=[]
    for ri,row in enumerate(TONE_ROWS):
        for label, action, value, start, width in row:
            x1=round(margin+colw*start+4);x2=round(margin+colw*(start+width)-4)
            y1=round(top+ri*(rowh*2.35+row_gap)); y2=round(y1+rowh*2.25)
            tones.append(dict(label=label,action=action,value=value,rect=(x1,y1,x2,y2)))
    return {"HOME":home,"TONES":tones}


def hit_index(point, buttons):
    if point is None:
        return None
    x,y=point
    for i,b in enumerate(buttons):
        x1,y1,x2,y2=b['rect']
        # avoid edge activation; eye tracking validation ~58px mean
        edge=min(9,max(4,(x2-x1)*.045))
        if x1+edge <= x <= x2-edge and y1+8 <= y <= y2-8:
            return i
    return None


def draw_button(draw, b):
    rect=b['rect'];x1,y1,x2,y2=rect
    action=b['action']
    fill=(55,80,115)
    if action in ('SPACE','SPEAK'): fill=(35,116,110)
    if action in ('CLEAR','BACKSPACE'):fill=(125,67,73)
    if action in ('SHAPE','TONE','D_STROKE'):fill=(88,70,125)
    draw.rounded_rectangle(rect,radius=10,fill=fill,outline=(111,150,184),width=2)
    label=b['label']
    size= min(32, max(17,int((x2-x1)/max(2.7,len(label)*.73))))
    f=font(size)
    box=draw.textbbox((0,0),label,font=f)
    tw,th=box[2]-box[0],box[3]-box[1]
    draw.text(((x1+x2-tw)/2,(y1+y2-th)/2-box[1]),label,font=f,fill=(255,255,255))


def make_background(w,h,buttons,page):
    im=Image.new('RGB',(w,h),(22,31,46))
    dr=ImageDraw.Draw(im)
    dr.text((30,12),"EYE TRACKING — BÀN PHÍM QWERTY TIẾNG VIỆT",font=font(25),fill=(245,247,253))
    dr.text((30,51),"Nhìn giữ 2 giây để chọn  |  B: thử loa  |  H: bàn phím  |  Q: thoát",font=font(16),fill=(177,206,221))
    dr.rounded_rectangle((25,80,w-25,max(174,int(h*.245))),radius=12,fill=(238,246,250))
    if page=='TONES':
        dr.text((35,h-36),"Chọn một dấu thanh rồi quay lại bàn phím QWERTY",font=font(16),fill=(207,219,233))
    else:
        dr.text((35,h-36),"Chấm xanh là điểm nhìn  •  Thanh xanh là thời gian chọn",font=font(16),fill=(207,219,233))
    for b in buttons:draw_button(dr,b)
    return np.asarray(im)[:,:,::-1].copy()


def render(background,w,h,typed,buttons,point,hover,hold,feedback,bt_on):
    out=background.copy()
    if hover is not None:
        x1,y1,x2,y2=buttons[hover]['rect']
        cv2.rectangle(out,(x1-2,y1-2),(x2+2,y2+2),(88,245,170),3)
        width=int((x2-x1-16)*min(1.,hold/DWELL_SECONDS))
        if width>0:
            cv2.rectangle(out,(x1+8,y2-15),(x1+8+width,y2-6),(77,225,128),-1)
    panel=Image.fromarray(cv2.cvtColor(out[80:max(174,int(h*.245)),25:w-25],cv2.COLOR_BGR2RGB))
    d=ImageDraw.Draw(panel)
    f=font(29)
    text=typed[-280:] if typed else "(Chưa nhập nội dung)"
    lines=[]
    for line in text.splitlines() or ['']:
        cur=''
        for ch in line:
            if f.getlength(cur+ch)>w-100 and cur:
                lines.append(cur);cur=ch
            else:cur+=ch
        lines.append(cur)
    for i,line in enumerate(lines[-2:]):
        d.text((14,7+37*i),line,font=f,fill=(27,39,57))
    out[80:max(174,int(h*.245)),25:w-25]=cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR)
    if point is not None:
        cv2.circle(out,(int(point[0]),int(point[1])),15,(0,244,224),3,cv2.LINE_AA)
        cv2.circle(out,(int(point[0]),int(point[1])),3,(0,244,224),-1,cv2.LINE_AA)
    if feedback:
        cv2.putText(out,feedback[:45],(w-525,50),cv2.FONT_HERSHEY_SIMPLEX,.48,(125,255,179),1,cv2.LINE_AA)
    cv2.putText(out,"BT:"+("ON" if bt_on else "OFF"),(w-110,50),cv2.FONT_HERSHEY_SIMPLEX,.5,(150,240,174),1)
    return out


def last_word_indices(s):
    end=len(s);start=end
    while start>0 and s[start-1].isalpha():start-=1
    return start,end


def modify_last_vowel(text,shape=None,tone=None):
    start,end=last_word_indices(text)
    if start==end:return text,False
    word=list(text[start:end]);lookup={"ă":"a","â":"a","ê":"e","ô":"o","ơ":"o","ư":"u"}
    for i in range(len(word)-1,-1,-1):
        nfd=unicodedata.normalize('NFD',word[i]); base=nfd[0].lower()
        if base not in 'aeiouy':continue
        other=''.join(c for c in nfd[1:] if c not in '\u0300\u0301\u0303\u0309\u0323')
        oldtone=''.join(c for c in nfd[1:] if c in '\u0300\u0301\u0303\u0309\u0323')
        if shape is not None:
            if base != lookup[shape]:continue
            newshape=shape.upper() if word[i].isupper() else shape
            word[i]=unicodedata.normalize('NFC',unicodedata.normalize('NFD',newshape)+oldtone)
        else:
            word[i]=unicodedata.normalize('NFC',nfd[0]+other+(tone or ''))
        return text[:start]+''.join(word)+text[end:],True
    return text,False


def handle_button(b,page,text):
    action=b['action'];value=b['value'];message='';speech=None
    if action=='PAGE':page=value
    elif action=='LETTER':text+=value
    elif action=='SPACE':text+=' '
    elif action=='PUNCT':text+=value
    elif action=='BACKSPACE':text=text[:-1]
    elif action=='CLEAR':text='';message='Đã xóa toàn bộ'
    elif action=='SPEAK':
        speech=text.strip()
        if not speech: message='Chưa có câu để đọc'
    elif action=='SHAPE':
        # Vietnamese letter keys insert characters directly, like a real QWERTY keyboard.
        text += value
    elif action=='D_STROKE':
        text += 'đ'
    elif action=='TONE':
        text,ok=modify_last_vowel(text,tone=value)
        if not ok:message='Không tìm thấy nguyên âm'
        page='HOME'
    return page,text,speech,message


def main():
    if not TASK_MODEL.exists():raise FileNotFoundError(str(TASK_MODEL))
    w,h=screen_size()
    model,calibration=load_calibration((w,h))
    print('Desktop:',w,h,'| Calibration:',calibration.name,'| Model:',model['mode'])
    print('Keys: Q/Esc quit | H QWERTY | B test BT | T speech | F fullscreen | R reset')
    layouts=keyboard_geometry(w,h)
    backgrounds={k:make_background(w,h,v,k) for k,v in layouts.items()}
    audio=BluetoothAudio()
    sound_on=audio.enabled and bool(current_bluetooth_sink())
    if not sound_on:print('Bluetooth audio not ready. Check pactl get-default-sink.')
    opts=vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(TASK_MODEL)),
        running_mode=vision.RunningMode.VIDEO,num_faces=1,
        min_face_detection_confidence=.5,min_face_presence_confidence=.5,min_tracking_confidence=.5)
    camera=Picamera2()
    camera.configure(camera.create_preview_configuration(main={'size':(CAM_W,CAM_H),'format':'RGB888'},buffer_count=3))
    cv2.setNumThreads(2)
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW,w,h)
    cv2.moveWindow(WINDOW,0,0)
    cv2.imshow(WINDOW,np.zeros((h,w,3),dtype=np.uint8))
    cv2.waitKey(100)
    cv2.setWindowProperty(WINDOW,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)
    is_fullscreen=True
    page='HOME'; typed=''; smoothed=None; last_valid=0.; hover=None; hover_since=None
    armed=True; pause_until=0.; last_selected_idx=None
    total=valid=0; events=[]; started=datetime.now().isoformat(timespec='seconds')
    t0=time.monotonic();last_stamp=-1;feedback='';feedback_until=0.
    with EVENTS_PATH.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['timestamp','page','key','action','text_length','gaze_x','gaze_y'])
        writer.writeheader()
        try:
            with vision.FaceLandmarker.create_from_options(opts) as tracker:
                camera.start();time.sleep(.5)
                while True:
                    frame=camera.capture_array()
                    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                    stamp=max(last_stamp+1,int((time.monotonic()-t0)*1000))
                    last_stamp=stamp
                    result=tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                  data=np.ascontiguousarray(rgb)),stamp)
                    feat=extract_features(result)
                    now=time.monotonic();total+=1
                    if feat is not None:
                        valid+=1;last_valid=now
                        smoothed=feat if smoothed is None else EMA_ALPHA*feat+(1-EMA_ALPHA)*smoothed
                    elif now-last_valid>LOST_GRACE_SECONDS:
                        smoothed=None;hover=None;hover_since=None
                    point=None
                    if smoothed is not None and now-last_valid<=LOST_GRACE_SECONDS:
                        gaze=predict(smoothed,model)
                        if np.isfinite(gaze).all() and -.15<=gaze[0]<=1.15 and -.15<=gaze[1]<=1.15:
                            point=(float(np.clip(gaze[0],0,1)*(w-1)),
                                   float(np.clip(gaze[1],0,1)*(h-1)))
                    buttons=layouts[page]
                    idx=hit_index(point,buttons)
                    # Require gaze to leave selected key after any selection.
                    if not armed and idx != last_selected_idx and now >= pause_until:
                        armed=True
                    if idx is None or not armed or now<pause_until or feat is None:
                        hover=None;hover_since=None
                    elif idx!=hover:
                        hover=idx;hover_since=now
                    elif hover_since is not None and now-hover_since>=DWELL_SECONDS:
                        b=buttons[hover]
                        oldpage=page
                        page,typed,spoken,feedback=handle_button(b,page,typed)
                        feedback_until=now+1.5
                        if sound_on:
                            audio.enqueue(spoken or '',beep=True)
                        event=dict(timestamp=datetime.now().isoformat(timespec='milliseconds'),
                                   page=oldpage,key=b['label'],action=b['action'],text_length=len(typed),
                                   gaze_x=round(point[0],1),gaze_y=round(point[1],1))
                        writer.writerow(event);f.flush();events.append(event)
                        print('KEY:',b['label'],'TEXT:',typed[-80:])
                        last_selected_idx=hover;armed=False;pause_until=now+COOLDOWN_SECONDS
                        hover=None;hover_since=None
                    held=max(0.,now-hover_since) if hover is not None and hover_since else 0.
                    screen=render(backgrounds[page],w,h,typed,layouts[page],point,
                                  hover,held,feedback if now<feedback_until else '',sound_on)
                    cv2.imshow(WINDOW,screen)
                    key=cv2.waitKey(1)&0xff
                    if key in (ord('q'),27):break
                    elif key==ord('h'):
                        page='HOME';armed=True;hover=None;hover_since=None
                    elif key==ord('b'):
                        audio.enqueue('Bàn phím QWERTY đã sẵn sàng',beep=True)
                    elif key==ord('t'):
                        sound_on=not sound_on and audio.enabled and bool(current_bluetooth_sink())
                    elif key==ord('r'):
                        smoothed=None;hover=None;hover_since=None;armed=True
                    elif key==ord('f'):
                        is_fullscreen=not is_fullscreen
                        cv2.setWindowProperty(WINDOW,cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL)
                        if not is_fullscreen:cv2.resizeWindow(WINDOW,min(w,1100),min(h,700))
        finally:
            try:camera.stop()
            finally:camera.close();cv2.destroyAllWindows()
            summary={'started_at':started,'ended_at':datetime.now().isoformat(timespec='seconds'),
                'screen':[w,h],'calibration':calibration.name,'model':model['mode'],
                'total_frames':total,'valid_frames':valid,'selections':len(events),
                'text':typed,'note':'Test keyboard accuracy with labeled targets; event count alone is not accuracy.'}
            SUMMARY_PATH.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
            print('Saved:',EVENTS_PATH,'and',SUMMARY_PATH)
            print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
