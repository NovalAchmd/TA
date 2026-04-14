# app.py
from ultralytics import YOLO
import numpy as np
import mediapipe as mp
import torch
import io
from gtts import gTTS
import time

import cv2
from flask import Flask, render_template, request, Response, session, redirect, url_for
from flask_socketio import SocketIO
import yt_dlp as youtube_dl

# ===== Device (GPU/CPU) =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {DEVICE}")

# Load YOLO model
model_object_detection = YOLO("bestjarot.pt")
model_object_detection.to(DEVICE)
# (opsional) fusing layer untuk sedikit peningkatan akurasi/kecepatan
try:
    model_object_detection.fuse()
except Exception:
    pass

# ===== Flask =====
app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app, async_mode='threading')
stop_flag = False

# ===== Konstanta ukuran frame yang DIKIRIM ke browser =====
OUT_W, OUT_H = 640, 480


class VideoStreaming(object):
    def __init__(self):
        super(VideoStreaming, self).__init__()
        print("===== Video Streaming =====")
        self._preview = False
        self._flipH = False
        self._detect = False
        self._mediaPipe = False
        self._confidence = 30.0  # persen (0-100)

        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Throttle prediksi YOLO (detik)
        self.last_pred_time = 0.0
        self.pred_delay = 1.0

    # ===== Properties =====
    @property
    def confidence(self):
        return self._confidence

    @confidence.setter
    def confidence(self, value):
        try:
            self._confidence = float(value)
        except Exception:
            # abaikan kalau input tidak valid
            pass

    @property
    def preview(self):
        return self._preview

    @preview.setter
    def preview(self, value):
        self._preview = bool(value)

    @property
    def flipH(self):
        return self._flipH

    @flipH.setter
    def flipH(self, value):
        self._flipH = bool(value)

    @property
    def detect(self):
        return self._detect

    @detect.setter
    def detect(self, value):
        self._detect = bool(value)

    @property
    def mediaPipe(self):
        return self._mediaPipe

    @mediaPipe.setter
    def mediaPipe(self, value):
        self._mediaPipe = bool(value)

    # ===== Core streaming =====
    def show(self, url):
        print("[STREAM] source:", url)
        # reset switches saat ganti sumber
        self._preview = False
        self._flipH = False
        self._detect = False
        self._mediaPipe = False
        self.last_pred_time = 0.0

        # YouTube options
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "format": "best",
            "forceurl": True,
        }

        # Buka sumber video
        if url == '0':
            cap = cv2.VideoCapture(0)
            # Force resolusi webcam ke 640x480
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, OUT_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, OUT_H)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            ydl = youtube_dl.YoutubeDL(ydl_opts)
            info = ydl.extract_info(url, download=False)
            stream_url = info["url"]
            cap = cv2.VideoCapture(stream_url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        try:
            while True:
                if self._preview:
                    if stop_flag:
                        print("[STREAM] Stop requested")
                        break

                    grabbed, frame = cap.read()
                    if not grabbed:
                        print("[STREAM] Frame not grabbed; end stream.")
                        break

                    # Optional flip horizontal
                    if self.flipH:
                        frame = cv2.flip(frame, 1)

                    # Resize ke ukuran tetap sebelum proses/encode
                    frame = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)

                    # ===== YOLO Predict (maks 1x per detik) =====
                    if self.detect:
                        now = time.time()
                        if now - self.last_pred_time >= self.pred_delay:
                            self.last_pred_time = now
                            try:
                                results = model_object_detection.predict(
                                    source=frame,                        # sudah 640x480
                                    conf=self._confidence / 100.0,      # 0..1
                                    device=0 if DEVICE == "cuda" else "cpu",
                                    half=False,
                                    imgsz=640,
                                    verbose=False,
                                )

                                r0 = results[0]
                                # Pilih SATU box terbaik (confidence tertinggi)
                                if r0.boxes is not None and len(r0.boxes) > 0 and r0.boxes.conf is not None:
                                    confs = r0.boxes.conf.detach().float().cpu().numpy()
                                    i_best = int(np.argmax(confs))

                                    cls_id = int(r0.boxes.cls[i_best].item())
                                    conf = float(confs[i_best])
                                    xyxy = r0.boxes.xyxy[i_best].detach().cpu().numpy().astype(int)

                                    # nama kelas
                                    names = getattr(model_object_detection, "names", None) or getattr(r0, "names", {})
                                    label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)

                                    # gambar SATU box terbaik
                                    x1, y1, x2, y2 = xyxy.tolist()
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                                    cv2.putText(frame, f"{label} {conf:.2f}",
                                                (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

                                    # kirim label 1x (throttled)
                                    socketio.emit('label', [label, f"{conf:.2f}"])
                            except Exception as e:
                                print("[YOLO ERROR]", e)

                    # ===== MediaPipe (opsional) =====
                    if self.mediaPipe:
                        try:
                            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            results_h = self.hands.process(image_rgb)
                            if results_h.multi_hand_landmarks:
                                for hand_landmarks in results_h.multi_hand_landmarks:
                                    mp.solutions.drawing_utils.draw_landmarks(
                                        frame,
                                        hand_landmarks,
                                        self.mp_hands.HAND_CONNECTIONS,
                                        landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                                            color=(255, 0, 0), thickness=3, circle_radius=2),
                                        connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                                            color=(255, 255, 255), thickness=2, circle_radius=1),
                                    )
                        except Exception as e:
                            print("[MEDIAPIPE ERROR]", e)

                    # Kirim frame ke browser
                    frame_jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_jpg + b'\r\n')
                else:
                    # Preview OFF (placeholder 640x480)
                    snap = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
                    text = "Streaming Off"
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                    cv2.putText(snap, text,
                                ((OUT_W - tw) // 2, (OUT_H + th) // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    frame_jpg = cv2.imencode(".jpg", snap, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_jpg + b'\r\n')
        finally:
            try:
                cap.release()
            except Exception:
                pass


VIDEO = VideoStreaming()

# ===== Routes =====
@app.route('/', methods=['GET', 'POST'])
def homepage():
    return render_template('hompage.html')


@app.route('/index', methods=['GET', 'POST'])
def index():
    print("[ROUTE] /index")
    global stop_flag
    stop_flag = False
    if request.method == 'POST':
        url = request.form['url']
        session['url'] = url
        return redirect(url_for('index'))
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    url = session.get('url', None)
    print("[ROUTE] /video_feed source:", url)
    if url is None:
        return redirect(url_for('homepage'))
    return Response(VIDEO.show(url), mimetype='multipart/x-mixed-replace; boundary=frame')


# ===== gTTS: kembalikan MP3 agar bisa diputar di browser =====
@app.route('/tts')
def tts():
    text = request.args.get('text', '').strip()
    if not text:
        return "No text", 400
    mp3_fp = io.BytesIO()
    gTTS(text=text, lang='id').write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return Response(mp3_fp.read(), mimetype='audio/mpeg')


# ===== Switch endpoints =====
@app.route("/request_preview_switch")
def request_preview_switch():
    VIDEO.preview = not VIDEO.preview
    print("[SWITCH] preview:", VIDEO.preview)
    return "ok"

@app.route("/request_flipH_switch")
def request_flipH_switch():
    VIDEO.flipH = not VIDEO.flipH
    print("[SWITCH] flipH:", VIDEO.flipH)
    return "ok"

@app.route("/request_run_model_switch")
def request_run_model_switch():
    VIDEO.detect = not VIDEO.detect
    print("[SWITCH] detect:", VIDEO.detect)
    return "ok"

@app.route("/request_mediapipe_switch")
def request_mediapipe_switch():
    VIDEO.mediaPipe = not VIDEO.mediaPipe
    print("[SWITCH] mediapipe:", VIDEO.mediaPipe)
    return "ok"

@app.route('/update_slider_value', methods=['POST'])
def update_slider_value():
    slider_value = request.form['sliderValue']
    VIDEO.confidence = slider_value
    print("[SLIDER] confidence %:", VIDEO.confidence)
    return 'OK'

@app.route('/stop_process')
def stop_process():
    print("[ROUTE] stop_process")
    global stop_flag
    stop_flag = True
    return 'Process Stop Request'


@socketio.on('connect')
def test_connect():
    print('[SOCKETIO] Client connected')


if __name__ == "__main__":
    # use_reloader=False sering lebih stabil untuk stream
    socketio.run(app, debug=True, use_reloader=False)