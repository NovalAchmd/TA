import cv2
import time
from flask import Flask, render_template, Response
from flask_socketio import SocketIO
from ultralytics import YOLO

app = Flask(__name__)
socketio = SocketIO(app)

# Load YOLO
model = YOLO("bestjarot.pt")

class VideoCamera:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.last_pred_time = 0
        self.pred_delay = 1  # detik

    def __del__(self):
        self.cap.release()

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None

        # Jalankan YOLO
        results = model(frame, verbose=False)[0]

        # Gambar box
        annotated_frame = results.plot()

        # Ambil waktu sekarang
        now = time.time()

        if now - self.last_pred_time >= self.pred_delay:
            self.last_pred_time = now

            # Ambil box + label + conf
            boxes = results.boxes
            if boxes is not None and len(boxes) > 0:
                confs = boxes.conf.cpu().numpy()
                labels = boxes.cls.cpu().numpy()

                # Gabungkan label & conf
                pred_list = []
                for lbl, cf in zip(labels, confs):
                    name = model.names[int(lbl)]
                    pred_list.append((name, float(cf)))

                # Urutkan berdasarkan confidence
                pred_list = sorted(pred_list, key=lambda x: x[1], reverse=True)

                # Ambil top-3
                top3 = pred_list[:3]

                # Kirim ke frontend
                socketio.emit("label", {"predictions": top3})

        # Encode ke JPEG
        ret, jpeg = cv2.imencode('.jpg', annotated_frame)
        return jpeg.tobytes()

camera = VideoCamera()

@app.route('/')
def index():
    return render_template('index3.html')

def gen(camera):
    while True:
        frame = camera.get_frame()
        if frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen(camera), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=5000)
