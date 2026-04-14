from ultralytics import YOLO
import cv2
import time

# Gunakan model lebih ringan jika perlu: yolov8n.pt / yolov8s.pt
model = YOLO("best (4).pt")  # Ganti dengan model kamu

# Buka webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Hindari buffer delay

# Inisialisasi waktu untuk FPS
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame (misalnya ke 416x416) untuk mempercepat inferensi
    resized_frame = cv2.resize(frame, (640, 640))

    # Hitung waktu FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # Prediksi
    results = model.predict(source=resized_frame, conf=0.4, stream=False, verbose=False)

    # Ambil frame hasil anotasi
    annotated = results[0].plot()

    # Tambahkan FPS
    cv2.putText(annotated, f'FPS: {int(fps)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Tampilkan
    cv2.imshow("YOLOv8 Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
