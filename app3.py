from ultralytics import YOLO
import cv2
import time
import torch

# Pastikan CUDA tersedia
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device digunakan:", device)

# Load model ke GPU jika tersedia
model = YOLO("best.pt")
model.to(device)

# Buka webcam
cap = cv2.VideoCapture(0)   
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize untuk percepat inferensi
    resized_frame = cv2.resize(frame, (640, 640))

    # Mulai hitung waktu untuk FPS
    start_time = time.time()

    # Prediksi dengan model
    results = model.predict(
        source=resized_frame,
        device=0 if device == "cuda" else "cpu",
        conf=0.4,
        stream=False,
        verbose=False
    )

    # Anotasi hasil deteksi
    annotated = results[0].plot()

    # Hitung FPS
    end_time = time.time()
    fps = 1 / (end_time - start_time)

    # Tambahkan teks FPS ke frame
    cv2.putText(annotated, f'FPS: {int(fps)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Tampilkan frame
    cv2.imshow("YOLOv8 Detection", annotated)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
