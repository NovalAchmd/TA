from ultralytics import YOLO

model = YOLO("best (4).pt")  # ganti dengan modelmu
results = model.predict(source=0, show=True)  # 0 = webcam
