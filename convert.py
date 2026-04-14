from ultralytics import YOLO

model = YOLO("bestjarot.pt")
model.export(format="pt")  # bikin ulang model ke format YOLOv8 terbaru
