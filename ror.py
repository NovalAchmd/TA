from ultralytics import YOLO

model = YOLO("best (5).pt")
model.export(format="onnx")   # atau "torchscript"
