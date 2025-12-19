from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")   # use n, s, m, l depending on your GPU/CPU

# Train the model
model.train(
    data="data.yaml",
    epochs=5,
    imgsz=384,
    batch=8,
    device='cpu'  # use 'cpu' if no GPU
)
