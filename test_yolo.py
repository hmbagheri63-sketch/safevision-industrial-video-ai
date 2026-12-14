from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source="video_input/test.mp4",
    save=True,
    conf=0.4
)

print("Done")