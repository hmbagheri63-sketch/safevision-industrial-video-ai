import cv2
import sqlite3
from pathlib import Path
from ultralytics import YOLO

# فایل ویدیو
video_path = Path("video_input/test.mp4")
output_video_path = Path("output/annotated.mp4")

# مدل YOLO
model_path = Path("models/yolov8n.pt")
model = YOLO(model_path)

# دیتابیس SQLite
db_path = Path("detections.db")
conn = sqlite3.connect(db_path)
cursor = conn.cursor()
cursor.execute('''
    CREATE TABLE IF NOT EXISTS detections (
        frame INTEGER,
        class_name TEXT,
        confidence REAL,
        x1 REAL, y1 REAL, x2 REAL, y2 REAL
    )
''')
conn.commit()

# باز کردن ویدیو
cap = cv2.VideoCapture(str(video_path))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame)  # پردازش فریم
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                # استخراج مختصات و احتمال
                xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                class_name = result.names[cls_id]

                x1, y1, x2, y2 = map(int, xyxy)

                # رسم باکس روی فریم
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{class_name} {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # ذخیره در دیتابیس
                cursor.execute('''
                    INSERT INTO detections (frame, class_name, confidence, x1, y1, x2, y2)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (frame_idx, class_name, conf, x1, y1, x2, y2))
    out.write(frame)
    frame_idx += 1

# بستن همه چیز
cap.release()
out.release()
conn.commit()
conn.close()
print("Processing finished. Output saved to:", output_video_path)

import sqlite3
from collections import Counter

conn = sqlite3.connect("detections.db")
cur = conn.cursor()

cur.execute("SELECT class_name FROM detections")
rows = cur.fetchall()

counter = Counter([r[0] for r in rows])

with open("report.txt", "w", encoding="utf-8") as f:
    f.write("SafeVision Analysis Report\n")
    f.write("=========================\n\n")

    total = sum(counter.values())

    f.write(f"Total Detections: {total}\n\n")

    for label, count in counter.items():
        f.write(f"{label}: {count}\n")

print("Report Generated")