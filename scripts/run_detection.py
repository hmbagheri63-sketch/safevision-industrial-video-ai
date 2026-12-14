"""
YOLO Detection Module for SafeVision
"""
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from config import YOLO_MODEL_PATH, YOLO_CONF_THRESHOLD, YOLO_IOU_THRESHOLD


class YOLODetector:
    def __init__(self, model_path=YOLO_MODEL_PATH):
        """Initialize YOLO model"""
        if not Path(model_path).exists():
            print(f"⚠ Model not found at {model_path}")
            print("Downloading YOLOv8n model...")
            self.model = YOLO('yolov8n.pt')
            # Save to specified path
            self.model.save(str(model_path))
        else:
            self.model = YOLO(str(model_path))
        
        print(f"✓ YOLO model loaded from {model_path}")
    
    def detect_frame(self, frame):
        """
        Detect objects in a single frame
        Returns: list of detections with format:
        [{"class": class_name, "confidence": score, "bbox": (x1, y1, x2, y2)}, ...]
        """
        results = self.model(
            frame,
            conf=YOLO_CONF_THRESHOLD,
            iou=YOLO_IOU_THRESHOLD,
            verbose=False
        )
        
        detections = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy()
                
                detections.append({
                    "class": class_name,
                    "confidence": confidence,
                    "bbox": tuple(bbox),  # (x1, y1, x2, y2)
                    "class_id": class_id
                })
        
        return detections
    
    def detect_video(self, video_path, callback=None, frame_skip=1):
        """
        Process video and return all detections
        callback: function called with (frame_id, frame, detections)
        """
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        all_detections = []
        frame_id = 0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"📹 Processing video: {video_path}")
        print(f"   Total frames: {frame_count}, FPS: {fps}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_id % frame_skip == 0:
                detections = self.detect_frame(frame)
                timestamp = frame_id / fps
                
                all_detections.append({
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "detections": detections
                })
                
                if callback:
                    callback(frame_id, frame, detections)
                
                # Progress indicator
                progress = (frame_id / frame_count) * 100
                if frame_id % 30 == 0:
                    print(f"   Progress: {progress:.1f}% (Frame {frame_id}/{frame_count})")
            
            frame_id += 1
        
        cap.release()
        print(f"✓ Detection complete: {len(all_detections)} frames processed")
        
        return all_detections, fps, frame_count
    
    def get_class_names(self):
        """Get list of class names"""
        return self.model.names


if __name__ == "__main__":
    detector = YOLODetector()
    print(f"Available classes: {detector.get_class_names()}")
