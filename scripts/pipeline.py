"""
Main Pipeline for SafeVision - Complete Detection and Report Generation
"""
import cv2
import numpy as np
import time
from pathlib import Path
from collections import defaultdict
from datetime import datetime

from config import (
    VIDEO_INPUT_DIR, OUTPUT_DIR, REPORTS_DIR, YOLO_MODEL_PATH,
    VIDEO_FPS, VIDEO_FRAME_SKIP
)
from run_detection import YOLODetector
from database import SafeVisionDB
from vector_store import FAISSVectorStore, SimpleEmbedder
from run_llm import LLMReportGenerator


class SafeVisionPipeline:
    def __init__(self, video_path, output_path=None, llm_model="qwen"):
        """Initialize the pipeline"""
        self.video_path = Path(video_path)
        self.output_path = Path(output_path) if output_path else OUTPUT_DIR / "video_annotated.mp4"
        self.llm_model = llm_model
        
        # Initialize components
        self.detector = YOLODetector()
        self.db = SafeVisionDB()
        self.vector_store = FAISSVectorStore()
        self.embedder = SimpleEmbedder()
        self.llm_generator = LLMReportGenerator(model_type=llm_model)
        
        # Statistics
        self.stats = {
            "total_detections": 0,
            "class_distribution": defaultdict(int),
            "confidences": [],
            "total_frames": 0,
            "processed_frames": 0
        }
        
        print(f"✓ SafeVision Pipeline initialized")
        print(f"  Video: {self.video_path}")
        print(f"  Output: {self.output_path}")
    
    def process_video(self):
        """Main pipeline execution"""
        print("\n" + "="*50)
        print("STARTING VIDEO PROCESSING")
        print("="*50)
        
        start_time = time.time()
        
        # Step 1: Run detection
        print("\n📹 STEP 1: YOLO Detection")
        print("-" * 50)
        all_detections, fps, total_frames = self.detector.detect_video(
            self.video_path,
            frame_skip=VIDEO_FRAME_SKIP
        )
        
        # Step 2: Save detections to database and vector store
        print("\n💾 STEP 2: Saving to Database and Vector Store")
        print("-" * 50)
        self._save_detections_to_db(all_detections, fps)
        
        # Step 3: Annotate video
        print("\n🎬 STEP 3: Creating Annotated Video")
        print("-" * 50)
        self._create_annotated_video(all_detections, fps, total_frames)
        
        # Step 4: Generate LLM Report
        print("\n📝 STEP 4: Generating LLM Report")
        print("-" * 50)
        self._generate_reports(total_frames)
        
        # Summary
        elapsed_time = time.time() - start_time
        print("\n" + "="*50)
        print("PROCESSING COMPLETE")
        print("="*50)
        
        self._print_summary(elapsed_time, total_frames)
    
    def _save_detections_to_db(self, all_detections, fps):
        """Save detection results to database and vector store"""
        detection_count = 0
        
        for frame_data in all_detections:
            frame_id = frame_data["frame_id"]
            timestamp = frame_data["timestamp"]
            detections = frame_data["detections"]
            
            for detection in detections:
                # Insert to database
                self.db.insert_detection(
                    frame_id=frame_id,
                    timestamp=timestamp,
                    class_name=detection["class"],
                    confidence=detection["confidence"],
                    bbox=detection["bbox"]
                )
                
                # Add to vector store
                embedding = self.embedder.embed_detection(detection)
                self.vector_store.add_embedding(embedding, detection)
                
                # Update statistics
                self.stats["total_detections"] += 1
                self.stats["class_distribution"][detection["class"]] += 1
                self.stats["confidences"].append(detection["confidence"])
                
                detection_count += 1
        
        # Save vector store
        self.vector_store.save()
        
        print(f"✓ Saved {detection_count} detections to database")
        print(f"✓ Saved {detection_count} embeddings to FAISS")
    
    def _create_annotated_video(self, all_detections, fps, total_frames):
        """Create video with bounding boxes"""
        cap = cv2.VideoCapture(str(self.video_path))
        
        if not cap.isOpened():
            print("✗ Cannot open video for annotation")
            return
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Define codec and video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(self.output_path), fourcc, fps, (width, height))
        
        # Create detection lookup by frame_id
        detection_lookup = {d["frame_id"]: d["detections"] for d in all_detections}
        
        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Draw detections for this frame
            if frame_id in detection_lookup:
                for detection in detection_lookup[frame_id]:
                    bbox = detection["bbox"]
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    confidence = detection["confidence"]
                    class_name = detection["class"]
                    
                    # Draw bounding box
                    color = (0, 255, 0)  # Green
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label
                    label = f"{class_name} {confidence:.2f}"
                    cv2.putText(
                        frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                    )
            
            out.write(frame)
            frame_id += 1
        
        cap.release()
        out.release()
        
        print(f"✓ Annotated video saved to {self.output_path}")
    
    def _generate_reports(self, total_frames):
        """Generate text reports using LLM"""
        self.stats["total_frames"] = total_frames
        self.stats["processed_frames"] = len([d for d in self.stats["class_distribution"].values()])
        
        # Calculate statistics
        avg_confidence = (
            np.mean(self.stats["confidences"])
            if self.stats["confidences"] else 0.0
        )
        
        detection_summary = {
            "total_frames": total_frames,
            "total_detections": self.stats["total_detections"],
            "classes": list(self.stats["class_distribution"].keys()),
            "class_distribution": dict(self.stats["class_distribution"]),
            "avg_confidence": avg_confidence,
            "max_confidence": max(self.stats["confidences"]) if self.stats["confidences"] else 0.0,
            "min_confidence": min(self.stats["confidences"]) if self.stats["confidences"] else 0.0
        }
        
        # Generate report
        report = self.llm_generator.generate_detection_report(detection_summary)
        
        # Save report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = REPORTS_DIR / f"report_{timestamp}.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        # Also save JSON summary
        import json
        json_report_path = REPORTS_DIR / f"report_{timestamp}.json"
        with open(json_report_path, 'w', encoding='utf-8') as f:
            json.dump(detection_summary, f, indent=2)
        
        print(f"✓ Report saved to {report_path}")
        print(f"✓ Summary saved to {json_report_path}")
    
    def _print_summary(self, elapsed_time, total_frames):
        """Print processing summary"""
        print(f"\n📊 Processing Summary:")
        print(f"  Total Frames: {total_frames}")
        print(f"  Total Detections: {self.stats['total_detections']}")
        print(f"  Processing Time: {elapsed_time:.2f} seconds")
        print(f"  FPS (Processing): {total_frames / elapsed_time:.2f}")
        print(f"\n  Detected Classes:")
        
        for class_name, count in sorted(
            self.stats["class_distribution"].items(),
            key=lambda x: x[1],
            reverse=True
        ):
            percentage = (count / self.stats["total_detections"]) * 100 if self.stats["total_detections"] > 0 else 0
            print(f"    - {class_name}: {count} ({percentage:.1f}%)")
        
        if self.stats["confidences"]:
            avg_conf = np.mean(self.stats["confidences"])
            print(f"\n  Confidence Statistics:")
            print(f"    - Average: {avg_conf:.3f}")
            print(f"    - Min: {min(self.stats['confidences']):.3f}")
            print(f"    - Max: {max(self.stats['confidences']):.3f}")


def find_latest_video(video_dir=VIDEO_INPUT_DIR):
    """Find the latest video file in the input directory"""
    video_dir = Path(video_dir)
    video_files = list(video_dir.glob("*.mp4")) + list(video_dir.glob("*.avi")) + list(video_dir.glob("*.mov"))
    
    if not video_files:
        return None
    
    return max(video_files, key=lambda p: p.stat().st_mtime)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="SafeVision Pipeline")
    parser.add_argument(
        "--video",
        type=str,
        help="Path to video file (default: latest in video_input/)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output video path (default: output/video_annotated.mp4)"
    )
    parser.add_argument(
        "--llm",
        type=str,
        default="qwen",
        choices=["qwen", "gemma"],
        help="LLM model to use for reporting"
    )
    
    args = parser.parse_args()
    
    # Find video
    video_path = args.video
    if not video_path:
        video_path = find_latest_video()
        if not video_path:
            print("✗ No video found in video_input/")
            print(f"Please place a video file in: {VIDEO_INPUT_DIR}")
            exit(1)
    
    print(f"Using video: {video_path}")
    
    # Run pipeline
    pipeline = SafeVisionPipeline(video_path, args.output, args.llm)
    pipeline.process_video()
