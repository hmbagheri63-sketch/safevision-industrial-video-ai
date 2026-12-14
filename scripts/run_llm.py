"""
LLM Report Generation Module for SafeVision
"""
from pathlib import Path
from datetime import datetime
from config import QWEN_MODEL_PATH, GEMMA_MODEL_PATH, LLM_TEMPERATURE, LLM_MAX_TOKENS


class LLMReportGenerator:
    def __init__(self, model_type="qwen", device="cuda"):
        """
        Initialize LLM for report generation
        model_type: "qwen" or "gemma"
        device: "cuda" or "cpu"
        """
        self.model_type = model_type.lower()
        self.device = device
        self.model = None
        self.tokenizer = None
        
        self._load_model()
    
    def _load_model(self):
        """Load LLM model"""
        try:
            if self.model_type == "qwen":
                self._load_qwen()
            elif self.model_type == "gemma":
                self._load_gemma()
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")
        except Exception as e:
            print(f"⚠ Failed to load LLM: {e}")
            print("Using fallback text generator")
            self.model = None
    
    def _load_qwen(self):
        """Load Qwen model"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            model_path = str(QWEN_MODEL_PATH)
            print(f"Loading Qwen from {model_path}...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map=self.device,
                trust_remote_code=True
            )
            print("✓ Qwen model loaded")
        except Exception as e:
            print(f"Error loading Qwen: {e}")
    
    def _load_gemma(self):
        """Load Gemma model"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            model_path = str(GEMMA_MODEL_PATH)
            print(f"Loading Gemma from {model_path}...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map=self.device
            )
            print("✓ Gemma model loaded")
        except Exception as e:
            print(f"Error loading Gemma: {e}")
    
    def generate_detection_report(self, detections_summary):
        """
        Generate a text report from detection summary
        detections_summary: dict with detection statistics
        """
        if self.model is None:
            return self._generate_fallback_report(detections_summary)
        
        prompt = self._build_detection_prompt(detections_summary)
        
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt")
            
            outputs = self.model.generate(
                inputs["input_ids"],
                max_length=LLM_MAX_TOKENS,
                temperature=LLM_TEMPERATURE,
                top_p=0.9,
                do_sample=True
            )
            
            report = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return report
        except Exception as e:
            print(f"Error generating report: {e}")
            return self._generate_fallback_report(detections_summary)
    
    def _build_detection_prompt(self, detections_summary):
        """Build prompt for LLM"""
        prompt = f"""Based on the following video detection summary, generate a professional security report:

Detection Summary:
- Total Frames Analyzed: {detections_summary.get('total_frames', 0)}
- Total Detections: {detections_summary.get('total_detections', 0)}
- Unique Classes: {', '.join(detections_summary.get('classes', []))}

Class Distribution:
"""
        
        for class_name, count in detections_summary.get('class_distribution', {}).items():
            prompt += f"- {class_name}: {count} detections\n"
        
        prompt += f"""
Average Confidence: {detections_summary.get('avg_confidence', 0):.2f}

Please provide:
1. Summary of detected objects
2. Key observations
3. Potential security concerns (if any)
4. Recommendations

Report:"""
        
        return prompt
    
    def _generate_fallback_report(self, detections_summary):
        """Generate report without LLM (text template)"""
        report = f"""
=== SafeVision Detection Report ===
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SUMMARY
-------
Total Frames Analyzed: {detections_summary.get('total_frames', 0)}
Total Detections: {detections_summary.get('total_detections', 0)}
Processing Status: Successful

DETECTED OBJECTS
----------------
"""
        
        for class_name, count in detections_summary.get('class_distribution', {}).items():
            percentage = (count / detections_summary.get('total_detections', 1)) * 100
            report += f"{class_name}: {count} occurrences ({percentage:.1f}%)\n"
        
        report += f"""
STATISTICS
----------
Average Confidence: {detections_summary.get('avg_confidence', 0):.2f}
Max Confidence: {detections_summary.get('max_confidence', 0):.2f}
Min Confidence: {detections_summary.get('min_confidence', 0):.2f}

CONCLUSIONS
-----------
Analysis complete. All detected objects have been logged in the database.
Results stored in SQLite and FAISS vector store for future analysis.
        """
        
        return report
    
    def generate_event_summary_report(self, events_list):
        """Generate summary of detected events"""
        report = f"""
=== SafeVision Event Summary Report ===
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

EVENTS DETECTED
---------------
Total Events: {len(events_list)}

"""
        
        for i, event in enumerate(events_list, 1):
            report += f"""
Event #{i}: {event.get('event_type', 'Unknown')}
- Description: {event.get('description', 'N/A')}
- Frame Range: {event.get('start_frame', 0)} - {event.get('end_frame', 0)}
- Confidence: {event.get('confidence', 0):.2f}
"""
        
        return report


if __name__ == "__main__":
    generator = LLMReportGenerator(model_type="qwen", device="cpu")
    
    test_summary = {
        "total_frames": 900,
        "total_detections": 150,
        "classes": ["person", "car", "backpack"],
        "class_distribution": {"person": 80, "car": 50, "backpack": 20},
        "avg_confidence": 0.85,
        "max_confidence": 0.98,
        "min_confidence": 0.51
    }
    
    report = generator.generate_detection_report(test_summary)
    print(report)
