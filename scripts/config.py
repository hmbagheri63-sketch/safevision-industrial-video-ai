"""
SafeVision Configuration File
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
VIDEO_INPUT_DIR = PROJECT_ROOT / "video_input"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Model paths
YOLO_MODEL_PATH = MODELS_DIR / "yolov8n.pt"
QWEN_MODEL_PATH = MODELS_DIR / "qwen-7b-gguf"
GEMMA_MODEL_PATH = MODELS_DIR / "gemma-7b-gguf"

# Database and Vector Store paths
SQLITE_DB_PATH = DATA_DIR / "sqlite_db.sqlite"
FAISS_INDEX_PATH = DATA_DIR / "faiss_index"

# Output paths
OUTPUT_VIDEO_PATH = OUTPUT_DIR / "video_annotated.mp4"
REPORTS_DIR = OUTPUT_DIR / "reports"

# YOLO Configuration
YOLO_CONF_THRESHOLD = 0.5  # Confidence threshold for YOLO
YOLO_IOU_THRESHOLD = 0.45   # IOU threshold for NMS

# Video Configuration
VIDEO_FRAME_SKIP = 1        # Process every nth frame (1 = all frames)
VIDEO_FPS = 30              # Output video FPS

# LLM Configuration
LLM_MODEL = "qwen"          # "qwen" or "gemma"
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 500
LLM_DEVICE = "cuda"         # "cuda" or "cpu"

# FAISS Configuration
FAISS_EMBEDDING_DIM = 384   # Dimension for sentence embeddings
FAISS_SIMILARITY_THRESHOLD = 0.7

# Database Configuration
DB_BATCH_INSERT_SIZE = 100

# Create necessary directories
os.makedirs(VIDEO_INPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
