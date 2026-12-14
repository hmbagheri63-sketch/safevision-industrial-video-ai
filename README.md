# SafeVision

## سناریو
پروژه `SafeVision` یک MVP محلی برای شناسایی رخدادهای صنعتی از ویدئو است. این سیستم:

- ویدئو را از `video_input/` می‌خواند
- از مدل YOLO برای تشخیص اشیا استفاده می‌کند
- نتایج را در SQLite و FAISS ذخیره می‌کند
- خلاصه گزارشی با LLM تولید می‌کند (Qwen یا Gemma)
- خروجی ویدئو را با bounding box در `output/video_annotated.mp4` ذخیره می‌کند
- گزارش متنی و JSON را در `output/reports/` ذخیره می‌کند

## ساختار پروژه
```
project_root/
├── video_input/            # ویدئوهای ورودی
│   └── test_video.mp4
├── models/
│   ├── yolov8n.pt          # مدل YOLO سبک
│   ├── qwen-7b-gguf/      # مدل LLM
│   └── gemma-7b-gguf/     # مدل LLM (اختیاری)
├── data/
│   ├── faiss_index/        # ذخیره vector store
│   └── sqlite_db.sqlite    # پایگاه داده سبک
├── scripts/
│   ├── run_detection.py
│   ├── run_llm.py
│   └── pipeline.py
├── output/
│   ├── video_annotated.mp4
│   └── reports/
├── requirements.txt
└── README.md
```

## نصب ابزارها
1. نصب Python 3.11+
2. نصب PyTorch مناسب با CUDA 3090

مثال:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```
3. نصب بقیه dependencies:
```bash
pip install -r requirements.txt
```

## آماده‌سازی مدل‌ها
- `yolov8n.pt` را در `models/` قرار دهید.
- مدل Qwen را در `models/qwen-7b-gguf/` بگذارید یا
- مدل Gemma را در `models/gemma-7b-gguf/` قرار دهید.

> اگر هنوز مدل YOLO دانلود نشده، اسکریپت `run_detection.py` می‌تواند `yolov8n.pt` را از ultralytics دریافت کند.

## اجرا
```bash
python scripts/pipeline.py --video video_input/test_video.mp4 --llm qwen
```

یا اگر تنها یک ویدئو در `video_input/` دارید:
```bash
python scripts/pipeline.py
```

## خروجی
- ویدئو حاشیه‌نویسی شده: `output/video_annotated.mp4`
- گزارش‌های متنی: `output/reports/report_YYYYMMDD_HHMMSS.txt`
- خلاصه JSON: `output/reports/report_YYYYMMDD_HHMMSS.json`
- پایگاه داده SQLite: `data/sqlite_db.sqlite`
- FAISS index: `data/faiss_index/`

## نکات
- برای اجرای تولید گزارش LLM، حتما مدل Qwen یا Gemma را دانلود و در پوشه مناسب قرار دهید.
- اگر مدل LLM در دسترس نیست، سیستم به حالت fallback گزارش متنی بازمی‌گردد.
- برای پردازش سریع‌تر ویدئو، می‌توانید پارامتر `VIDEO_FRAME_SKIP` را در `scripts/config.py` تغییر دهید.
