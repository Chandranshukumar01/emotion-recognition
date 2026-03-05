# 🎭 Emotion Recognition Project - Reconstruction Guide

**Compiled:** Feb 9, 2026  
**Source:** Conversation history & artifacts from previous sessions

---

## 📋 Project Overview

| Aspect | Details |
|--------|---------|
| **Name** | Emotion Recognition System |
| **Goal** | Real-time facial emotion detection (8 classes) |
| **Best Accuracy** | 88.53% (ensemble_seed123_epoch_28) |
| **Stack** | Python (FastAPI + Streamlit), PyTorch, ConvNeXt |
| **Training** | Google Colab (T4 GPU) |

---

## 🏗️ Project Structure

```
emotion-recognition/
├── backend/
│   ├── models/
│   │   └── emotion_model.py       # Model architecture + inference
│   ├── training/
│   │   ├── trainer.py             # Training loop with SAM
│   │   ├── sam.py                 # SAM optimizer implementation
│   │   ├── data_pipeline.py       # Data loaders
│   │   └── cloud_training.ipynb   # Colab notebook
│   ├── api/
│   │   └── routes.py              # FastAPI endpoints
│   ├── data/
│   │   ├── ferplus/               # Processed FER+ images
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   └── raw/                   # Original datasets
│   ├── process_ferplus.py         # FER+ data processor
│   ├── requirements.txt
│   └── main.py
├── frontend/
│   ├── pages/
│   │   ├── 1_🎭_Live_Detection.py  # Webcam detection
│   │   └── 2_📊_Analytics.py       # Stats dashboard
│   └── app.py                      # Main Streamlit app
├── models/                         # Saved checkpoints
│   └── best_model.pth
├── notebooks/
│   └── colab_emotion_training.ipynb
├── tests/
├── docs/
├── pyproject.toml
├── README.md
└── .gitignore
```

---

## 🧠 Model Architecture

### ConvNeXt Tiny + Custom Classifier

```python
import timm
import torch.nn as nn

NUM_CLASSES = 8
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral', 'Contempt']

class EmotionModel(nn.Module):
    def __init__(self, backbone='convnext_tiny', num_classes=NUM_CLASSES):
        super().__init__()
        # Load pretrained backbone
        self.backbone = timm.create_model(
            backbone, 
            pretrained=True, 
            num_classes=0  # Remove classifier head
        )
        feature_dim = self.backbone.num_features  # 768 for convnext_tiny
        
        # Custom classifier (768 → 512 → 128 → 8)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
        # Optional: Attention modules
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(feature_dim, feature_dim // 16),
            nn.ReLU(),
            nn.Linear(feature_dim // 16, feature_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.backbone(x)
        # Apply channel attention
        attn = self.channel_attention(features.unsqueeze(-1))
        features = features * attn
        return self.classifier(features)

# Quick model creation
def create_model():
    model = timm.create_model('convnext_tiny', pretrained=True, num_classes=NUM_CLASSES)
    return model
```

---

## ⚡ SAM Optimizer (Key to High Accuracy)

```python
import torch

class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization - finds flat minima for better generalization"""
    
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
    
    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """Compute perturbation and apply it"""
        grad_norm = torch.norm(
            torch.stack([
                p.grad.norm() 
                for g in self.param_groups 
                for p in g['params'] 
                if p.grad is not None
            ])
        )
        for g in self.param_groups:
            scale = g['rho'] / (grad_norm + 1e-12)
            for p in g['params']:
                if p.grad is None: 
                    continue
                e_w = p.grad * scale
                p.add_(e_w)
                self.state[p]['e_w'] = e_w
        if zero_grad: 
            self.zero_grad()
    
    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """Remove perturbation and update weights"""
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None: 
                    continue
                p.sub_(self.state[p]['e_w'])
        self.base_optimizer.step()
        if zero_grad: 
            self.zero_grad()

# Usage
optimizer = SAM(
    model.parameters(), 
    torch.optim.AdamW, 
    lr=1e-4, 
    weight_decay=0.01,
    rho=0.05
)
```

---

## 📊 Dataset Configuration

### Emotion Classes (8 total)
| Index | Emotion | Source |
|-------|---------|--------|
| 0 | Angry | All |
| 1 | Disgust | All |
| 2 | Fear | All |
| 3 | Happy | All |
| 4 | Sad | All |
| 5 | Surprise | All |
| 6 | Neutral | All |
| 7 | Contempt | FER+ |

### Dataset Mappings

```python
# FER2013/FER+ (default 0-6, plus Contempt=7)
FER_MAP = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5, 6:6}  # Contempt=7 handled separately

# CK+ Extended (skip 7=Contempt)  
CK_MAP = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5, 6:6}

# RAF-DB (uses 1-based indexing)
RAF_MAP = {1:5, 2:2, 3:1, 4:3, 5:4, 6:0, 7:6}  # 1=Surprise->5, 2=Fear->2, ...

# YOLO Facial Expressions (skip 1=boredom, 7=happiness-surprise)
YOLO_MAP = {0:0, 2:1, 3:2, 4:3, 6:4, 8:5, 5:6}
```

### Your Available Datasets
Located at: `C:\Users\kumar\Downloads\download\`
- `CK+ (Davi Sena).zip` - 4.7 MB
- `RAF-DB (Dev-ShuvoAlok).zip` - 38.8 MB  
- `9 Facial Expressions YOLO.zip` - 3.8 GB
- FER+ - Download from Microsoft GitHub

---

## 🔧 Training Configuration

```python
# Hyperparameters (SOTA config)
CONFIG = {
    'backbone': 'convnext_tiny',      # 28M params
    'optimizer': 'SAM',               # Wraps AdamW
    'lr': 1e-4,                       # Base learning rate
    'weight_decay': 0.01,
    'sam_rho': 0.05,                  # SAM perturbation radius
    'batch_size': 32,                 # Colab T4 GPU
    'epochs': 30,
    'img_size': 224,
    'scheduler': 'CosineAnnealingLR',
    'warmup_epochs': 5,
    'label_smoothing': 0.1,
    'mixup_alpha': 0.2,
    'cutmix_alpha': 1.0,
    'workers': 2,
}
```

### Training Command (Local)
```bash
python backend/training/trainer.py \
  --data-dir "backend/data/ferplus" \
  --backbone convnext_tiny \
  --optimizer sam \
  --epochs 30 \
  --lr 0.0001 \
  --batch-size 32 \
  --workers 2 \
  --device cuda
```

---

## 📦 Dependencies

### requirements.txt
```txt
# Core
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0

# Data & Augmentation
albumentations>=1.3.0
opencv-python>=4.8.0
Pillow>=10.0.0
pandas>=2.0.0
numpy>=1.24.0

# API & Frontend
fastapi>=0.100.0
uvicorn>=0.23.0
streamlit>=1.28.0

# Training Utils
tqdm>=4.65.0
gdown  # For Colab dataset downloads

# Optional: ONNX Export
onnx>=1.14.0
onnxruntime>=1.15.0
```

### pyproject.toml (Poetry)
```toml
[tool.poetry]
name = "emotion-recognition"
version = "1.0.0"
description = "Real-time facial emotion detection using ConvNeXt"
authors = ["Your Name"]

[tool.poetry.dependencies]
python = "^3.10"
torch = "^2.0.0"
torchvision = "^0.15.0"
timm = "^0.9.0"
albumentations = "^1.3.0"
fastapi = "^0.100.0"
uvicorn = "^0.23.0"
streamlit = "^1.28.0"
opencv-python = "^4.8.0"
```

---

## 🎯 FastAPI Backend Template

### `backend/main.py`
```python
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
import numpy as np
from PIL import Image
import io

app = FastAPI(title="Emotion Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
model = None
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral', 'Contempt']

@app.on_event("startup")
async def load_model():
    global model
    import timm
    model = timm.create_model('convnext_tiny', pretrained=False, num_classes=8)
    checkpoint = torch.load("models/best_model.pth", map_location="cpu")
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print(f"✅ Model loaded (Accuracy: {checkpoint.get('acc', 'N/A')}%)")

@app.post("/predict")
async def predict_emotion(file: UploadFile = File(...)):
    # Read image
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB").resize((224, 224))
    
    # Preprocess
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    tensor = transform(img).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = probs.argmax().item()
    
    return {
        "emotion": EMOTIONS[pred_idx],
        "confidence": float(probs[pred_idx]),
        "all_probabilities": {EMOTIONS[i]: float(probs[i]) for i in range(8)}
    }

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}
```

---

## 🖥️ Streamlit Frontend Template

### `frontend/app.py`
```python
import streamlit as st
import requests
import cv2
from PIL import Image
import numpy as np

st.set_page_config(page_title="🎭 Emotion Recognition", layout="wide")

API_URL = "http://localhost:8000"

st.title("🎭 Real-Time Emotion Recognition")

tab1, tab2 = st.tabs(["📷 Upload Image", "🎥 Webcam"])

with tab1:
    uploaded = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
    if uploaded:
        col1, col2 = st.columns(2)
        with col1:
            st.image(uploaded, caption="Uploaded Image")
        
        with col2:
            with st.spinner("Analyzing..."):
                response = requests.post(
                    f"{API_URL}/predict",
                    files={"file": uploaded.getvalue()}
                )
                if response.ok:
                    result = response.json()
                    st.success(f"**{result['emotion']}** ({result['confidence']*100:.1f}%)")
                    
                    # Show all probabilities
                    st.bar_chart(result['all_probabilities'])

with tab2:
    run_webcam = st.checkbox("Start Webcam")
    FRAME_WINDOW = st.image([])
    
    if run_webcam:
        cap = cv2.VideoCapture(0)
        while run_webcam:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert and display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(frame_rgb)
        cap.release()
```

---

## 🚀 GitHub Setup (Best Practices)

### 1. Create Repository
```bash
# Initialize
git init
git add .
git commit -m "Initial commit: Emotion Recognition v1.0"

# Create GitHub repo (use gh cli or web)
gh repo create emotion-recognition --public --source=. --push

# Or manually
git remote add origin https://github.com/yourusername/emotion-recognition.git
git push -u origin main
```

### 2. `.gitignore`
```gitignore
# Python
__pycache__/
*.py[cod]
.env
venv/

# Data (large files)
backend/data/raw/
backend/data/ferplus/
*.zip

# Models (use Git LFS or external storage)
models/*.pth
models/*.onnx

# IDE
.vscode/
.idea/

# Misc
*.log
.DS_Store
```

### 3. Git LFS for Models
```bash
# Install Git LFS
git lfs install

# Track model files
git lfs track "*.pth"
git lfs track "*.onnx"

# Commit
git add .gitattributes
git commit -m "Add Git LFS tracking"
```

### 4. README Template
```markdown
# 🎭 Emotion Recognition

Real-time facial emotion detection using ConvNeXt and SAM optimizer.

## 🎯 Features
- 8-class emotion detection (including Contempt)
- 88.53% accuracy on FER+ dataset
- FastAPI backend + Streamlit frontend
- Real-time webcam inference

## 🚀 Quick Start
```bash
# Clone
git clone https://github.com/yourusername/emotion-recognition.git
cd emotion-recognition

# Install
pip install -r requirements.txt

# Download model (from releases or Google Drive)
# Place in models/best_model.pth

# Run
uvicorn backend.main:app --reload &
streamlit run frontend/app.py
```

## 📊 Training
See `notebooks/colab_emotion_training.ipynb`

## 📈 Results
| Model | Accuracy |
|-------|----------|
| EfficientNet-B2 | 73.17% |
| ConvNeXt Tiny + SAM | **88.53%** |
```

---

## 📁 Your Existing Assets

### Located on your PC:

| Asset | Location |
|-------|----------|
| **Trained Models** | `C:\Users\kumar\Downloads\model\` |
| Best model | `ensemble_seed123_acc_88.53_epoch_28.pth` |
| **Training Notebooks** | `C:\Users\kumar\Downloads\download\` |
| Colab notebook | `colab_emotion_training.ipynb` |
| **Datasets** | `C:\Users\kumar\Downloads\download\` |
| CK+ | `CK+ (Davi Sena).zip` |
| RAF-DB | `RAF-DB (Dev-ShuvoAlok).zip` |
| YOLO | `9 Facial Expressions YOLO.zip` |

### On Google Drive (per notebook output):
```
/content/drive/MyDrive/emotion_model/
  └── best_model.pth

/content/drive/MyDrive/Emotion_Detection_Datasets/
  ├── 02_Extracted_Datasets/
  ├── CK+ (Davi Sena).zip
  ├── RAF-DB (Dev-ShuvoAlok).zip
  └── 9 Facial Expressions YOLO.zip
```

---

## ✅ Rebuild Checklist

- [ ] Create GitHub repo with proper `.gitignore`
- [ ] Set up project structure (see above)
- [ ] Copy model from `Downloads\model\` to project
- [ ] Create `requirements.txt` / `pyproject.toml`
- [ ] Implement `emotion_model.py` with ConvNeXt
- [ ] Implement `sam.py` optimizer
- [ ] Create FastAPI backend
- [ ] Create Streamlit frontend
- [ ] Add data loaders for each dataset
- [ ] Copy/adapt Colab notebook
- [ ] Test locally
- [ ] Push to GitHub with proper commits
- [ ] Add README with setup instructions

---

**Good luck rebuilding! 🚀**
