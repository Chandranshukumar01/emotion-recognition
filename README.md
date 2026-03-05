# Facial Emotion Recognition Model
# ConvNeXt-Tiny with 8-class FER+ classification
# Based on VoiceForge emotion recognition system

## Setup

```bash
pip install -r requirements.txt
```

## Quick Start

### Inference

```python
from emotion_model import EmotionConvNeXt, predict_emotion, EMOTIONS
import torch
from torchvision import transforms
from PIL import Image

# Load model
model = EmotionConvNeXt(num_classes=8)
checkpoint = torch.load('models/emotion_convnext_fixed_20260301_123024.pth', map_location='cpu')
model.load_state_dict(checkpoint)
model.eval()

# Preprocess image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Predict
image = Image.open('face.jpg').convert('RGB')
tensor = transform(image).unsqueeze(0)
with torch.no_grad():
    output = model(tensor)
    probs = torch.softmax(output, dim=1)
    pred = probs.argmax(dim=1).item()
    
print(f"Emotion: {EMOTIONS[pred]}, Confidence: {probs[0][pred]:.2%}")
```

## Model Details

- **Architecture**: ConvNeXt-Tiny (ImageNet pretrained)
- **Classes**: 8 (neutral, happiness, surprise, sadness, anger, disgust, fear, contempt)
- **Input Size**: 224x224 RGB
- **Accuracy**: 67% validation (37% test - needs more training)

## Training

To continue training:
```bash
python scripts/fix_head_retrain.py --epochs 50 --lr 5e-4 --batch-size 128
```

## Files

- `models/` - Trained model weights
- `emotion_model/` - Model architecture
- `scripts/` - Training and evaluation scripts
- `logs/` - Training logs and metrics

## Source

Extracted from VoiceForge project for standalone use.
