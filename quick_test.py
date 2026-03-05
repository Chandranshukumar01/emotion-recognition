"""
Quick test all 4 models on same image
"""

from PIL import Image
from pathlib import Path
import torch
from torchvision import transforms
import hashlib

print('='*60)
print('ALL 4 MODELS - SAME IMAGE TEST')
print('='*60)

# Get 1 test image
img_path = list(Path('e:/download/RAF-DB (Dev-ShuvoAlok)/DATASET/test').rglob('*.jpg'))[0]
print(f'Image: {img_path.name}')
img = Image.open(img_path).convert('RGB')

# Transform
transform = transforms.Compose([
    transforms.Resize((224,224)), 
    transforms.ToTensor(), 
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
tensor = transform(img).unsqueeze(0)

# Load and test each unique model
models_dir = Path('e:/facial recogintion/New folder')
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
seen_hashes = set()

print(f'\n{"Model":<20} {"Prediction":<12} {"Confidence":<12} {"Acc":<8}')
print('-'*60)

for pth in sorted(models_dir.glob('*.pth')):
    h = hashlib.sha256(pth.read_bytes()).hexdigest()
    if h in seen_hashes:
        continue
    seen_hashes.add(h)
    
    # Load
    ckpt = torch.load(pth, map_location='cpu', weights_only=True)
    from emotion_model import EmotionConvNeXt
    model = EmotionConvNeXt(num_classes=7)
    state = ckpt['model_state_dict']
    mapped = {k.replace('head.', 'backbone.classifier.2.') if k.startswith('head.') else f'backbone.{k}' if k.startswith('stages.') or k.startswith('stem.') else k: v for k, v in state.items()}
    model.load_state_dict(mapped, strict=False)
    model.eval()
    
    # Short name
    name = pth.stem.replace(' (1)', '').replace('ensemble_seed', 's').replace('_acc_', '@').replace('_epoch_', ':')[:18]
    acc = ckpt.get('accuracy', 0)
    
    # Predict
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, dim=1)[0]
        pred = probs.argmax().item()
        conf = probs.max().item()
    
    print(f'{name:<20} {emotions[pred]:<12} {conf:<12.1%} {acc:.1f}%')

print('-'*60)
print('All 4 models loaded and predicted successfully!')
