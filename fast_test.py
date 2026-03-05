"""
FAST MODEL TEST - With Progress Indicators
"""

import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms
import hashlib
import sys

def log(msg):
    print(msg, flush=True)
    sys.stdout.flush()

log("="*60)
log("FAST BRUTAL TEST - RAF-DB Real Images")
log("="*60)

# Paths
models_dir = Path('e:/facial recogintion/New folder')
test_dir = Path('e:/download/RAF-DB (Dev-ShuvoAlok)/DATASET/test')

# Get just 2 test images
log("Finding test images...")
test_images = []
for subdir in sorted((test_dir).iterdir()):
    if subdir.is_dir():
        imgs = list(subdir.glob('*.jpg'))
        if imgs:
            test_images.append(imgs[0])
            if len(test_images) >= 2:
                break

log(f"Found {len(test_images)} test images")

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Emotions (7-class from notebook)
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Load models
log("\nLoading models...")
models = {}
seen_hashes = set()

for i, pth in enumerate(sorted(models_dir.glob('*.pth'))):
    h = hashlib.sha256(pth.read_bytes()).hexdigest()
    if h in seen_hashes:
        log(f"  Skipping duplicate: {pth.name}")
        continue
    seen_hashes.add(h)
    
    log(f"  Loading {pth.name[:40]}...")
    
    # Load checkpoint
    ckpt = torch.load(pth, map_location='cpu', weights_only=True)
    state = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
    
    # Get metadata
    acc = ckpt.get('accuracy', 'N/A')
    epoch = ckpt.get('epoch', 'N/A')
    
    # Detect classes
    classes = 7
    for k, v in state.items():
        if 'head.fc.weight' in k or 'classifier.2.weight' in k:
            classes = v.shape[0]
            break
    
    # Create model
    from emotion_model import EmotionConvNeXt
    model = EmotionConvNeXt(num_classes=classes)
    
    # Map state dict
    mapped = {}
    for k, v in state.items():
        if k.startswith('head.'):
            mapped[k.replace('head.', 'backbone.classifier.2.')] = v
        elif k.startswith('stages.') or k.startswith('stem.') or k.startswith('norm.'):
            mapped[f'backbone.{k}'] = v
        else:
            mapped[k] = v
    
    model.load_state_dict(mapped, strict=False)
    model.eval()
    
    # Short name
    name = pth.stem.replace(' (1)', '')
    if 'ensemble' in name:
        name = f"E{name.split('seed')[1].split('_')[0]}"
    elif 'best_model' in name:
        name = f"B{name.split('_')[-1]}"
    elif name == 'f':
        name = 'F'
    
    models[name] = {'model': model, 'acc': acc, 'epoch': epoch}
    log(f"    -> {name} (acc={acc:.1f}%, ep={epoch})")

log(f"\nTesting {len(models)} models on {len(test_images)} images...")
log("="*60)

# Test images
results = []
for img_path in test_images:
    img_name = img_path.parent.name + '/' + img_path.name[:15]
    log(f"\nImage: {img_path.name[:30]}")
    
    img = Image.open(img_path).convert('RGB')
    tensor = transform(img).unsqueeze(0)
    
    preds_for_img = {}
    for name, data in models.items():
        with torch.no_grad():
            output = data['model'](tensor)
            probs = torch.softmax(output, dim=1)[0]
            pred_idx = probs.argmax().item()
            conf = probs.max().item()
        
        emotion = emotions[pred_idx] if pred_idx < 7 else f'C{pred_idx}'
        preds_for_img[name] = emotion
        log(f"  {name}: {emotion:<10} (conf={conf:.1%})")
    
    # Check agreement
    unique_preds = set(preds_for_img.values())
    agree = len(unique_preds) == 1
    results.append(agree)
    log(f"  Agreement: {'YES ✓' if agree else 'NO ✗ (' + str(len(unique_preds)) + ' different)'}")

# Summary
log("\n" + "="*60)
agree_count = sum(results)
log(f"AGREEMENT: {agree_count}/{len(results)} images ({100*agree_count/len(results):.0f}%)")

if agree_count == len(results):
    log("VERDICT: GIFT ✓ - All models agree!")
elif agree_count >= len(results) * 0.5:
    log("VERDICT: MIXED ⚠ - Partial agreement")
else:
    log("VERDICT: CURSE ✗ - Models disagree!")

log("="*60)
