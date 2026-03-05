"""
BRUTAL MODEL TEST - Gift or Curse?
Test all 4 models on real RAF-DB images - NO MERCY
"""

import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms
import hashlib

# Paths
models_dir = Path('e:/facial recogintion/New folder')
test_images = sorted(Path('e:/download/RAF-DB (Dev-ShuvoAlok)/DATASET/test').rglob('*.jpg'))[:3]

print("="*70)
print("BRUTAL MODEL TEST - Real Images from RAF-DB")
print("="*70)
print(f"Testing on {len(test_images)} real face images")
print(f"="*70)

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load all unique models
models = {}
seen_hashes = set()

for pth in sorted(models_dir.glob('*.pth')):
    h = hashlib.sha256(pth.read_bytes()).hexdigest()
    if h in seen_hashes:
        continue
    seen_hashes.add(h)
    
    # Load checkpoint
    ckpt = torch.load(pth, map_location='cpu', weights_only=True)
    state = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
    
    # Get metadata
    acc = ckpt.get('accuracy', 'N/A')
    epoch = ckpt.get('epoch', 'N/A')
    seed = ckpt.get('seed', 'N/A')
    
    # Detect classes from output layer
    classes = 7
    for k, v in state.items():
        if 'head.fc.weight' in k or 'classifier.2.weight' in k:
            classes = v.shape[0]
            break
    
    # Create model
    from emotion_model import EmotionConvNeXt, EMOTIONS_7
    model = EmotionConvNeXt(num_classes=classes)
    
    # Map state dict (head.fc -> backbone.classifier.2)
    mapped = {}
    for k, v in state.items():
        if k.startswith('head.'):
            mapped[k.replace('head.', 'backbone.classifier.2.')] = v
        elif k.startswith('stages.') or k.startswith('stem.') or k.startswith('norm.'):
            mapped[f'backbone.{k}'] = v
        else:
            mapped[k] = v
    
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    model.eval()
    
    name = pth.stem.replace(' (1)', '').replace('ensemble_seed', 's').replace('_acc_', '@').replace('_epoch_', ':').replace('_best_model_acc', 'best@')[:15]
    models[name] = {
        'model': model,
        'acc': acc,
        'epoch': epoch,
        'seed': seed,
        'classes': classes
    }
    
    print(f"Loaded: {name} (acc={acc:.2f}%, epoch={epoch}, seed={seed})")

print(f"\n{'='*70}")
print(f"TESTING {len(models)} MODELS ON {len(test_images)} IMAGES")
print(f"{'='*70}")

# Emotion mapping (7-class from notebook)
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Test each image
results = []
for img_path in test_images:
    img = Image.open(img_path).convert('RGB')
    tensor = transform(img).unsqueeze(0)
    
    predictions = {}
    for name, data in models.items():
        with torch.no_grad():
            output = data['model'](tensor)
            probs = torch.softmax(output, dim=1)[0]
            pred_idx = probs.argmax().item()
            confidence = probs.max().item()
        
        predictions[name] = {
            'emotion': emotions[pred_idx] if pred_idx < 7 else f'class_{pred_idx}',
            'conf': confidence,
            'idx': pred_idx
        }
    
    # Check agreement
    emotion_votes = [p['emotion'] for p in predictions.values()]
    unique_emotions = set(emotion_votes)
    agreement = len(unique_emotions) == 1
    
    results.append({
        'image': img_path.name[:40],
        'predictions': predictions,
        'agreement': agreement,
        'unique_preds': len(unique_emotions)
    })

# Print results
print(f"\n{'Image':<42}", end='')
for name in models.keys():
    print(f"{name[:12]:<12}", end='')
print(f"{'Agree?':<8}")
print("-"*70)

agreement_count = 0
for r in results:
    print(f"{r['image']:<42}", end='')
    for name in models.keys():
        p = r['predictions'][name]
        print(f"{p['emotion'][:10]:<12}", end='')
    agree_str = "YES" if r['agreement'] else f"NO({r['unique_preds']})"
    print(f"{agree_str:<8}")
    if r['agreement']:
        agreement_count += 1

print(f"\n{'='*70}")
print(f"AGREEMENT: {agreement_count}/{len(results)} images ({100*agreement_count/len(results):.0f}%)")
print(f"{'='*70}")

# Determine gift or curse
if agreement_count >= len(results) * 0.7:
    verdict = "GIFT ✓ - Models agree and produce consistent predictions"
elif agreement_count >= len(results) * 0.4:
    verdict = "MIXED ⚠ - Some agreement but models vary significantly"
else:
    verdict = "CURSE ✗ - Models disagree wildly, unreliable predictions"

print(f"\nVERDICT: {verdict}")
print(f"\nConfidence analysis:")
for name, data in models.items():
    confs = [r['predictions'][name]['conf'] for r in results]
    avg_conf = np.mean(confs)
    print(f"  {name[:30]:<30} avg confidence: {avg_conf:.2%}")
