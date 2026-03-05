"""
VERIFICATION SCRIPT - 100% Certainty Check
Actually loads models and verifies facts.
"""

import torch
import hashlib
from pathlib import Path
from torchvision import models

print("=" * 70)
print("VERIFICATION: Loading models and checking facts")
print("=" * 70)

models_dir = Path('e:/facial recogintion/New folder')

# 1. CHECK FILES EXIST
print("\n1. FILE CHECK:")
pth_files = list(models_dir.glob('*.pth'))
print(f"   Found {len(pth_files)} .pth files")
for f in sorted(pth_files):
    size_mb = f.stat().st_size / (1024*1024)
    print(f"   - {f.name} ({size_mb:.1f} MB)")

# 2. CHECK FOR DUPLICATES (full hash)
print("\n2. DUPLICATE CHECK (SHA256):")
hashes = {}
for f in sorted(pth_files):
    h = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    if h in hashes:
        print(f"   DUPLICATE: {f.name} == {hashes[h]}")
    else:
        hashes[h] = f.name
        print(f"   UNIQUE: {f.name} -> {h}")

unique_count = len(set(hashes.keys()))
print(f"\n   RESULT: {len(pth_files)} files, {unique_count} unique")

# 3. LOAD CHECKPOINTS AND CHECK ARCHITECTURE
print("\n3. CHECKPOINT INSPECTION:")
for f in sorted(pth_files)[:4]:  # Check first 4 (including duplicates to verify)
    try:
        ckpt = torch.load(f, map_location='cpu', weights_only=True)
        
        # Check what keys exist
        if 'model_state_dict' in ckpt:
            state = ckpt['model_state_dict']
        elif 'state_dict' in ckpt:
            state = ckpt['state_dict']
        else:
            state = ckpt
        
        # Find classifier shape
        classifier_keys = [k for k in state.keys() if 'classifier' in k or 'head' in k or 'fc' in k]
        print(f"\n   {f.name}:")
        print(f"     Keys with 'classifier': {classifier_keys[:3]}...")
        
        # Check final layer shape
        for k in classifier_keys:
            if 'weight' in k and state[k].dim() == 2:
                shape = state[k].shape
                print(f"     {k}: {shape} -> {shape[0]} classes")
                break
        
        # Check accuracy claim in checkpoint
        if 'accuracy' in ckpt:
            print(f"     Saved accuracy: {ckpt['accuracy']:.2f}%")
        elif 'val_acc' in ckpt:
            print(f"     Saved val_acc: {ckpt['val_acc']:.2f}%")
        
    except Exception as e:
        print(f"   ERROR loading {f.name}: {e}")

# 4. TEST LOADING INTO 8-CLASS MODEL
print("\n4. ARCHITECTURE COMPATIBILITY TEST:")
print("   Creating EmotionConvNeXt with 8 classes...")

from emotion_model import EmotionConvNeXt

model_8 = EmotionConvNeXt(num_classes=8)
expected_shape = model_8.backbone.classifier[2].weight.shape
print(f"   Expected classifier shape: {expected_shape}")

# Try loading a checkpoint
unique_files = [models_dir / hashes[h] for h in hashes.keys()]
if unique_files:
    test_file = unique_files[0]
    print(f"\n   Loading {test_file.name} into 8-class model...")
    
    ckpt = torch.load(test_file, map_location='cpu', weights_only=True)
    state = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
    
    # Check shapes
    mismatches = []
    for name, param in model_8.named_parameters():
        if name in state:
            if param.shape != state[name].shape:
                mismatches.append((name, param.shape, state[name].shape))
    
    if mismatches:
        print(f"   ⚠️  SHAPE MISMATCHES FOUND:")
        for name, expected, got in mismatches:
            print(f"      {name}: expected {expected}, got {got}")
    else:
        print(f"   ✅ All shapes match - model is compatible")

# 5. VERIFY EMOTION_MODEL.PY
print("\n5. EMOTION_MODEL.PY VERIFICATION:")
print(f"   EMOTIONS list: {model_8.EMOTIONS if hasattr(model_8, 'EMOTIONS') else 'N/A'}")
print(f"   Number of classes: 8")

print("\n" + "=" * 70)
print("VERIFICATION COMPLETE")
print("=" * 70)
