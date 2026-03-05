"""Verify the downloaded Kaggle checkpoint integrity."""
import torch
import os

ckpt_path = r"C:\facial recogintion\kaggle result\sota_best_20260302_142703.pth"
print(f"File size: {os.path.getsize(ckpt_path) / 1e6:.1f} MB")

ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
print(f"Keys: {list(ckpt.keys())}")
print(f"Saved at epoch: {ckpt.get('epoch')}")
print(f"Val accuracy: {ckpt.get('val_acc')}")
print(f"Phase: {ckpt.get('phase')}")

sd = ckpt['model_state_dict']
print(f"\nModel has {len(sd)} parameter tensors")
print(f"Total parameters: {sum(v.numel() for v in sd.values()):,}")
print(f"Classifier weight: {tuple(sd['classifier.2.weight'].shape)}")
print(f"Classifier bias: {tuple(sd['classifier.2.bias'].shape)}")

# Check for corruption
has_nan = any(torch.isnan(v).any().item() for v in sd.values())
has_inf = any(torch.isinf(v).any().item() for v in sd.values())
print(f"\n--- Integrity Check ---")
print(f"Contains NaN: {has_nan}")
print(f"Contains Inf: {has_inf}")

# Check weight statistics
w = sd['classifier.2.weight']
print(f"\nHead weight stats: mean={w.mean():.6f}, std={w.std():.6f}, min={w.min():.6f}, max={w.max():.6f}")

# Verify it loads into ConvNeXt-Tiny
from torchvision import models
import torch.nn as nn
model = models.convnext_tiny(weights=None)
model.classifier[2] = nn.Linear(768, 7)
missing, unexpected = model.load_state_dict(sd, strict=True)
print(f"\nFull model load: missing={len(missing)}, unexpected={len(unexpected)}")
if len(missing) == 0 and len(unexpected) == 0:
    print("CHECKPOINT IS VALID AND COMPLETE")
else:
    print("WARNING: Checkpoint has issues!")
