#!/usr/bin/env python3
"""
Unified Local Model Tester
Tests ALL pending models with correct resolution and architecture per model.
- v11 models: 224x224, torchvision ConvNeXt-Tiny (classifier.2)
- 128x128 ensemble models: 128x128, timm ConvNeXt-Tiny (head.fc)
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from torchvision import models, transforms
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from collections import defaultdict
import time

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    print("WARNING: timm not installed. 128x128 ensemble models will be skipped.")

# ========== CONFIGURATION ==========
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TEST_DIR = r"C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET\test"
NUM_CLASSES = 7
EMOTIONS = ['Surprise', 'Fear', 'Disgust', 'Happy', 'Sad', 'Angry', 'Neutral']

# RAF-DB cloud mapping (for 128x128 ensemble models)
RAF_MAP = {1: 5, 2: 2, 3: 1, 4: 3, 5: 4, 6: 0, 7: 6}

# ========== MODELS TO TEST ==========
# Format: (name, path, img_size, architecture_type)
# architecture_type: 'torchvision' or 'timm'
MODELS_TO_TEST = [
    # === V11 RESULTS (224x224, torchvision) ===
    ("v11_ep2_acc82.31",
     r"C:\facial recogintion\v11results\training_output_v9\best_20260305_154502_ep2_acc82.31.pth",
     224, "torchvision"),
    ("v11_ep3_acc82.15",
     r"C:\facial recogintion\v11results\training_output_v9\best_20260305_154502_ep3_acc82.15.pth",
     224, "torchvision"),
    ("v11_ep4_acc82.31",
     r"C:\facial recogintion\v11results\training_output_v9\best_20260305_154502_ep4_acc82.31.pth",
     224, "torchvision"),

    # === 128x128 ENSEMBLE MODELS (timm) ===
    ("ensemble_seed123_88.53",
     r"C:\facial recogintion\trained model\ensemble_seed123_acc_88.53_epoch_28 (1).pth",
     128, "timm"),
    ("ensemble_seed456_87.42",
     r"C:\facial recogintion\trained model\ensemble_seed456_acc_87.42_epoch_24 (1).pth",
     128, "timm"),
    ("best_model_86.93",
     r"C:\facial recogintion\trained model\best_model_acc_86.93_epoch_26 (1).pth",
     128, "timm"),

    # === MISC PENDING (224x224, torchvision) ===
    ("ensemble_seed123_68.35",
     r"C:\facial recogintion\trained model\ensemble_seed123_acc_68.35_epoch_2.pth",
     128, "timm"),
]


# ========== DATASET ==========
class RAFDBTestDataset(Dataset):
    """Standard RAF-DB test dataset with folder-based labels (1-7 mapped to 0-6)."""
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.samples = []
        for class_idx in range(1, 8):
            class_dir = os.path.join(root_dir, str(class_idx))
            if os.path.isdir(class_dir):
                for img_name in sorted(os.listdir(class_dir)):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        self.samples.append((os.path.join(class_dir, img_name), class_idx - 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


class RAFDBTestDatasetMapped(Dataset):
    """RAF-DB test dataset with cloud label mapping for 128x128 ensemble models."""
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.samples = []
        for class_idx in range(1, 8):
            class_dir = os.path.join(root_dir, str(class_idx))
            if os.path.isdir(class_dir):
                for img_name in sorted(os.listdir(class_dir)):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        mapped_label = RAF_MAP[class_idx]
                        self.samples.append((os.path.join(class_dir, img_name), mapped_label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


# ========== MODEL LOADING ==========
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced, bias=False)
        self.fc2 = nn.Linear(reduced, channels, bias=False)

    def forward(self, x):
        s = x.mean(dim=[2, 3])
        s = torch.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s.unsqueeze(2).unsqueeze(3)


def load_model_torchvision(path):
    """Load a model with torchvision ConvNeXt-Tiny architecture."""
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    sd = ckpt.get('model_state_dict', ckpt)

    # Check for SE block
    has_se = any('classifier.2.fc1' in k for k in sd.keys())

    model = models.convnext_tiny(weights=None)
    in_features = model.classifier[2].in_features

    if has_se:
        model.classifier = nn.Sequential(
            model.classifier[0],
            model.classifier[1],
            SEBlock(in_features, reduction=16),
            nn.Dropout(0.4),
            nn.Linear(in_features, NUM_CLASSES)
        )
    else:
        model.classifier[2] = nn.Linear(in_features, NUM_CLASSES)

    # Clean state dict keys
    adapted = {}
    for k, v in sd.items():
        nk = k
        for prefix in ["module.", "backbone.", "model."]:
            while nk.startswith(prefix):
                nk = nk[len(prefix):]
        adapted[nk] = v

    result = model.load_state_dict(adapted, strict=False)
    if result.missing_keys:
        print(f"  Warning: {len(result.missing_keys)} missing keys")
    if result.unexpected_keys:
        print(f"  Warning: {len(result.unexpected_keys)} unexpected keys")

    model.to(DEVICE)
    model.eval()
    return model


def load_model_timm(path):
    """Load a model with timm ConvNeXt-Tiny architecture (head.fc)."""
    if not HAS_TIMM:
        raise ImportError("timm required for 128x128 ensemble models")

    model = timm.create_model('convnext_tiny', pretrained=False, num_classes=NUM_CLASSES)
    ckpt = torch.load(path, map_location='cpu', weights_only=True)

    if 'model_state_dict' in ckpt:
        sd = ckpt['model_state_dict']
    elif 'model' in ckpt:
        sd = ckpt['model']
    else:
        sd = ckpt

    # Clean module. prefix from DataParallel
    cleaned = {}
    for k, v in sd.items():
        nk = k
        while nk.startswith("module."):
            nk = nk[len("module."):]
        cleaned[nk] = v

    result = model.load_state_dict(cleaned, strict=False)
    if result.missing_keys:
        print(f"  Warning: {len(result.missing_keys)} missing keys")
    if result.unexpected_keys:
        print(f"  Warning: {len(result.unexpected_keys)} unexpected keys")

    model.to(DEVICE)
    model.eval()
    return model


# ========== EVALUATION ==========
@torch.no_grad()
def evaluate(model, loader, num_classes=7):
    """Standard evaluation with per-class breakdown."""
    model.eval()
    correct = 0
    total = 0
    class_correct = defaultdict(int)
    class_total = defaultdict(int)

    for imgs, lbls in loader:
        imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
        out = model(imgs)
        if out.shape[1] > num_classes:
            out = out[:, :num_classes]
        preds = out.argmax(1)
        correct += preds.eq(lbls).sum().item()
        total += lbls.size(0)

        for p, l in zip(preds.cpu(), lbls.cpu()):
            class_total[l.item()] += 1
            if p.item() == l.item():
                class_correct[l.item()] += 1

    acc = 100.0 * correct / total if total > 0 else 0.0
    per_class = {}
    for c in range(num_classes):
        if class_total[c] > 0:
            per_class[EMOTIONS[c]] = 100.0 * class_correct[c] / class_total[c]
        else:
            per_class[EMOTIONS[c]] = 0.0

    return acc, per_class


@torch.no_grad()
def evaluate_tta(model, test_dir, img_size, dataset_cls, num_classes=7):
    """TTA evaluation with horizontal flip."""
    model.eval()
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    tta_transforms = [
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size, img_size)),
                            transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), norm]),
    ]

    all_logits = None
    all_labels = None

    for t_idx, t in enumerate(tta_transforms):
        ds = dataset_cls(test_dir, transform=t)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

        batch_logits = []
        if all_labels is None:
            lbl_list = []

        for imgs, lbls in dl:
            imgs = imgs.to(DEVICE)
            out = model(imgs)
            if out.shape[1] > num_classes:
                out = out[:, :num_classes]
            batch_logits.append(out.cpu().float())
            if all_labels is None:
                lbl_list.extend(lbls.tolist())

        logits = torch.cat(batch_logits)
        if all_logits is None:
            all_logits = logits
            all_labels = torch.tensor(lbl_list)
        else:
            all_logits += logits

    all_logits /= len(tta_transforms)
    preds = all_logits.argmax(1)
    acc = 100.0 * preds.eq(all_labels).sum().item() / len(all_labels)

    # Per-class
    per_class = {}
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            per_class[EMOTIONS[c]] = 100.0 * preds[mask].eq(all_labels[mask]).sum().item() / mask.sum().item()
        else:
            per_class[EMOTIONS[c]] = 0.0

    return acc, per_class


# ========== MAIN ==========
def main():
    print("=" * 80)
    print("  UNIFIED LOCAL MODEL TESTER")
    print(f"  Device: {DEVICE}")
    print(f"  Test Dir: {TEST_DIR}")
    print("=" * 80)

    # Check dataset
    if not os.path.isdir(TEST_DIR):
        print(f"\nERROR: Test directory not found: {TEST_DIR}")
        sys.exit(1)

    # Count test samples
    total_samples = 0
    for d in range(1, 8):
        dd = os.path.join(TEST_DIR, str(d))
        if os.path.isdir(dd):
            total_samples += len([f for f in os.listdir(dd) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    print(f"\n  Test samples: {total_samples}")
    print()

    results = []

    for name, path, img_size, arch_type in MODELS_TO_TEST:
        print(f"\n{'='*60}")
        print(f"  Testing: {name}")
        print(f"  Path: {os.path.basename(path)}")
        print(f"  Resolution: {img_size}x{img_size} | Arch: {arch_type}")
        print(f"{'='*60}")

        if not os.path.exists(path):
            print(f"  ❌ FILE NOT FOUND: {path}")
            results.append((name, "MISSING", 0, 0, {}))
            continue

        # Load model
        t0 = time.time()
        try:
            if arch_type == "timm":
                model = load_model_timm(path)
                dataset_cls = RAFDBTestDatasetMapped  # Use mapped labels for timm models
            else:
                model = load_model_torchvision(path)
                dataset_cls = RAFDBTestDataset  # Use standard labels for torchvision models
            print(f"  ✅ Loaded in {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"  ❌ Load Error: {e}")
            results.append((name, "ERROR", 0, 0, {}))
            continue

        # Standard transform
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        std_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            norm
        ])

        # Standard evaluation
        print("  Running Standard Eval...", end="", flush=True)
        ds = dataset_cls(TEST_DIR, transform=std_tf)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
        std_acc, per_class_std = evaluate(model, dl)
        print(f" {std_acc:.2f}%")

        # TTA evaluation
        print("  Running TTA Eval...", end="", flush=True)
        tta_acc, per_class_tta = evaluate_tta(model, TEST_DIR, img_size, dataset_cls)
        print(f" {tta_acc:.2f}%")

        # Print per-class
        print(f"\n  {'Emotion':<12} {'Std':>8} {'TTA':>8}")
        print(f"  {'─'*30}")
        for e in EMOTIONS:
            s = per_class_std.get(e, 0)
            t = per_class_tta.get(e, 0)
            print(f"  {e:<12} {s:>7.1f}% {t:>7.1f}%")

        results.append((name, arch_type, std_acc, tta_acc, per_class_tta))

    # ========== SUMMARY TABLE ==========
    print("\n\n" + "=" * 80)
    print("  SUMMARY TABLE")
    print("=" * 80)
    print(f"  {'Model':<30} {'Arch':<12} {'Std Acc':>10} {'TTA Acc':>10}")
    print(f"  {'─'*65}")
    for name, arch, std, tta, _ in results:
        if arch in ("MISSING", "ERROR"):
            print(f"  {name:<30} {arch:<12} {'N/A':>10} {'N/A':>10}")
        else:
            print(f"  {name:<30} {arch:<12} {std:>9.2f}% {tta:>9.2f}%")
    print("=" * 80)

    # ========== 128x128 ENSEMBLE TEST ==========
    if HAS_TIMM:
        print("\n\n" + "=" * 80)
        print("  128x128 ENSEMBLE TEST (3-model logit averaging + TTA)")
        print("=" * 80)

        ensemble_models = []
        ensemble_entries = [m for m in MODELS_TO_TEST if m[3] == "timm" and "ensemble" in m[0] or "best_model_86" in m[0]]
        # Filter to only the 3 main ensemble components
        ensemble_paths = [
            r"C:\facial recogintion\trained model\best_model_acc_86.93_epoch_26 (1).pth",
            r"C:\facial recogintion\trained model\ensemble_seed123_acc_88.53_epoch_28 (1).pth",
            r"C:\facial recogintion\trained model\ensemble_seed456_acc_87.42_epoch_24 (1).pth",
        ]
        for p in ensemble_paths:
            if os.path.exists(p):
                try:
                    m = load_model_timm(p)
                    ensemble_models.append(m)
                    print(f"  ✅ Loaded: {os.path.basename(p)}")
                except Exception as e:
                    print(f"  ❌ Error loading {os.path.basename(p)}: {e}")

        if len(ensemble_models) == 3:
            norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

            # Ensemble standard
            std_tf_128 = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                norm
            ])
            ds = RAFDBTestDatasetMapped(TEST_DIR, transform=std_tf_128)
            dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

            correct, total = 0, 0
            with torch.no_grad():
                for imgs, lbls in dl:
                    imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
                    out = torch.zeros(imgs.size(0), NUM_CLASSES).to(DEVICE)
                    for m in ensemble_models:
                        out += m(imgs)
                    out /= len(ensemble_models)
                    correct += out.argmax(1).eq(lbls).sum().item()
                    total += lbls.size(0)
            ens_std = 100.0 * correct / total
            print(f"\n  Ensemble (avg):      {ens_std:.2f}%")

            # Ensemble + TTA (horizontal flip)
            correct, total = 0, 0
            with torch.no_grad():
                for imgs, lbls in dl:
                    imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
                    imgs_flip = torch.flip(imgs, [3])
                    out = torch.zeros(imgs.size(0), NUM_CLASSES).to(DEVICE)
                    for m in ensemble_models:
                        out += m(imgs)
                        out += m(imgs_flip)
                    out /= (len(ensemble_models) * 2)
                    correct += out.argmax(1).eq(lbls).sum().item()
                    total += lbls.size(0)
            ens_tta = 100.0 * correct / total
            print(f"  Ensemble + TTA:      {ens_tta:.2f}%")
            print(f"\n  🏆 Cloud Target: 88.62%")
        else:
            print(f"  ⚠️ Only {len(ensemble_models)}/3 ensemble models loaded. Skipping ensemble test.")

    print("\n\nDone!")


if __name__ == "__main__":
    main()
