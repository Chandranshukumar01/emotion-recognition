#!/usr/bin/env python3
"""
SOTA Training Script for RAF-DB Facial Emotion Recognition
===========================================================
Built with expert analysis of 10 prior training plans + 2026 SOTA research.

Key Features:
  - ASAM optimizer (Adaptive Sharpness-Aware Minimization)
  - Progressive unfreezing with Layer-wise Learning Rate Decay (LLRD=0.65)
  - RandAugment + Mixup + RandomErasing augmentation stack
  - Label smoothing (0.1) for noise robustness
  - Class-weight balancing for RAF-DB imbalance
  - Per-batch CSV logging for full training transparency
  - Cosine annealing with warm restarts scheduler
  - Mixed precision (AMP) for GTX 1060 6GB efficiency

Hardware: NVIDIA GTX 1060 6GB | 16GB RAM | SSD NVMe (C: drive)
Target:   88-92% accuracy on RAF-DB test set in ~3 hours

Usage:
  cd "C:\\facial recogintion"
  python sota_train_rafdb.py

Author: Expert-synthesized from 10 plans + 2026 SOTA research
"""

import os
import sys
import csv
import json
import math
import time
import random
import logging
from pathlib import Path
from datetime import datetime
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

# ============================================================
# CONFIGURATION — All SOTA 2026 parameters in one place
# ============================================================
CONFIG = {
    # === Paths (SSD NVMe — C: drive) ===
    "project_root": "/kaggle/working",
    "dataset_root": "/kaggle/working/dataset",
    "clean_manifest": "/kaggle/working/rafdb_fiqa_manifest.csv",
    "yolo_root": "/kaggle/working/yolo_images",
    "checkpoint_path": "/kaggle/working/ensemble_seed123_acc_88.53_epoch_28.pth",
    "output_dir": "/kaggle/working/training_output",
    "log_dir": "/kaggle/working/logs",

    # === Model ===
    "backbone": "convnext_tiny",
    "num_classes": 7,
    "input_size": 224,

    # === RAF-DB class mapping (folder number → emotion) ===
    "class_names": ["surprise", "fear", "disgust", "happy", "sad", "angry", "neutral"],
    # Folder 1=surprise, 2=fear, 3=disgust, 4=happy, 5=sad, 6=angry, 7=neutral

    # === Training ===
    "epochs": 50,
    "batch_size": 32,          # Kaggle T4 has 16GB VRAM
    "num_workers": 2,          # Kaggle typically has 2 CPUs
    "pin_memory": True,
    "val_split": 0.1,          # 10% of train for validation

    # === Optimizer: ASAM(AdamW) — 2026 best practice ===
    "base_lr": 1e-3,
    "weight_decay": 0.01,
    "sam_rho": 0.05,           # ASAM perturbation radius

    # === Layer-wise Learning Rate Decay (LLRD) ===
    "llrd_factor": 0.65,       # ConvNeXt V2 recommended

    # === Scheduler ===
    "warmup_epochs": 5,
    "scheduler": "cosine_warm_restarts",
    "T_0": 10,
    "T_mult": 2,

    # === Progressive Unfreezing Schedule ===
    "unfreeze_schedule": {
        0:  "head",             # Epochs 1-5:  classifier only
        5:  "stage34",          # Epochs 6-15: stages 3-4 + head
        15: "stage234",         # Epochs 16-30: stages 2-4 + head
        30: "full",             # Epochs 31-50: everything
    },

    # === Augmentation (2026 SOTA stack) ===
    "rand_augment_n": 2,
    "rand_augment_m": 9,
    "random_erasing_p": 0.25,
    "mixup_alpha": 0.2,
    "label_smoothing": 0.1,

    # === Noise Handling ===
    "use_class_weights": True,
    "early_stopping_patience": 12,

    # === Hardware ===
    "use_amp": True,           # Mixed precision for 1060
    "seed": 42,
}

# ============================================================
# LOGGING SETUP
# ============================================================
def setup_logging(config):
    """Setup dual logging: console + file."""
    log_dir = Path(config["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"sota_train_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding='utf-8'),
        ]
    )
    return logging.getLogger(__name__), timestamp


# ============================================================
# REPRODUCIBILITY
# ============================================================
def set_seed(seed):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATASET
# ============================================================
class RAFDBDataset(Dataset):
    """RAF-DB dataset loader. Folders 1-7 → 7 emotion classes."""

    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = Path(root_dir) / split
        self.transform = transform
        self.samples = []  # (path, label)

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset split not found: {self.root_dir}")

        for class_idx in range(1, 8):  # Folders 1-7
            class_dir = self.root_dir / str(class_idx)
            if class_dir.exists():
                for img_path in sorted(class_dir.iterdir()):
                    if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
                        self.samples.append((str(img_path), class_idx - 1))  # 0-indexed

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found in {self.root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_class_counts(self):
        """Return per-class sample counts."""
        counts = Counter(label for _, label in self.samples)
        return [counts.get(i, 0) for i in range(7)]


# ============================================================
# AUGMENTATION
# ============================================================
def get_train_transform(config):
    """SOTA 2026 augmentation: RandAugment + RandomErasing."""
    return transforms.Compose([
        transforms.Resize((config["input_size"], config["input_size"])),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        transforms.RandAugment(
            num_ops=config["rand_augment_n"],
            magnitude=config["rand_augment_m"],
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=config["random_erasing_p"], scale=(0.02, 0.1)),
    ])


def get_val_transform(config):
    """Clean validation transform — no augmentation."""
    return transforms.Compose([
        transforms.Resize((config["input_size"], config["input_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ============================================================
# MIXUP
# ============================================================
def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation: blend two random samples."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss: weighted combination of two targets."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================
# ASAM OPTIMIZER (Adaptive Sharpness-Aware Minimization)
# ============================================================
class ASAM:
    """
    Adaptive SAM — scale-invariant perturbation for flat minima.
    Reference: Kwon et al., ICML 2021 "ASAM: Adaptive Sharpness-Aware Minimization"
    """

    def __init__(self, optimizer, model, rho=0.05):
        self.optimizer = optimizer
        self.model = model
        self.rho = rho
        self.state = {}

    @torch.no_grad()
    def _grad_norm(self):
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p.data) + 1e-12) * p.grad).norm(p=2)
                for group in self.optimizer.param_groups
                for p in group["params"]
                if p.grad is not None
            ])
        )
        return norm

    @torch.no_grad()
    def ascent_step(self):
        """First step: perturb weights to find adversarial point."""
        grad_norm = self._grad_norm()
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                # Adaptive scaling: element-wise scale by |w|
                scale = torch.abs(p.data) + 1e-12
                e_w = scale * p.grad / (grad_norm + 1e-12) * self.rho
                p.add_(e_w)
                self.state[p] = e_w

    @torch.no_grad()
    def descent_step(self):
        """Second step: revert perturbation and take actual gradient step."""
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p in self.state:
                    p.sub_(self.state[p])  # Revert perturbation
        self.optimizer.step()
        self.state = {}

    def zero_grad(self):
        self.optimizer.zero_grad()


# ============================================================
# PROGRESSIVE UNFREEZING + LLRD
# ============================================================
def get_parameter_groups(model, config, phase="head"):
    """
    Create parameter groups with Layer-wise Learning Rate Decay.
    ConvNeXt structure: features.0-7 (stages 0-3) + classifier
    """
    base_lr = config["base_lr"]
    llrd = config["llrd_factor"]
    wd = config["weight_decay"]

    # ConvNeXt-Tiny stage mapping:
    # features.0-1 → Stage 1 (stem + first block)
    # features.2-3 → Stage 2
    # features.4-5 → Stage 3
    # features.6-7 → Stage 4
    # classifier    → Head

    param_groups = []

    if phase == "head":
        # Only classifier head trainable
        for name, param in model.named_parameters():
            if "classifier" in name:
                param.requires_grad = True
                param_groups.append({"params": [param], "lr": base_lr, "weight_decay": wd})
            else:
                param.requires_grad = False

    elif phase == "stage34":
        for name, param in model.named_parameters():
            if "classifier" in name:
                param.requires_grad = True
                param_groups.append({"params": [param], "lr": base_lr, "weight_decay": wd})
            elif "features.6" in name or "features.7" in name:  # Stage 4
                param.requires_grad = True
                param_groups.append({"params": [param], "lr": base_lr * llrd, "weight_decay": wd})
            elif "features.4" in name or "features.5" in name:  # Stage 3
                param.requires_grad = True
                param_groups.append({"params": [param], "lr": base_lr * (llrd ** 2), "weight_decay": wd})
            else:
                param.requires_grad = False

    elif phase == "stage234":
        for name, param in model.named_parameters():
            if "classifier" in name:
                param.requires_grad = True
                param_groups.append({"params": [param], "lr": base_lr * 0.1, "weight_decay": wd})
            elif "features.6" in name or "features.7" in name:
                param.requires_grad = True
                param_groups.append({"params": [param], "lr": base_lr * 0.1 * llrd, "weight_decay": wd})
            elif "features.4" in name or "features.5" in name:
                param.requires_grad = True
                param_groups.append({"params": [param], "lr": base_lr * 0.1 * (llrd ** 2), "weight_decay": wd})
            elif "features.2" in name or "features.3" in name:
                param.requires_grad = True
                param_groups.append({"params": [param], "lr": base_lr * 0.1 * (llrd ** 3), "weight_decay": wd})
            else:
                param.requires_grad = False

    elif phase == "full":
        for name, param in model.named_parameters():
            param.requires_grad = True
            if "classifier" in name:
                param_groups.append({"params": [param], "lr": base_lr * 0.05, "weight_decay": wd})
            elif "features.6" in name or "features.7" in name:
                param_groups.append({"params": [param], "lr": base_lr * 0.05 * llrd, "weight_decay": wd})
            elif "features.4" in name or "features.5" in name:
                param_groups.append({"params": [param], "lr": base_lr * 0.05 * (llrd ** 2), "weight_decay": wd})
            elif "features.2" in name or "features.3" in name:
                param_groups.append({"params": [param], "lr": base_lr * 0.05 * (llrd ** 3), "weight_decay": wd})
            else:  # features.0-1 (stem)
                param_groups.append({"params": [param], "lr": base_lr * 0.05 * (llrd ** 4), "weight_decay": wd})

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return param_groups, trainable, total


# ============================================================
# WARMUP + COSINE SCHEDULER
# ============================================================
class WarmupCosineScheduler:
    """Linear warmup followed by CosineAnnealingWarmRestarts."""

    def __init__(self, optimizer, warmup_epochs, T_0, T_mult, total_epochs):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=T_0, T_mult=T_mult
        )
        self.total_epochs = total_epochs
        self.current_epoch = 0

    def step(self, epoch=None):
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1

        if self.current_epoch < self.warmup_epochs:
            # Linear warmup
            factor = (self.current_epoch + 1) / self.warmup_epochs
            for i, group in enumerate(self.optimizer.param_groups):
                group['lr'] = self.base_lrs[i] * factor
        else:
            self.cosine.step(self.current_epoch - self.warmup_epochs)

    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]


# ============================================================
# BATCH LOGGER (CSV)
# ============================================================
class BatchLogger:
    """Per-batch CSV logging for full training transparency."""

    def __init__(self, log_dir, timestamp):
        self.csv_path = Path(log_dir) / f"batch_log_{timestamp}.csv"
        self.epoch_csv = Path(log_dir) / f"epoch_log_{timestamp}.csv"

        # Batch log
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "batch", "loss", "accuracy", "lr",
                "phase", "trainable_params", "timestamp"
            ])

        # Epoch summary log
        with open(self.epoch_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                "lr", "phase", "trainable_params", "best_val_acc",
                "epoch_time_sec", "timestamp"
            ])

    def log_batch(self, epoch, batch, loss, acc, lr, phase, trainable):
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, batch, f"{loss:.6f}", f"{acc:.4f}", f"{lr:.8f}",
                phase, trainable, datetime.now().isoformat()
            ])

    def log_epoch(self, epoch, t_loss, t_acc, v_loss, v_acc, lr, phase, trainable, best, time_s):
        with open(self.epoch_csv, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, f"{t_loss:.6f}", f"{t_acc:.4f}",
                f"{v_loss:.6f}", f"{v_acc:.4f}", f"{lr:.8f}",
                phase, trainable, f"{best:.4f}",
                f"{time_s:.1f}", datetime.now().isoformat()
            ])


# ============================================================
# MODEL BUILDER
# ============================================================
def build_model(config, device, logger):
    """Build ConvNeXt-Tiny and load best available checkpoint."""

    # Create model with ImageNet pretrained backbone
    model = models.convnext_tiny(weights='IMAGENET1K_V1')
    # Replace head for 7-class RAF-DB
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, config["num_classes"])
    logger.info(f"Built ConvNeXt-Tiny with {config['num_classes']}-class head (in_features={in_features})")

    # Try loading Colab checkpoint backbone
    ckpt_path = Path(config["checkpoint_path"])
    if ckpt_path.exists():
        logger.info(f"Loading Colab checkpoint: {ckpt_path.name}")
        checkpoint = torch.load(str(ckpt_path), map_location='cpu', weights_only=True)
        state_dict = checkpoint.get('model_state_dict', checkpoint)

        # Adapt key names if needed (handle 'backbone.' prefix)
        adapted = {}
        for k, v in state_dict.items():
            new_key = k.replace("backbone.", "") if k.startswith("backbone.") else k
            adapted[new_key] = v

        # Load compatible weights (skip mismatched classifier)
        missing, unexpected = model.load_state_dict(adapted, strict=False)
        logger.info(f"  Loaded backbone: {len(adapted) - len(missing)} params matched")
        if missing:
            logger.info(f"  New/initialized params: {len(missing)} (expected for new head)")
        if unexpected:
            logger.info(f"  Skipped incompatible: {len(unexpected)} params")
    else:
        logger.warning(f"Checkpoint not found: {ckpt_path}. Using ImageNet pretrained only.")

    model = model.to(device)
    return model


# ============================================================
# CLASS WEIGHTS (handle RAF-DB imbalance)
# ============================================================
def compute_class_weights(dataset, device, logger):
    """Compute inverse-frequency class weights for loss balancing."""
    counts = dataset.get_class_counts()
    total = sum(counts)
    weights = [total / (len(counts) * c) if c > 0 else 0.0 for c in counts]

    # Normalize so mean weight = 1.0
    mean_w = sum(weights) / len(weights)
    weights = [w / mean_w for w in weights]

    logger.info(f"Class distribution: {counts}")
    logger.info(f"Class weights: {[f'{w:.3f}' for w in weights]}")

    return torch.tensor(weights, dtype=torch.float32).to(device)


# ============================================================
# TRAIN ONE EPOCH
# ============================================================
def train_one_epoch(model, loader, criterion, asam, scaler, device, config, epoch,
                    phase, trainable, batch_logger, logger):
    """Train for one epoch with ASAM + Mixup + AMP."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    use_mixup = config["mixup_alpha"] > 0

    pbar = tqdm(loader, desc=f"  Train E{epoch+1}", leave=False, ncols=100)
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)

        # === ASAM Step 1: Compute loss, get gradients for perturbation ===
        asam.zero_grad()

        if use_mixup and random.random() < 0.5:
            images, targets_a, targets_b, lam = mixup_data(images, labels, config["mixup_alpha"])
            with torch.amp.autocast('cuda', enabled=config["use_amp"]):
                outputs = model(images)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
        else:
            with torch.amp.autocast('cuda', enabled=config["use_amp"]):
                outputs = model(images)
                loss = criterion(outputs, labels)
            lam = 1.0

        # Backward pass 1 — plain (no scaler) for ASAM ascent direction
        loss.backward()
        asam.ascent_step()  # Perturb weights to adversarial point

        # === ASAM Step 2: Compute loss at perturbed point, descend ===
        asam.zero_grad()
        if use_mixup and lam < 1.0:
            with torch.amp.autocast('cuda', enabled=config["use_amp"]):
                outputs2 = model(images)
                loss2 = mixup_criterion(criterion, outputs2, targets_a, targets_b, lam)
        else:
            with torch.amp.autocast('cuda', enabled=config["use_amp"]):
                outputs2 = model(images)
                loss2 = criterion(outputs2, labels)

        # Backward pass 2 — use scaler for the actual optimizer step
        scaler.scale(loss2).backward()
        scaler.unscale_(asam.optimizer)
        asam.descent_step()  # Revert perturbation + gradient step
        scaler.update()

        # Track metrics
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        batch_acc = correct / total
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100*batch_acc:.1f}%")

        # Log every 10 batches
        if (batch_idx + 1) % 10 == 0:
            lr = asam.optimizer.param_groups[0]['lr']
            batch_logger.log_batch(epoch+1, batch_idx+1, loss.item(), batch_acc, lr, phase, trainable)

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


# ============================================================
# VALIDATE
# ============================================================
@torch.no_grad()
def validate(model, loader, criterion, device, config):
    """Validate on held-out set."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    per_class_correct = [0] * config["num_classes"]
    per_class_total = [0] * config["num_classes"]

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.amp.autocast('cuda', enabled=config["use_amp"]):
            outputs = model(images)
            loss = criterion(outputs, labels)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        for i in range(labels.size(0)):
            label = labels[i].item()
            per_class_total[label] += 1
            if predicted[i] == label:
                per_class_correct[label] += 1

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    per_class_acc = [
        100.0 * per_class_correct[i] / max(per_class_total[i], 1)
        for i in range(config["num_classes"])
    ]
    return avg_loss, accuracy, per_class_acc


# ============================================================
# MAIN TRAINING LOOP
# ============================================================
def train(config):
    """Full SOTA training pipeline."""

    # Setup
    logger, timestamp = setup_logging(config)
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 70)
    logger.info("  SOTA RAF-DB Training — Expert-Synthesized 2026 Protocol")
    logger.info("=" * 70)
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    logger.info(f"Timestamp: {timestamp}")
    logger.info(f"Config: {json.dumps({k: str(v) for k, v in config.items()}, indent=2)}")

    # Output directory
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize batch logger
    batch_logger = BatchLogger(config["log_dir"], timestamp)

    # ---- DATA ----
    logger.info("\n--- Loading RAF-DB Dataset ---")
    train_transform = get_train_transform(config)
    val_transform = get_val_transform(config)

    full_train_dataset = RAFDBDataset(config["dataset_root"], split="train_enhanced", transform=train_transform)
    test_dataset = RAFDBDataset(config["dataset_root"], split="test", transform=val_transform)

    # Split train into train + val (90/10)
    total_train = len(full_train_dataset)
    val_size = int(total_train * config["val_split"])
    train_size = total_train - val_size
    train_dataset, val_dataset_raw = torch.utils.data.random_split(
        full_train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(config["seed"])
    )

    # Val subset uses clean transform
    val_dataset_clean = RAFDBDataset(config["dataset_root"], split="train_enhanced", transform=val_transform)
    val_indices = val_dataset_raw.indices
    val_dataset = torch.utils.data.Subset(val_dataset_clean, val_indices)

    logger.info(f"  Total train: {total_train} → Train: {train_size}, Val: {val_size}")
    logger.info(f"  Test: {len(test_dataset)}")

    # Class weights
    class_weights = compute_class_weights(full_train_dataset, device, logger) if config["use_class_weights"] else None

    # DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=config["batch_size"], shuffle=True,
        num_workers=config["num_workers"], pin_memory=config["pin_memory"],
        drop_last=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["batch_size"], shuffle=False,
        num_workers=config["num_workers"], pin_memory=config["pin_memory"],
        persistent_workers=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config["batch_size"], shuffle=False,
        num_workers=config["num_workers"], pin_memory=config["pin_memory"],
    )

    # ---- MODEL ----
    logger.info("\n--- Building Model ---")
    model = build_model(config, device, logger)

    # ---- CRITERION ----
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=config["label_smoothing"],
    )

    # ---- AMP Scaler ----
    scaler = torch.amp.GradScaler('cuda', enabled=config["use_amp"])

    # ---- TRAINING LOOP ----
    logger.info("\n--- Starting 50-Epoch SOTA Training ---")
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    current_phase = "head"

    for epoch in range(config["epochs"]):
        epoch_start = time.time()

        # Check if we need to switch unfreezing phase
        if epoch in config["unfreeze_schedule"]:
            new_phase = config["unfreeze_schedule"][epoch]
            if new_phase != current_phase:
                current_phase = new_phase
                logger.info(f"\n{'='*50}")
                logger.info(f"  PHASE CHANGE → {current_phase.upper()} (epoch {epoch+1})")
                logger.info(f"{'='*50}")

                # Rebuild optimizer with new parameter groups
                param_groups, trainable, total = get_parameter_groups(model, config, current_phase)
                optimizer = torch.optim.AdamW(param_groups)
                asam = ASAM(optimizer, model, rho=config["sam_rho"])
                scheduler = WarmupCosineScheduler(
                    optimizer,
                    warmup_epochs=config["warmup_epochs"] if epoch == 0 else 2,
                    T_0=config["T_0"], T_mult=config["T_mult"],
                    total_epochs=config["epochs"]
                )
                logger.info(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

        # Ensure optimizer exists on first epoch
        if epoch == 0 and current_phase == "head":
            param_groups, trainable, total = get_parameter_groups(model, config, "head")
            optimizer = torch.optim.AdamW(param_groups)
            asam = ASAM(optimizer, model, rho=config["sam_rho"])
            scheduler = WarmupCosineScheduler(
                optimizer,
                warmup_epochs=config["warmup_epochs"],
                T_0=config["T_0"], T_mult=config["T_mult"],
                total_epochs=config["epochs"]
            )
            logger.info(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, asam, scaler, device, config,
            epoch, current_phase, trainable, batch_logger, logger
        )

        # Validate
        val_loss, val_acc, per_class_acc = validate(model, val_loader, criterion, device, config)

        # Step scheduler
        scheduler.step(epoch)
        current_lr = scheduler.get_last_lr()[0]

        epoch_time = time.time() - epoch_start

        # Log epoch
        logger.info(
            f"Epoch [{epoch+1:2d}/{config['epochs']}] "
            f"| Phase: {current_phase:8s} "
            f"| Train: {train_acc:.2f}% (loss={train_loss:.4f}) "
            f"| Val: {val_acc:.2f}% (loss={val_loss:.4f}) "
            f"| LR: {current_lr:.6f} "
            f"| Time: {epoch_time:.0f}s"
        )

        # Per-class accuracy every 5 epochs
        if (epoch + 1) % 5 == 0:
            class_names = config["class_names"]
            logger.info("  Per-class accuracy:")
            for i, (name, acc) in enumerate(zip(class_names, per_class_acc)):
                logger.info(f"    {name:10s}: {acc:.1f}%")

        batch_logger.log_epoch(
            epoch+1, train_loss, train_acc/100, val_loss, val_acc/100,
            current_lr, current_phase, trainable, best_val_acc/100, epoch_time
        )

        # Save per-epoch checkpoint (Kaggle cloud safety)
        epoch_ckpt_path = output_dir / f"sota_rafdb_epoch{epoch+1:02d}_{timestamp}.pth"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "train_acc": train_acc,
            "phase": current_phase,
        }, epoch_ckpt_path)
        logger.info(f"  Saved epoch checkpoint: {epoch_ckpt_path.name}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0

            best_path = output_dir / f"sota_rafdb_best_{timestamp}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "train_acc": train_acc,
                "per_class_acc": per_class_acc,
                "class_names": config["class_names"],
                "config": {k: str(v) for k, v in config.items()},
                "phase": current_phase,
                "timestamp": timestamp,
            }, str(best_path))
            logger.info(f"  ★ New best model saved: val_acc={val_acc:.2f}% (epoch {epoch+1})")
        else:
            patience_counter += 1

        # Save periodic checkpoints
        if (epoch + 1) % 10 == 0:
            ckpt_path = output_dir / f"sota_rafdb_e{epoch+1}_{timestamp}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "phase": current_phase,
            }, str(ckpt_path))

        # Early stopping
        if patience_counter >= config["early_stopping_patience"]:
            logger.info(f"\n⚠️  Early stopping triggered at epoch {epoch+1} (patience={config['early_stopping_patience']})")
            break

    # ---- FINAL EVALUATION ON TEST SET ----
    logger.info("\n" + "=" * 70)
    logger.info("  FINAL EVALUATION ON RAF-DB TEST SET (3,068 images)")
    logger.info("=" * 70)

    # Load best model
    best_ckpt = torch.load(str(best_path), map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_loss, test_acc, test_per_class = validate(model, test_loader, criterion, device, config)

    logger.info(f"\n  ★ TEST ACCURACY: {test_acc:.2f}%")
    logger.info(f"  Best val accuracy: {best_val_acc:.2f}% (epoch {best_epoch})")
    logger.info(f"\n  Per-class test accuracy:")
    for name, acc in zip(config["class_names"], test_per_class):
        bar = "█" * int(acc / 2) + "░" * (50 - int(acc / 2))
        logger.info(f"    {name:10s}: {acc:5.1f}% |{bar}|")

    # Save final results
    results = {
        "test_accuracy": test_acc,
        "best_val_accuracy": best_val_acc,
        "best_epoch": best_epoch,
        "per_class_test_accuracy": {
            name: acc for name, acc in zip(config["class_names"], test_per_class)
        },
        "total_epochs_trained": epoch + 1,
        "training_time_estimate": f"{(time.time() - epoch_start) * (epoch+1) / 3600:.1f} hours",
        "config": {k: str(v) for k, v in config.items()},
        "timestamp": timestamp,
    }

    results_path = output_dir / f"sota_results_{timestamp}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"\n  Results saved to: {results_path}")
    logger.info(f"  Best model: {best_path}")
    logger.info(f"  Batch log: {batch_logger.csv_path}")
    logger.info(f"  Epoch log: {batch_logger.epoch_csv}")
    logger.info("\n" + "=" * 70)
    logger.info("  TRAINING COMPLETE")
    logger.info("=" * 70)

    return test_acc, best_val_acc


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SOTA RAF-DB Training (Expert 2026)")
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"], help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"], help="Batch size")
    parser.add_argument("--lr", type=float, default=CONFIG["base_lr"], help="Base learning rate")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    parser.add_argument("--no-mixup", action="store_true", help="Disable mixup augmentation")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    # Override config with CLI args
    CONFIG["epochs"] = args.epochs
    CONFIG["batch_size"] = args.batch_size
    CONFIG["base_lr"] = args.lr
    if args.no_amp:
        CONFIG["use_amp"] = False
    if args.no_mixup:
        CONFIG["mixup_alpha"] = 0.0

    test_acc, val_acc = train(CONFIG)

    print(f"\n✅ Final Test Accuracy: {test_acc:.2f}%")
    print(f"✅ Best Val Accuracy:  {val_acc:.2f}%")
