#!/usr/bin/env python3
"""
SOTA Training v9 — RAF-DB Facial Emotion Recognition (SAFE EXPERT)
==================================================================
Based on the PROVEN v7 template (83.83% TTA) with 3 safe upgrades:

UPGRADES FROM v7:
  1. TrivialAugmentWide (replaces RandAugment — proven better for FER)
  2. Gradient Accumulation x2 (effective batch=256, no extra GPU RAM)
  3. SWA for final 10 epochs (free +0.3-0.5% accuracy)
  4. 40 epochs (was 20) — gives SWA time + more convergence

UNCHANGED FROM v7 (proven safe):
  - No SE-block (v8 failed because of this)
  - Focal gamma=2.0 (v8's 3.0 collapsed Happy to 0%)
  - EMA per-batch (v7's working implementation)
  - Checkpoint: missing=0, unexpected=0
  - Full TTA, per-class logging, CSV, JSON, top-3 checkpoints

Hardware: Kaggle (30GB RAM, 2×T4 15GB each, 12hr max)
Runtime Estimate: ~10.5 hours (40 epochs × ~16min/epoch)
"""

# === CELL 1: IMPORTS & CONFIG ===
import os, sys, csv, copy, json, math, time, random, logging, zipfile, gc
from pathlib import Path
from datetime import datetime
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torchvision import transforms, models
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

CONFIG = {
    "project_root": "/kaggle/working",
    "dataset_root": "/kaggle/working/dataset",
    "checkpoint_path": "",
    "output_dir": "/kaggle/working/training_output_v9",
    "log_dir": "/kaggle/working/logs_v9",

    "backbone": "convnext_tiny",
    "num_classes": 7,
    "input_size": 224,
    "use_se_block": False,  # CRITICAL: No SE-block (v8 failure root cause)

    "class_names": ["surprise", "fear", "disgust", "happy", "sad", "angry", "neutral"],

    # === v9 changes from v7 ===
    "epochs": 25,  # 7-hour sprint           # Maxed for 12hr limit (44×16min=11.7hrs)
    "batch_size": 128,
    "accum_steps": 2,       # NEW: gradient accumulation (effective batch=256)
    "num_workers": 4,
    "pin_memory": True,
    "val_split": 0.1,

    "base_lr": 2e-5,  # Micro LR for 84.71% fine-tuning
    "weight_decay": 0.05,

    "warmup_epochs": 1,
    "T_0": 5,
    "T_mult": 2,

    # Extended schedule for 40 epochs
    "unfreeze_schedule": { 0: "full" },

    # === SWA (NEW in v9) ===
    "use_swa": True,
    "swa_start": 14,  # Final 11 epochs        # final 10 epochs (34-44)
    "swa_lr": 5e-6,

    # === Augmentation ===
    "use_trivial_augment": True,  # NEW: replaces RandAugment
    "random_erasing_p": 0.25,
    "mixup_alpha": 0.2,          # Same as v7 (v8's 0.4 was too strong)
    "cutmix_alpha": 1.0,
    "cutmix_prob": 0.5,
    "label_smoothing": 0.0,

    "loss_type": "focal",
    "focal_gamma": 2.0,     # Same as v7 (v8's 3.0 collapsed Happy to 0%)
    "use_class_weights": True,

    "use_ema": True,
    "ema_decay": 0.995,      # Same as v7

    "use_weighted_sampler": True,
    "tta_augmentations": 5,

    "early_stopping_patience": 30,  # Never stop early  # Max patience — use all GPU time
    "use_amp": True,
    "seed": 42,
    "use_data_parallel": True,
}

print("✅ Cell 1: Config loaded")


# === CELL 2: CORE COMPONENTS ===

def setup_logging(config):
    log_dir = Path(config["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"train_v11_{timestamp}.log"
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding='utf-8'),
        ]
    )
    return logging.getLogger("v9"), timestamp


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class RAFDBDataset(Dataset):
    """RAF-DB loader. Folders 1-7 → 7 emotion classes."""
    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = Path(root_dir) / split
        self.transform = transform
        self.samples = []

        if not self.root_dir.exists():
            for alt in [split, "train_enhanced", "train_aligned"]:
                alt_path = Path(root_dir) / alt
                if alt_path.exists():
                    self.root_dir = alt_path
                    break
            else:
                raise FileNotFoundError(f"No split found: {self.root_dir}")

        for class_idx in range(1, 8):
            class_dir = self.root_dir / str(class_idx)
            if class_dir.exists():
                for img_path in sorted(class_dir.iterdir()):
                    if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
                        self.samples.append((str(img_path), class_idx - 1))

        if not self.samples:
            raise RuntimeError(f"No images found in {self.root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_class_counts(self):
        counts = Counter(label for _, label in self.samples)
        return [counts.get(i, 0) for i in range(7)]

    def get_labels(self):
        return [label for _, label in self.samples]


def get_train_transform(config):
    # v9: TrivialAugmentWide replaces RandAugment
    return transforms.Compose([
        transforms.Resize((config["input_size"], config["input_size"])),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        transforms.TrivialAugmentWide(),  # v9 upgrade
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=config["random_erasing_p"], scale=(0.02, 0.1)),
    ])


def get_val_transform(config):
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config["input_size"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


print("✅ Cell 2: Core components loaded")


# === CELL 3: LOSS, ATTENTION, AUGMENTATION ===

class FocalLoss(nn.Module):
    """Focal Loss — forces FP32 for AMP stability."""
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer('alpha', alpha.float())
        else:
            self.alpha = None

    def forward(self, inputs, targets):
        inputs = inputs.float()
        ce_loss = F.cross_entropy(
            inputs, targets, weight=self.alpha,
            label_smoothing=self.label_smoothing, reduction='none'
        )
        pt = torch.exp(-ce_loss)
        return (((1 - pt) ** self.gamma) * ce_loss).mean()


class EMAModel:
    """Exponential Moving Average of model weights."""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(p.data, alpha=1 - self.decay)
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)

    def state_dict(self):
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict):
        self.ema_model.load_state_dict(state_dict)


def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w, cut_h = max(1, int(W * cut_rat)), max(1, int(H * cut_rat))
    cx, cy = np.random.randint(W), np.random.randint(H)
    bbx1 = max(0, cx - cut_w // 2)
    bby1 = max(0, cy - cut_h // 2)
    bbx2 = min(W, cx + cut_w // 2)
    bby2 = min(H, cy + cut_h // 2)
    x_clone = x.clone()
    x_clone[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    return x_clone, y, y[index], lam


def mixed_augment(x, y, config):
    cutmix_p = config.get("cutmix_prob", 0.5)
    r = random.random()
    if r < 0.25:
        return x.clone(), y, y, 1.0
    elif r < 0.25 + cutmix_p * 0.75:
        return cutmix_data(x, y, config["cutmix_alpha"])
    else:
        return mixup_data(x, y, config["mixup_alpha"])


def mix_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


print("✅ Cell 3: Loss, augmentation loaded")


# === CELL 4: SAM REMOVED ===
print("✅ Cell 4: SAM disabled (incompatible with AMP on T4), using AdamW")


# === CELL 5: UNFREEZING & SCHEDULER ===

def get_parameter_groups(model, config, phase="head"):
    base_lr = config["base_lr"]
    wd = config["weight_decay"]
    named_params = [(name.replace("module.", ""), param) for name, param in model.named_parameters()]
    lr_buckets = {}

    if phase == "head":
        for cn, p in named_params:
            if "classifier" in cn:
                p.requires_grad = True
                lr_buckets.setdefault(base_lr, []).append(p)
            else:
                p.requires_grad = False

    elif phase == "stage34":
        for cn, p in named_params:
            if "classifier" in cn:
                p.requires_grad = True
                lr_buckets.setdefault(base_lr, []).append(p)
            elif "features.6" in cn or "features.7" in cn:
                p.requires_grad = True
                lr_buckets.setdefault(1e-4, []).append(p)
            elif "features.4" in cn or "features.5" in cn:
                p.requires_grad = True
                lr_buckets.setdefault(5e-5, []).append(p)
            else:
                p.requires_grad = False

    elif phase == "stage234":
        for cn, p in named_params:
            if "classifier" in cn:
                p.requires_grad = True
                lr_buckets.setdefault(5e-5, []).append(p)
            elif "features.6" in cn or "features.7" in cn:
                p.requires_grad = True
                lr_buckets.setdefault(2e-5, []).append(p)
            elif "features.4" in cn or "features.5" in cn:
                p.requires_grad = True
                lr_buckets.setdefault(1e-5, []).append(p)
            elif "features.2" in cn or "features.3" in cn:
                p.requires_grad = True
                lr_buckets.setdefault(5e-6, []).append(p)
            else:
                p.requires_grad = False

    elif phase == "full":
        for cn, p in named_params:
            p.requires_grad = True
            if "classifier" in cn:
                lr_buckets.setdefault(1e-5, []).append(p)
            elif "features.6" in cn or "features.7" in cn:
                lr_buckets.setdefault(5e-6, []).append(p)
            elif "features.4" in cn or "features.5" in cn:
                lr_buckets.setdefault(2e-6, []).append(p)
            elif "features.2" in cn or "features.3" in cn:
                lr_buckets.setdefault(1e-6, []).append(p)
            else:
                lr_buckets.setdefault(5e-7, []).append(p)

    param_groups = [{"params": params, "lr": lr, "weight_decay": wd} for lr, params in lr_buckets.items()]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return param_groups, trainable, total


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, T_0, T_mult, total_epochs):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lrs = [g['lr'] for g in optimizer.param_groups]
        self.cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=T_mult)
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            factor = self.current_epoch / max(self.warmup_epochs, 1)
            for i, g in enumerate(self.optimizer.param_groups):
                g['lr'] = self.base_lrs[i] * factor
        else:
            self.cosine.step(self.current_epoch - self.warmup_epochs - 1)

    def get_last_lr(self):
        return [g['lr'] for g in self.optimizer.param_groups]


class EpochLogger:
    def __init__(self, log_dir, timestamp):
        self.epoch_csv = Path(log_dir) / f"epoch_log_{timestamp}.csv"
        with open(self.epoch_csv, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([
                "epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                "ema_val_acc", "lr", "phase", "trainable", "best_val", "time_s"
            ])

    def log(self, epoch, tl, ta, vl, va, ea, lr, ph, tr, best, ts):
        with open(self.epoch_csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([
                epoch, f"{tl:.6f}", f"{ta:.4f}", f"{vl:.6f}", f"{va:.4f}",
                f"{ea:.4f}", f"{lr:.8f}", ph, tr, f"{best:.4f}", f"{ts:.1f}"
            ])


print("✅ Cell 5: Unfreezing & scheduler loaded")


# === CELL 6: MODEL BUILDER ===

def build_model(config, device, logger):
    backbone = config["backbone"]
    if backbone == "convnext_base":
        model = models.convnext_base(weights='IMAGENET1K_V1')
    elif backbone == "convnext_small":
        model = models.convnext_small(weights='IMAGENET1K_V1')
    else:
        model = models.convnext_tiny(weights='IMAGENET1K_V1')

    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, config["num_classes"])
    logger.info(f"{backbone}: {config['num_classes']}-class head (in={in_features})")

    # Auto-load checkpoint
    ckpt_path = config.get("checkpoint_path", "")
    if ckpt_path and Path(ckpt_path).exists():
        _load_ckpt(model, ckpt_path, logger)
    else:
        found = False
        for d in ["/kaggle/input", "/kaggle/working"]:
            if not Path(d).exists():
                continue
            for pth in Path(d).rglob("*.pth"):
                if "acc" in pth.name and pth.stat().st_size > 10e6:
                    _load_ckpt(model, str(pth), logger)
                    found = True
                    break
            if found:
                break
        if not found:
            logger.warning("CRITICAL: No checkpoint found! Ensure the dataset is mounted.")

    model = model.to(device)
    if config["use_data_parallel"] and torch.cuda.device_count() > 1:
        logger.info(f"Using DataParallel on {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    return model


def setup_teacher(config, device, logger):
    """Loads a completely frozen copy of the base model as a teacher."""
    teacher = build_model(config, device, logger)
    for param in teacher.parameters():
        param.requires_grad = False
    teacher.eval()
    logger.info("  Teacher model: frozen copy of checkpoint (for self-distillation)")
    return teacher


def _load_ckpt(model, path, logger):
    logger.info(f"Loading checkpoint: {path}")
    try:
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        sd = ckpt.get('model_state_dict', ckpt)
        adapted = {}
        for k, v in sd.items():
            nk = k
            for pfx in ["backbone.", "module.", "model."]:
                if nk.startswith(pfx):
                    nk = nk[len(pfx):]
            adapted[nk] = v
        missing, unexpected = model.load_state_dict(adapted, strict=False)
        logger.info(f"  OK: missing={len(missing)}, unexpected={len(unexpected)}")
    except Exception as e:
        logger.warning(f"  Failed: {e}")


print("✅ Cell 6: Model builder loaded")


# === CELL 7: TRAINING & VALIDATION LOOPS ===

def train_one_epoch(model, teacher, loader, criterion, optimizer, scaler, device,
                    config, epoch, phase, trainable, logger):
    """v9: Train with gradient accumulation (accum_steps=2)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    nan_count = 0
    valid_batches = 0
    accum_steps = config.get("accum_steps", 1)

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc=f"  Train E{epoch+1}", leave=False, ncols=100)

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        mixed_x, targets_a, targets_b, lam = mixed_augment(images, labels, config)

        with torch.amp.autocast('cuda', enabled=config["use_amp"]):
            outputs = model(mixed_x)
            
            if config.get("use_distillation", False) and teacher is not None:
                with torch.no_grad():
                    teacher_outputs = teacher(mixed_x)
                
                # Base classification loss (using MixUp targets if applicable)
                clas_loss = mix_criterion(criterion, outputs, targets_a, targets_b, lam)
                
                # Distillation loss (KL Divergence matches soft targets)
                temp = config.get("distill_temp", 4.0)
                alpha = config.get("distill_alpha", 0.3)
                distill_loss = F.kl_div(
                    F.log_softmax(outputs / temp, dim=1),
                    F.softmax(teacher_outputs / temp, dim=1),
                    reduction='batchmean'
                ) * (temp * temp)
                
                # Combine losses
                loss = (1.0 - alpha) * clas_loss + alpha * distill_loss
            else:
                loss = mix_criterion(criterion, outputs, targets_a, targets_b, lam)

        loss = loss / accum_steps  # Scale for accumulation

        if torch.isnan(loss) or torch.isinf(loss):
            nan_count += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        scaler.scale(loss).backward()

        # Step only after accumulating enough gradients
        if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            # EMA per-batch update (v7 fix)
            if config["use_ema"] and hasattr(config, "_ema_ref") and config["_ema_ref"]:
                inner_model = model.module if hasattr(model, 'module') else model
                config["_ema_ref"].update(inner_model)

        total_loss += loss.item() * accum_steps
        valid_batches += 1

        _, predicted = outputs.detach().max(1)
        if lam >= 1.0:
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        else:
            total += labels.size(0)
            correct += (lam * predicted.eq(targets_a).float() +
                       (1 - lam) * predicted.eq(targets_b).float()).sum().item()

        acc = 100 * correct / max(total, 1)
        pbar.set_postfix(loss=f"{loss.item()*accum_steps:.4f}", acc=f"{acc:.1f}%")

    if nan_count > 0:
        logger.warning(f"  NaN losses this epoch: {nan_count}")

    return total_loss / max(valid_batches, 1), 100.0 * correct / max(total, 1)


@torch.no_grad()
def validate(model, loader, criterion, device, config):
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
        loss = criterion(outputs.float(), labels)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        for cls in range(config["num_classes"]):
            mask = labels == cls
            per_class_total[cls] += mask.sum().item()
            per_class_correct[cls] += predicted[mask].eq(labels[mask]).sum().item()

    return (total_loss / max(len(loader), 1),
            100.0 * correct / max(total, 1),
            [100.0 * per_class_correct[i] / max(per_class_total[i], 1) for i in range(config["num_classes"])])


@torch.no_grad()
def tta_evaluate(model, test_dataset_root, device, config, logger):
    """7-augmentation TTA on test set."""
    model.eval()
    sz = config["input_size"]
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    tta_transforms = [
        transforms.Compose([transforms.Resize((sz, sz)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((int(sz*1.1), int(sz*1.1))), transforms.CenterCrop(sz), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.Lambda(lambda img: TF.adjust_brightness(img, 1.15)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.Lambda(lambda img: TF.adjust_contrast(img, 1.15)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.RandomRotation(degrees=(5, 5)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.RandomRotation(degrees=(-5, -5)), transforms.ToTensor(), norm]),
    ]

    n_tta = min(config["tta_augmentations"], len(tta_transforms))
    logger.info(f"Running TTA ({n_tta} augmentations)...")

    all_logits = None
    all_labels = None

    for tta_idx in range(n_tta):
        ds = RAFDBDataset(test_dataset_root, split="test", transform=tta_transforms[tta_idx])
        dl = DataLoader(ds, batch_size=config["batch_size"], shuffle=False, num_workers=0, pin_memory=True)

        batch_logits = []
        if tta_idx == 0:
            label_list = []
        for imgs, lbls in dl:
            imgs = imgs.to(device)
            with torch.amp.autocast('cuda', enabled=config["use_amp"]):
                out = model(imgs)
            batch_logits.append(out.float().cpu())
            if tta_idx == 0:
                label_list.extend(lbls.tolist())

        tta_logits = torch.cat(batch_logits)
        if all_logits is None:
            all_logits = tta_logits
            all_labels = torch.tensor(label_list)
        else:
            all_logits += tta_logits

    all_logits /= n_tta
    _, preds = all_logits.max(1)
    correct = preds.eq(all_labels).sum().item()
    tta_acc = 100.0 * correct / len(all_labels)

    pc_correct = [0] * 7
    pc_total = [0] * 7
    for cls in range(7):
        mask = all_labels == cls
        pc_total[cls] = mask.sum().item()
        pc_correct[cls] = preds[mask].eq(all_labels[mask]).sum().item()
    pc_acc = [100.0 * pc_correct[i] / max(pc_total[i], 1) for i in range(7)]
    return tta_acc, pc_acc


print("✅ Cell 7: Training & validation loops loaded")


# === CELL 8: MAIN TRAINING PIPELINE ===

def train(config):
    logger, timestamp = setup_logging(config)
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 60)
    logger.info("  SOTA RAF-DB Training v11 (7-Hour Sprint)")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}, "
                       f"VRAM: {torch.cuda.get_device_properties(i).total_memory/1e9:.1f} GB")
    logger.info(f"v9 upgrades: GradAccum(x{config['accum_steps']}) | TrivialAugmentWide | SWA(ep{config['swa_start']}+)")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    epoch_logger = EpochLogger(config["log_dir"], timestamp)

    # ---- DATASET AUTO-DISCOVERY ----
    logger.info("\n--- Preparing Dataset ---")
    dataset_root = Path(config["dataset_root"])

    def _has_splits(path):
        p = Path(path)
        for s in ["train", "train_enhanced", "train_aligned", "test"]:
            if (p / s).exists() and (p / s / "1").exists():
                return True
        return False

    if not _has_splits(dataset_root):
        logger.info(f"Searching /kaggle/input...")
        found = False
        for c in Path("/kaggle/input").rglob("*"):
            if c.is_dir() and c.name in ["train", "train_enhanced", "train_aligned"]:
                if (c / "1").exists():
                    config["dataset_root"] = str(c.parent)
                    dataset_root = c.parent
                    logger.info(f"  Found: {c.parent}")
                    found = True
                    break
        if not found:
            for zf in Path("/kaggle/input").rglob("*.zip"):
                dataset_root.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(str(zf)) as z:
                    z.extractall(str(dataset_root))
                if not _has_splits(dataset_root):
                    for sub in dataset_root.rglob("train"):
                        if (sub / "1").exists():
                            config["dataset_root"] = str(sub.parent)
                            dataset_root = sub.parent
                            break
                break
            else:
                raise FileNotFoundError("Dataset not found in /kaggle/input!")

    logger.info(f"  Root: {config['dataset_root']}")

    # ---- LOAD DATA ----
    logger.info("\n--- Loading Dataset ---")
    train_t = get_train_transform(config)
    val_t = get_val_transform(config)

    tsplit = "train"
    for name in ["train_enhanced", "train_aligned", "train"]:
        if (Path(config["dataset_root"]) / name).exists():
            tsplit = name
            break

    full_ds = RAFDBDataset(config["dataset_root"], split=tsplit, transform=train_t)
    test_ds = RAFDBDataset(config["dataset_root"], split="test", transform=val_t)

    total = len(full_ds)
    val_sz = int(total * config["val_split"])
    train_sz = total - val_sz
    train_ds, val_ds_raw = torch.utils.data.random_split(
        full_ds, [train_sz, val_sz], generator=torch.Generator().manual_seed(config["seed"]))

    val_ds_clean = RAFDBDataset(config["dataset_root"], split=tsplit, transform=val_t)
    val_ds = torch.utils.data.Subset(val_ds_clean, val_ds_raw.indices)

    logger.info(f"  Train: {train_sz}, Val: {val_sz}, Test: {len(test_ds)}")

    all_labels = full_ds.get_labels()
    train_labels = [all_labels[i] for i in train_ds.indices]
    train_counts = Counter(train_labels)
    counts_list = [train_counts.get(i, 0) for i in range(config["num_classes"])]
    weight_total = sum(counts_list)
    weights = [weight_total / (len(counts_list) * c) if c > 0 else 0.0 for c in counts_list]
    mean_w = sum(weights) / len(weights)
    class_weights = torch.tensor([w / mean_w for w in weights], dtype=torch.float32).to(device)
    logger.info(f"Counts: {counts_list}  Weights: {[f'{w:.3f}' for w in class_weights.tolist()]}")

    sampler = None
    shuffle = True
    if config["use_weighted_sampler"]:
        all_labels = full_ds.get_labels()
        t_labels = [all_labels[i] for i in train_ds.indices]
        cc = Counter(t_labels)
        sw = [1.0 / cc[l] for l in t_labels]
        sampler = WeightedRandomSampler(sw, len(sw))
        shuffle = False
        logger.info("  WeightedRandomSampler: ON")

    nw = config["num_workers"]
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=shuffle,
                              sampler=sampler, num_workers=nw,
                              pin_memory=True, drop_last=True,
                              persistent_workers=(nw > 0), prefetch_factor=3 if nw > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False,
                            num_workers=nw, pin_memory=True,
                            persistent_workers=(nw > 0), prefetch_factor=3 if nw > 0 else None)
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False,
                             num_workers=nw, pin_memory=True,
                             persistent_workers=(nw > 0), prefetch_factor=3 if nw > 0 else None)

    # ---- MODEL AND TEACHER ----
    logger.info("\n--- Building Model ---")
    model = build_model(config, device, logger)
    
    teacher = None
    if config.get("use_distillation", False):
        teacher = setup_teacher(config, device, logger)

    inner_model = model.module if hasattr(model, 'module') else model
    ema = EMAModel(inner_model, config["ema_decay"]) if config["use_ema"] else None
    if ema:
        logger.info(f"  EMA: decay={config['ema_decay']} (on inner model, PER-BATCH)")
        config["_ema_ref"] = ema

    # ---- SWA setup (v9 upgrade) ----
    swa_model = None
    swa_scheduler = None
    if config.get("use_swa", False):
        swa_model = AveragedModel(inner_model)
        logger.info(f"  SWA: starts at epoch {config['swa_start']+1}, lr={config['swa_lr']:.1e}")

    # ---- LOSS ----
    if config["loss_type"] == "focal":
        criterion = FocalLoss(alpha=class_weights, gamma=config["focal_gamma"],
                              label_smoothing=config["label_smoothing"])
        logger.info(f"  Loss: Focal (γ={config['focal_gamma']}) + LS={config['label_smoothing']}")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config["label_smoothing"])

    scaler = torch.amp.GradScaler('cuda', enabled=config["use_amp"])

    # ---- CATASTROPHE DETECTION HELPER ----
    def emergency_save_and_exit(reason, config, output_dir, top_k, logger, timestamp):
        """Save everything and create emergency ZIP when training is failing."""
        logger.error(f"\n{'!'*60}")
        logger.error(f"  🚨 CATASTROPHE DETECTED: {reason}")
        logger.error(f"  Auto-stopping to save GPU time.")
        logger.error(f"{'!'*60}")

        # Create emergency ZIP with whatever we have
        zip_name = f"v11_EMERGENCY_{timestamp}.zip"
        zip_path = Path(config["project_root"]) / zip_name
        logger.info(f"  Saving emergency ZIP: {zip_name}")
        try:
            with zipfile.ZipFile(str(zip_path), 'w', zipfile.ZIP_DEFLATED) as zf:
                for d in [config["output_dir"], config["log_dir"]]:
                    if Path(d).exists():
                        for f_path in Path(d).rglob("*"):
                            if f_path.is_file():
                                zf.write(str(f_path), f_path.relative_to(config["project_root"]))
            logger.info(f"  ✅ Emergency ZIP saved. Best checkpoint preserved.")
        except Exception as e:
            logger.error(f"  ZIP failed: {e}")
        if top_k:
            logger.info(f"  Best model: {Path(top_k[0][2]).name} ({top_k[0][0]:.2f}%)")

    # ---- TRAINING ----
    logger.info("\n--- Training ---")
    best_val = 0.0
    best_epoch = 0
    patience_ctr = 0
    current_phase = "head"
    trainable = 0
    top_k = []
    K = 3
    optimizer = None

    # Catastrophe tracking
    zero_class_streak = {}  # class_idx -> consecutive epochs at 0%
    catastrophe_triggered = False

    for epoch in range(config["epochs"]):
        t0 = time.time()
        in_swa_phase = config.get("use_swa", False) and epoch >= config.get("swa_start", 999)

        if epoch in config["unfreeze_schedule"]:
            new_phase = config["unfreeze_schedule"][epoch]
            if new_phase != current_phase or epoch == 0:
                current_phase = new_phase
                logger.info(f"\n{'='*50}")
                logger.info(f"  PHASE → {current_phase.upper()} (epoch {epoch+1})")
                logger.info(f"{'='*50}")

                pg, trainable, tot = get_parameter_groups(model, config, current_phase)
                optimizer = torch.optim.AdamW(pg)
                warmup = config["warmup_epochs"] if epoch == 0 else 0
                scheduler = WarmupCosineScheduler(optimizer, warmup, config["T_0"],
                                                  config["T_mult"], config["epochs"])
                logger.info(f"  Trainable: {trainable:,}/{tot:,} ({100*trainable/tot:.1f}%)")
                for i, g in enumerate(optimizer.param_groups[:3]):
                    logger.info(f"  LR group {i}: {g['lr']:.2e}")
                gc.collect()
                torch.cuda.empty_cache()

        if optimizer is None:
            pg, trainable, tot = get_parameter_groups(model, config, "head")
            optimizer = torch.optim.AdamW(pg)
            scheduler = WarmupCosineScheduler(optimizer, config["warmup_epochs"],
                                              config["T_0"], config["T_mult"], config["epochs"])

        # v9: Switch to SWA scheduler when entering SWA phase
        if in_swa_phase and swa_scheduler is None:
            swa_scheduler = SWALR(optimizer, swa_lr=config["swa_lr"])
            logger.info(f"  SWA activated at epoch {epoch+1}, LR → {config['swa_lr']:.1e}")

        train_loss, train_acc = train_one_epoch(
            model, teacher, train_loader, criterion, optimizer, scaler, device,
            config, epoch, current_phase, trainable, logger)

        val_loss, val_acc, pc_acc = validate(model, val_loader, criterion, device, config)
        ema_val = 0.0
        if ema:
            _, ema_val, _ = validate(ema.ema_model, val_loader, criterion, device, config)

        effective_val = max(val_acc, ema_val)

        # v9: Use SWA scheduler in SWA phase, normal scheduler otherwise
        if in_swa_phase and swa_scheduler is not None:
            swa_scheduler.step()
            if swa_model is not None:
                swa_model.update_parameters(inner_model)
        else:
            scheduler.step()

        lr = optimizer.param_groups[0]['lr']
        dt = time.time() - t0

        swa_tag = " [SWA]" if in_swa_phase else ""
        logger.info(
            f"E[{epoch+1:2d}/{config['epochs']}] {current_phase:8s}{swa_tag} | "
            f"Train: {train_acc:.1f}% loss={train_loss:.4f} | "
            f"Val: {val_acc:.1f}% | EMA: {ema_val:.1f}% | LR: {lr:.6f} | {dt:.0f}s")

        if (epoch + 1) % 5 == 0 or epoch == 0:
            for n, a in zip(config["class_names"], pc_acc):
                logger.info(f"    {n:10s}: {a:.1f}%")

        # ============================================================
        #   🚨 CATASTROPHE DETECTION (learned from v8 failure)
        #   Checks for 3 failure modes:
        #   1. Class Collapse: any class at 0% for 3+ epochs
        #   2. Val Crash: val acc below 50% after epoch 8
        #   3. Val Cliff: val drops >20% from best achieved
        # ============================================================
        if epoch >= 3:  # Skip first 3 epochs (head-only, unstable)
            # Check 1: Class Collapse
            for cls_idx, cls_acc in enumerate(pc_acc):
                if cls_acc < 1.0:  # effectively 0%
                    zero_class_streak[cls_idx] = zero_class_streak.get(cls_idx, 0) + 1
                else:
                    zero_class_streak[cls_idx] = 0

                if zero_class_streak.get(cls_idx, 0) >= 3:
                    cls_name = config["class_names"][cls_idx]
                    emergency_save_and_exit(
                        f"CLASS COLLAPSE — '{cls_name}' at 0% for 3 consecutive epochs",
                        config, output_dir, top_k, logger, timestamp)
                    catastrophe_triggered = True
                    break

            # Check 2: Val too low after warmup
            if not catastrophe_triggered and epoch >= 8 and effective_val < 50.0:
                emergency_save_and_exit(
                    f"Val accuracy stuck at {effective_val:.1f}% after {epoch+1} epochs (expected >50%)",
                    config, output_dir, top_k, logger, timestamp)
                catastrophe_triggered = True

            # Check 3: Val cliff (dropped >20% from best)
            if not catastrophe_triggered and best_val > 60.0 and effective_val < (best_val - 20.0):
                emergency_save_and_exit(
                    f"Val CRASHED from {best_val:.1f}% to {effective_val:.1f}% (dropped {best_val - effective_val:.1f}%)",
                    config, output_dir, top_k, logger, timestamp)
                catastrophe_triggered = True

        if catastrophe_triggered:
            break

        epoch_logger.log(epoch+1, train_loss, train_acc/100, val_loss, val_acc/100,
                         ema_val/100, lr, current_phase, trainable, best_val/100, dt)

        # Checkpoint
        sd = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
        ckpt = {"epoch": epoch, "model_state_dict": sd,
                "ema_state_dict": ema.state_dict() if ema else None,
                "val_acc": val_acc, "ema_val_acc": ema_val,
                "per_class_acc": pc_acc, "phase": current_phase}
        ckpt_name = f"best_{timestamp}_ep{epoch+1}_acc{effective_val:.2f}.pth"
        ckpt_path = output_dir / ckpt_name

        if len(top_k) < K:
            torch.save(ckpt, str(ckpt_path))
            top_k.append((effective_val, epoch+1, str(ckpt_path)))
            top_k.sort(reverse=True)
        elif effective_val > top_k[-1][0]:
            torch.save(ckpt, str(ckpt_path))
            _, _, old = top_k.pop()
            if Path(old).exists(): Path(old).unlink()
            top_k.append((effective_val, epoch+1, str(ckpt_path)))
            top_k.sort(reverse=True)

        if effective_val > best_val:
            best_val = effective_val
            best_epoch = epoch + 1
            patience_ctr = 0
            logger.info(f"  ★ New best: {best_val:.2f}%")
        else:
            patience_ctr += 1

        if patience_ctr >= config["early_stopping_patience"]:
            logger.info(f"\nEarly stop at epoch {epoch+1}")
            break

    # ---- SWA: Update batch norm stats ----
    if swa_model is not None and config.get("use_swa", False) and epoch >= config.get("swa_start", 999):
        logger.info("Updating SWA batch norm statistics...")
        update_bn(train_loader, swa_model, device=device)

    # ---- FINAL TEST ----
    logger.info("\n" + "=" * 60)
    logger.info("  FINAL TEST")
    logger.info("=" * 60)

    best_path = top_k[0][2]
    best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
    eval_model = model.module if hasattr(model, 'module') else model
    eval_model.load_state_dict(best_ckpt["model_state_dict"])

    _, test_acc, test_pc = validate(eval_model, test_loader, criterion, device, config)
    logger.info(f"\n  Standard: {test_acc:.2f}%")
    for n, a in zip(config["class_names"], test_pc):
        bar = "█" * int(a / 2) + "░" * (50 - int(a / 2))
        logger.info(f"    {n:10s}: {a:5.1f}% |{bar}|")

    ema_test = 0.0
    if ema and best_ckpt.get("ema_state_dict"):
        ema.load_state_dict(best_ckpt["ema_state_dict"])
        _, ema_test, _ = validate(ema.ema_model, test_loader, criterion, device, config)
        logger.info(f"  EMA Test: {ema_test:.2f}%")

    # v9: Also test SWA model if available
    swa_test = 0.0
    if swa_model is not None and config.get("use_swa", False):
        _, swa_test, swa_pc = validate(swa_model, test_loader, criterion, device, config)
        logger.info(f"  SWA Test: {swa_test:.2f}%")

    tta_acc, tta_pc = tta_evaluate(eval_model, config["dataset_root"], device, config, logger)
    logger.info(f"  TTA Test: {tta_acc:.2f}%")
    for n, a in zip(config["class_names"], tta_pc):
        logger.info(f"    {n:10s}: {a:.1f}%")

    results = {"test_standard": test_acc, "test_tta": tta_acc, "test_ema": ema_test,
               "test_swa": swa_test, "best_val": best_val,
               "per_class_standard": dict(zip(config["class_names"], test_pc)),
               "per_class_tta": dict(zip(config["class_names"], tta_pc))}
    with open(output_dir / f"results_{timestamp}.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # ---- ZIP EVERYTHING ----
    zip_name = f"v11_results_{timestamp}_acc{max(test_acc, tta_acc):.2f}.zip"
    zip_path = Path(config["project_root"]) / zip_name
    logger.info(f"\n  Zipping results to {zip_name}...")
    with zipfile.ZipFile(str(zip_path), 'w', zipfile.ZIP_DEFLATED) as zf:
        for d in [config["output_dir"], config["log_dir"]]:
            for f_path in Path(d).rglob("*"):
                if f_path.is_file():
                    zf.write(str(f_path), f_path.relative_to(config["project_root"]))

    logger.info(f"\n  DONE: Standard={test_acc:.2f}% | EMA={ema_test:.2f}% | SWA={swa_test:.2f}% | TTA={tta_acc:.2f}%")
    return test_acc, best_val


# === CELL 9: RUN TRAINING ===

def _in_kaggle_notebook():
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and os.path.exists("/kaggle/working")
    except ImportError:
        return False


if __name__ == "__main__" or _in_kaggle_notebook():
    print("🚀 Starting SOTA v9 Training...")
    test_acc, val_acc = train(CONFIG)
    print(f"\n✅ Standard Test: {test_acc:.2f}%")
    print(f"✅ Best Val:      {val_acc:.2f}%")

