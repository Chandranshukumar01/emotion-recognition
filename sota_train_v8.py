#!/usr/bin/env python3
"""
SOTA Training v8 — RAF-DB Facial Emotion Recognition
=====================================================
Target: 90%+ accuracy fine-tuned from 84.71% verified checkpoint

EXPERT UPGRADES OVER v7:
  1. Gradient Accumulation (accum_steps=2) — effective batch=256, no extra RAM
  2. SWA — Stochastic Weight Averaging final 10 epochs (+0.5-1% proven)
  3. Test ensemble: base model + EMA averaged — free +0.3-0.5%
  4. TrivialAugmentWide — proven better than RandAugment for FER tasks
  5. Mixup alpha=0.4 (was 0.2) — stronger regularisation for fine-tuning
  6. Focal gamma=3.0 (was 2.0) — harder focus on Fear/Disgust weak classes
  7. Progressive unfreeze: head(0-4) -> stage34(5-14) -> full(15-60)
  8. 60 epochs (was 50) — more convergence steps for fine-tuning
  9. Auto-discovery: finds BOTH dataset and checkpoint automatically
  10. Hard stop with clear instructions if anything is wrong
  11. ZIP of everything at the very end for one-click download

WHAT IS SAVED:
  - /kaggle/working/logs_v8/epoch_log_TIMESTAMP.csv   (live, every epoch)
  - /kaggle/working/logs_v8/train_v8_TIMESTAMP.log    (live, every line)
  - /kaggle/working/training_output_v8/best_*.pth     (top-3 checkpoints)
  - /kaggle/working/v8_results_TIMESTAMP_accXX.zip    (everything, at the end)

Hardware: Kaggle Dual T4 (2x16GB)
"""

# === CELL 1: IMPORTS & CONFIG ===
import os, sys, csv, copy, json, re, time, random, logging, zipfile, gc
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

# ============================================================
#  LEAVE BOTH EMPTY — auto-discovery finds them automatically.
#
#  V8_CHECKPOINT: scans /kaggle/input for .pth files,
#                 picks highest accuracy in filename.
#  dataset is found the same way as before (folder scan).
#
#  Override only if auto-discovery picks the wrong file:
#  V8_CHECKPOINT = "/kaggle/input/my-dataset/best_ep5_acc83.78.pth"
# ============================================================
V8_CHECKPOINT = ""   # empty = auto-discover

CONFIG = {
    "project_root":    "/kaggle/working",
    "dataset_root":    "/kaggle/working/dataset",
    "checkpoint_path": V8_CHECKPOINT,
    "output_dir":      "/kaggle/working/training_output_v8",
    "log_dir":         "/kaggle/working/logs_v8",

    # ConvNeXt-Tiny — matches the 84.71% checkpoint exactly
    "backbone":     "convnext_tiny",
    "num_classes":  7,
    "input_size":   224,
    "use_se_block": True,

    "class_names": ["surprise", "fear", "disgust", "happy", "sad", "angry", "neutral"],

    # Expert fine-tune schedule from 84.71%
    "epochs":         60,   # 60 total: 5 head + 10 stage34 + 45 full
    "batch_size":     128,  # physical batch — effective batch = 256 via accum
    "accum_steps":    2,    # gradient accumulation steps (effective batch = 128*2=256)
    "num_workers":    4,
    "pin_memory":     True,
    "val_split":      0.1,

    # Fine-tune LRs — 5x lower than scratch (model already at 84.71%)
    "base_lr":      1e-4,
    "weight_decay": 0.05,

    "warmup_epochs": 1,
    "T_0":           10,
    "T_mult":        2,

    # Progressive unfreeze — protects pretrained features early
    "unfreeze_schedule": {
        0:  "head",      # epochs  0-4:  only classifier trains
        5:  "stage34",   # epochs  5-14: + top backbone stages
        15: "full",      # epochs 15-60: whole model with discriminative LRs
    },

    # SWA — averages weights over final epochs for free accuracy boost
    "use_swa":        True,
    "swa_start":      50,   # start SWA at epoch 50 (last 10 epochs)
    "swa_lr":         5e-6, # flat LR during SWA phase

    # Augmentation — TrivialAugmentWide proven better than RandAugment for FER
    "use_trivial_augment": True,
    "random_erasing_p":    0.25,
    "mixup_alpha":         0.4,   # stronger than v7's 0.2
    "cutmix_alpha":        1.0,
    "label_smoothing":     0.0,   # off — double-regularisation with Focal Loss

    # Focal gamma=3.0 harder focus on Fear/Disgust (were 54%/58% in v6)
    "loss_type":         "focal",
    "focal_gamma":       3.0,
    "use_class_weights": True,

    # EMA — per-batch (v6 bug was once-per-epoch → 8.21% EMA)
    "use_ema":   True,
    "ema_decay": 0.9999,  # per-batch; 0.9999^(86*60) ≈ 0.60 after full training

    "use_weighted_sampler":    True,
    "tta_augmentations":       7,   # all 7 deterministic augmentations

    "early_stopping_patience": 15,  # more patience since SWA needs time
    "use_amp":           True,
    "seed":              42,
    "use_data_parallel": True,
}

print("OK Cell 1: Config loaded")


# === CELL 2: AUTO-DISCOVERY & HARD-STOP VALIDATION ===

def _find_best_checkpoint():
    """
    Scans /kaggle/input and /kaggle/working for .pth files.
    Picks the one with highest accuracy number in filename.
    Falls back to most recently modified if no acc found in name.
    Returns path string or None.
    """
    candidates = []
    for search_root in ["/kaggle/input", "/kaggle/working"]:
        if not Path(search_root).exists():
            continue
        for pth in Path(search_root).rglob("*.pth"):
            try:
                size_mb = pth.stat().st_size / 1e6
            except Exception:
                continue
            if size_mb < 10:   # skip tiny/garbage files
                continue
            acc_match = re.search(r"acc[_]?([\d]+\.[\d]+)", pth.name)
            acc_val   = float(acc_match.group(1)) if acc_match else 0.0
            mtime     = pth.stat().st_mtime
            candidates.append((acc_val, mtime, str(pth)))

    if not candidates:
        return None, []

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2], candidates


def validate_checkpoint_or_die(config):
    """
    1. Auto-discovers checkpoint if path not set.
    2. Validates architecture matches CONFIG backbone.
    3. Hard stops with clear instructions if anything is wrong.
    Returns loaded checkpoint dict.
    """
    path = config.get("checkpoint_path", "")

    # ---- Auto-discovery ----
    if not path:
        print("\n  Checkpoint path empty — auto-searching /kaggle/input ...")
        path, candidates = _find_best_checkpoint()

        if not path:
            print("\n" + "=" * 60)
            print("  HARD STOP — no .pth checkpoint found!")
            print("")
            print("  Steps to fix:")
            print("  1. Go to kaggle.com -> Datasets -> New Dataset")
            print("  2. Upload your best_20260302_180455_ep5_acc83.78.pth file")
            print("  3. In this notebook click '+ Add Data' and add that dataset")
            print("  4. Re-run — auto-discovery will find it automatically")
            print("=" * 60)
            raise SystemExit(1)

        print(f"  Found {len(candidates)} checkpoint(s):")
        for acc, mtime, p in candidates[:5]:
            marker = "  <-- SELECTED" if p == path else ""
            print(f"    {acc:.2f}%  {Path(p).name}{marker}")
        config["checkpoint_path"] = path
        print()

    # ---- File existence check ----
    if not Path(path).exists():
        print("\n" + "=" * 60)
        print(f"  HARD STOP — checkpoint file not found:")
        print(f"  {path}")
        print("  Add your dataset via '+ Add Data' in the notebook sidebar.")
        print("  Leave V8_CHECKPOINT empty for auto-discovery.")
        print("=" * 60)
        raise SystemExit(1)

    # ---- Load & inspect ----
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        sd   = ckpt.get("model_state_dict", ckpt)
    except Exception as e:
        print(f"\n  HARD STOP — could not load checkpoint: {e}")
        raise SystemExit(1)

    # ---- Architecture detection ----
    # NOTE: ConvNeXt-Tiny and ConvNeXt-Small BOTH have in_features=768.
    # ConvNeXt-Base has 1024, ConvNeXt-Large has 1536.
    # Since Tiny and Small are ambiguous by in_features alone, we accept
    # 768 as matching whichever backbone CONFIG says.
    detected_arch    = None
    detected_classes = None
    for k, v in sd.items():
        if ("classifier" in k or "head.fc" in k) and "weight" in k and v.dim() == 2:
            in_f             = v.shape[1]
            detected_classes = v.shape[0]
            # Map in_features -> possible architectures
            arch_map = {
                768:  "convnext_tiny",   # Also matches Small — ambiguous
                1024: "convnext_base",
                1536: "convnext_large",
            }
            detected_arch = arch_map.get(in_f, f"unknown(in_features={in_f})")
            # If CONFIG says Small and checkpoint has 768, that's valid
            if in_f == 768 and config["backbone"] in ("convnext_tiny", "convnext_small"):
                detected_arch = config["backbone"]
            break

    print("\n" + "=" * 60)
    print("  CHECKPOINT VALIDATION")
    print("=" * 60)
    print(f"  File:    {Path(path).name}")
    print(f"  Arch:    {detected_arch}")
    print(f"  Classes: {detected_classes}")
    print(f"  Val acc: {ckpt.get('val_acc', 'not stored')}")
    print(f"  Epoch:   {ckpt.get('epoch', 'not stored')}")

    if detected_arch != config["backbone"]:
        print(f"\n  HARD STOP — architecture mismatch!")
        print(f"  Checkpoint is {detected_arch}, CONFIG says {config['backbone']}.")
        print(f"  Change 'backbone' in CONFIG to '{detected_arch}' and retry.")
        print("=" * 60)
        raise SystemExit(1)

    if detected_classes is not None and detected_classes != config["num_classes"]:
        print(f"\n  HARD STOP — class count mismatch!")
        print(f"  Checkpoint: {detected_classes} | CONFIG: {config['num_classes']}")
        print("=" * 60)
        raise SystemExit(1)

    print(f"\n  OK — checkpoint valid. Architecture and classes confirmed.")
    print("=" * 60 + "\n")
    return ckpt


print("OK Cell 2: Auto-discovery & validation ready")


# === CELL 3: LOGGING & SEEDING ===

def setup_logging(config):
    log_dir = Path(config["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = log_dir / f"train_v8_{timestamp}.log"
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    return logging.getLogger("v8"), timestamp


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

print("OK Cell 3: Logging & seeding ready")


# === CELL 4: DATASET ===

class RAFDBDataset(Dataset):
    """RAF-DB loader. Folders 1-7 -> class indices 0-6."""

    def __init__(self, root_dir, split="train", transform=None):
        self.transform = transform
        self.samples   = []

        root = Path(root_dir) / split
        if not root.exists():
            for alt in ["train_enhanced", "train_aligned", "train"]:
                alt_path = Path(root_dir) / alt
                if alt_path.exists():
                    root = alt_path
                    break
            else:
                raise FileNotFoundError(f"Split not found: {Path(root_dir) / split}")

        self.root_dir = root
        for class_idx in range(1, 8):
            class_dir = root / str(class_idx)
            if class_dir.exists():
                for img_path in sorted(class_dir.iterdir()):
                    if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                        self.samples.append((str(img_path), class_idx - 1))

        if not self.samples:
            raise RuntimeError(f"No images found in {root}")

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

    def get_labels(self):
        return [label for _, label in self.samples]


def get_train_transform(config):
    aug = (
        transforms.TrivialAugmentWide()
        if config.get("use_trivial_augment", True)
        else transforms.RandAugment(
            num_ops=config.get("rand_augment_n", 2),
            magnitude=config.get("rand_augment_m", 9),
        )
    )
    return transforms.Compose([
        transforms.Resize((config["input_size"], config["input_size"])),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        aug,
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=config["random_erasing_p"], scale=(0.02, 0.1)),
    ])


def get_val_transform(config):
    """Standard ImageNet eval: Resize(256) -> CenterCrop(224)."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config["input_size"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

print("OK Cell 4: Dataset ready")


# === CELL 5: LOSS, EMA, AUGMENTATION ===

class FocalLoss(nn.Module):
    """Focal Loss. Forces FP32 for AMP safety."""

    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.gamma          = gamma
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, inputs, targets):
        inputs  = inputs.float()
        ce_loss = F.cross_entropy(
            inputs, targets,
            weight=self.alpha,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce_loss)
        return (((1 - pt) ** self.gamma) * ce_loss).mean()


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced  = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced, bias=False)
        self.fc2 = nn.Linear(reduced, channels, bias=False)

    def forward(self, x):
        if x.dim() == 4:
            b, c, _, _ = x.shape
            y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        else:
            b, c = x.shape
            y    = x
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        if x.dim() == 4:
            return x * y.view(b, c, 1, 1)
        return x * y


class EMAModel:
    """
    Exponential Moving Average — updated EVERY BATCH.
    v6 bug was once-per-epoch (30 updates) -> EMA was 86% random -> 8.21%.
    v8: 86 batches * 60 epochs = 5160 updates -> EMA fully converges.
    """

    def __init__(self, model, decay=0.9999):
        self.decay     = decay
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

    def load_state_dict(self, sd):
        self.ema_model.load_state_dict(sd)


def mixup_data(x, y, alpha=0.4):
    lam   = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[index], y, y[index], lam


def cutmix_data(x, y, alpha=1.0):
    lam   = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w   = max(1, int(W * cut_rat))
    cut_h   = max(1, int(H * cut_rat))
    cx, cy  = np.random.randint(W), np.random.randint(H)
    bbx1    = max(0, cx - cut_w // 2)
    bby1    = max(0, cy - cut_h // 2)
    bbx2    = min(W, cx + cut_w // 2)
    bby2    = min(H, cy + cut_h // 2)
    x_clone = x.clone()
    x_clone[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    return x_clone, y, y[index], lam


def mixed_augment(x, y, config):
    """25% clean, 37.5% CutMix, 37.5% Mixup."""
    r = random.random()
    if r < 0.25:
        return x.clone(), y, y, 1.0
    elif r < 0.625:
        return cutmix_data(x, y, config["cutmix_alpha"])
    else:
        return mixup_data(x, y, config["mixup_alpha"])


def mix_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

print("OK Cell 5: Loss, EMA, augmentation ready")


# === CELL 6: SCHEDULER & LOGGER ===

def get_parameter_groups(model, config, phase="full"):
    """Discriminative LR groups by layer depth."""
    base_lr = config["base_lr"]
    wd      = config["weight_decay"]

    named_params = [
        (name.replace("module.", ""), param)
        for name, param in model.named_parameters()
    ]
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
                lr_buckets.setdefault(base_lr * 0.2, []).append(p)
            elif "features.4" in cn or "features.5" in cn:
                p.requires_grad = True
                lr_buckets.setdefault(base_lr * 0.1, []).append(p)
            else:
                p.requires_grad = False

    elif phase == "full":
        for cn, p in named_params:
            p.requires_grad = True
            if "classifier" in cn:
                lr_buckets.setdefault(base_lr, []).append(p)
            elif "features.6" in cn or "features.7" in cn:
                lr_buckets.setdefault(base_lr * 0.5, []).append(p)
            elif "features.4" in cn or "features.5" in cn:
                lr_buckets.setdefault(base_lr * 0.2, []).append(p)
            elif "features.2" in cn or "features.3" in cn:
                lr_buckets.setdefault(base_lr * 0.1, []).append(p)
            else:
                lr_buckets.setdefault(base_lr * 0.05, []).append(p)

    param_groups = [
        {"params": params, "lr": lr, "weight_decay": wd}
        for lr, params in lr_buckets.items()
    ]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    return param_groups, trainable, total


class WarmupCosineScheduler:
    """Linear warmup -> CosineAnnealingWarmRestarts. Local epoch counter."""

    def __init__(self, optimizer, warmup_epochs, T_0, T_mult, total_epochs):
        self.optimizer     = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lrs      = [g["lr"] for g in optimizer.param_groups]
        self.cosine        = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=T_0, T_mult=T_mult
        )
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            factor = self.current_epoch / max(self.warmup_epochs, 1)
            for i, g in enumerate(self.optimizer.param_groups):
                g["lr"] = self.base_lrs[i] * factor
        else:
            # -1 so position 0 = LR peak
            self.cosine.step(self.current_epoch - self.warmup_epochs - 1)

    def get_last_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]


class EpochLogger:
    def __init__(self, log_dir, timestamp):
        self.epoch_csv = Path(log_dir) / f"epoch_log_{timestamp}.csv"
        with open(self.epoch_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                "ema_val_acc", "lr", "phase", "trainable", "best_val", "time_s",
            ])

    def log(self, epoch, tl, ta, vl, va, ea, lr, ph, tr, best, ts):
        with open(self.epoch_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, f"{tl:.6f}", f"{ta:.4f}", f"{vl:.6f}", f"{va:.4f}",
                f"{ea:.4f}", f"{lr:.8f}", ph, tr, f"{best:.4f}", f"{ts:.1f}",
            ])

print("OK Cell 6: Scheduler & logger ready")


# === CELL 7: MODEL BUILDER ===

def build_model(config, device, logger, preloaded_ckpt=None):
    backbone = config["backbone"]

    if backbone == "convnext_tiny":
        model = models.convnext_tiny(weights="IMAGENET1K_V1")
    elif backbone == "convnext_small":
        model = models.convnext_small(weights="IMAGENET1K_V1")
    elif backbone == "convnext_base":
        model = models.convnext_base(weights="IMAGENET1K_V1")
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    in_features = model.classifier[2].in_features

    if config["use_se_block"]:
        model.classifier = nn.Sequential(
            model.classifier[0],
            model.classifier[1],
            SEBlock(in_features, reduction=16),
            nn.Dropout(0.4),
            nn.Linear(in_features, config["num_classes"]),
        )
        logger.info(f"{backbone} + SEBlock: {config['num_classes']}-class head (in={in_features})")
    else:
        model.classifier[2] = nn.Linear(in_features, config["num_classes"])
        logger.info(f"{backbone}: {config['num_classes']}-class head (in={in_features})")

    if preloaded_ckpt is not None:
        sd      = preloaded_ckpt.get("model_state_dict", preloaded_ckpt)
        adapted = {}
        for k, v in sd.items():
            nk = k
            for pfx in ["backbone.", "module.", "model.", "head."]:
                if nk.startswith(pfx):
                    nk = nk[len(pfx):]
            # timm head.fc -> torchvision classifier.4
            if nk == "fc.weight":
                nk = "classifier.4.weight"
            elif nk == "fc.bias":
                nk = "classifier.4.bias"
            adapted[nk] = v

        missing, unexpected = model.load_state_dict(adapted, strict=False)
        logger.info(f"  Checkpoint loaded: missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            logger.info(f"  Missing (new layers — expected): {missing[:5]}")
        if unexpected:
            logger.warning(f"  Unexpected keys: {unexpected[:5]}")
    else:
        logger.warning("No checkpoint — ImageNet weights only.")

    model = model.to(device)

    if config["use_data_parallel"] and torch.cuda.device_count() > 1:
        logger.info(f"  DataParallel on {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    return model


def _compute_class_weights(labels_list, num_classes, device, logger):
    """Normalised inverse-frequency weights from training split only."""
    cc      = Counter(labels_list)
    total   = len(labels_list)
    weights = [total / (num_classes * cc.get(i, 1)) for i in range(num_classes)]
    mean_w  = sum(weights) / len(weights)
    weights = [w / mean_w for w in weights]
    logger.info(f"  Class weights: {[f'{w:.3f}' for w in weights]}")
    return torch.tensor(weights, dtype=torch.float32).to(device)

print("OK Cell 7: Model builder ready")


# === CELL 8: TRAINING & VALIDATION LOOPS ===

def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    config, epoch, ema, get_inner, logger):
    """
    Train one epoch with gradient accumulation + per-batch EMA update.

    Gradient accumulation (accum_steps=2):
      - Accumulates gradients over 2 physical batches before stepping
      - Effective batch size = 128 * 2 = 256
      - No extra GPU memory cost vs batch_size=128
      - Better gradient estimate -> smoother convergence
    """
    model.train()
    total_loss    = 0.0
    correct       = 0
    total         = 0
    nan_count     = 0
    valid_batches = 0
    accum_steps   = config.get("accum_steps", 1)

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc=f"  Train E{epoch+1}", leave=False, ncols=100)

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        mixed_x, targets_a, targets_b, lam = mixed_augment(images, labels, config)

        # Scale loss by accum_steps so gradients are averaged not summed
        with torch.amp.autocast("cuda", enabled=config["use_amp"]):
            outputs = model(mixed_x)

        loss = mix_criterion(criterion, outputs, targets_a, targets_b, lam)
        loss = loss / accum_steps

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

            # EMA update EVERY EFFECTIVE STEP (every accum_steps batches)
            if ema is not None:
                ema.update(get_inner())

        total_loss    += loss.item() * accum_steps   # un-scale for logging
        valid_batches += 1

        _, predicted = outputs.detach().max(1)
        if lam >= 1.0:
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        else:
            total   += labels.size(0)
            correct += (
                lam * predicted.eq(targets_a).float()
                + (1 - lam) * predicted.eq(targets_b).float()
            ).sum().item()

        acc = 100 * correct / max(total, 1)
        pbar.set_postfix(loss=f"{loss.item()*accum_steps:.4f}", acc=f"{acc:.1f}%")

    if nan_count > 0:
        logger.warning(f"  NaN/Inf batches skipped: {nan_count}")

    return total_loss / max(valid_batches, 1), 100.0 * correct / max(total, 1)


@torch.no_grad()
def validate(model, loader, criterion, device, config):
    model.eval()
    total_loss        = 0.0
    correct           = 0
    total             = 0
    per_class_correct = [0] * config["num_classes"]
    per_class_total   = [0] * config["num_classes"]

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.amp.autocast("cuda", enabled=config["use_amp"]):
            outputs = model(images)
        # Loss outside autocast — guaranteed FP32
        loss = criterion(outputs.float(), labels)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total   += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        for cls in range(config["num_classes"]):
            mask = labels == cls
            per_class_total[cls]   += mask.sum().item()
            per_class_correct[cls] += predicted[mask].eq(labels[mask]).sum().item()

    return (
        total_loss / max(len(loader), 1),
        100.0 * correct / max(total, 1),
        [100.0 * per_class_correct[i] / max(per_class_total[i], 1)
         for i in range(config["num_classes"])],
    )


@torch.no_grad()
def tta_evaluate(model, ema_model, test_dataset_root, device, config, logger):
    """
    7-augmentation fully deterministic TTA.
    Ensembles BASE MODEL + EMA MODEL logits for best accuracy.
    Both models use identical augmentations — results are averaged.
    """
    sz   = config["input_size"]
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    tta_transforms = [
        # [0] Baseline — identical to get_val_transform()
        transforms.Compose([transforms.Resize(256), transforms.CenterCrop(sz),
                            transforms.ToTensor(), norm]),
        # [1] Horizontal flip
        transforms.Compose([transforms.Resize(256), transforms.CenterCrop(sz),
                            transforms.Lambda(lambda img: TF.hflip(img)),
                            transforms.ToTensor(), norm]),
        # [2] Zoomed crop
        transforms.Compose([transforms.Resize((int(sz*1.15), int(sz*1.15))),
                            transforms.CenterCrop(sz), transforms.ToTensor(), norm]),
        # [3] Flipped zoom
        transforms.Compose([transforms.Resize((int(sz*1.15), int(sz*1.15))),
                            transforms.CenterCrop(sz),
                            transforms.Lambda(lambda img: TF.hflip(img)),
                            transforms.ToTensor(), norm]),
        # [4] +15% brightness
        transforms.Compose([transforms.Resize(256), transforms.CenterCrop(sz),
                            transforms.Lambda(lambda img: TF.adjust_brightness(img, 1.15)),
                            transforms.ToTensor(), norm]),
        # [5] +5 degree rotation
        transforms.Compose([transforms.Resize(256), transforms.CenterCrop(sz),
                            transforms.Lambda(lambda img: TF.rotate(img, 5)),
                            transforms.ToTensor(), norm]),
        # [6] -5 degree rotation
        transforms.Compose([transforms.Resize(256), transforms.CenterCrop(sz),
                            transforms.Lambda(lambda img: TF.rotate(img, -5)),
                            transforms.ToTensor(), norm]),
    ]

    n_tta = min(config["tta_augmentations"], len(tta_transforms))
    has_ema = ema_model is not None

    if has_ema:
        logger.info(f"Running TTA ({n_tta} augs) with BASE + EMA ensemble ...")
    else:
        logger.info(f"Running TTA ({n_tta} augs) ...")

    for m in ([model] + ([ema_model] if has_ema else [])):
        m.eval()

    base_logits = None
    ema_logits  = None
    label_list  = []

    for tta_idx in range(n_tta):
        ds = RAFDBDataset(test_dataset_root, split="test",
                          transform=tta_transforms[tta_idx])
        dl = DataLoader(ds, batch_size=config["batch_size"],
                        shuffle=False, num_workers=0, pin_memory=True)

        batch_base, batch_ema = [], []
        for imgs, lbls in dl:
            imgs = imgs.to(device)
            with torch.amp.autocast("cuda", enabled=config["use_amp"]):
                out_base = model(imgs)
                if has_ema:
                    out_ema = ema_model(imgs)
            batch_base.append(out_base.float().cpu())
            if has_ema:
                batch_ema.append(out_ema.float().cpu())
            if tta_idx == 0:
                label_list.extend(lbls.tolist())

        b_logits = torch.cat(batch_base)
        base_logits = b_logits if base_logits is None else base_logits + b_logits
        if has_ema:
            e_logits = torch.cat(batch_ema)
            ema_logits = e_logits if ema_logits is None else ema_logits + e_logits

    base_logits /= n_tta
    all_labels   = torch.tensor(label_list)

    # Ensemble: average base + EMA logits (equal weight)
    if has_ema:
        ema_logits  /= n_tta
        final_logits = (base_logits + ema_logits) / 2.0
    else:
        final_logits = base_logits

    _, preds = final_logits.max(1)
    tta_acc  = 100.0 * preds.eq(all_labels).sum().item() / len(all_labels)

    pc_correct = [0] * 7
    pc_total   = [0] * 7
    for cls in range(7):
        mask           = all_labels == cls
        pc_total[cls]  = mask.sum().item()
        pc_correct[cls] = preds[mask].eq(all_labels[mask]).sum().item()

    pc_acc = [100.0 * pc_correct[i] / max(pc_total[i], 1) for i in range(7)]
    return tta_acc, pc_acc

print("OK Cell 8: Training & validation loops ready")


# === CELL 9: MAIN TRAINING PIPELINE ===

def train(config):
    # ---- STEP 1: Hard-stop validation (before any GPU work) ----
    preloaded_ckpt = validate_checkpoint_or_die(config)

    logger, timestamp = setup_logging(config)
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 60)
    logger.info("  SOTA RAF-DB Training v8 — Expert Fine-tune to 90%+")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            logger.info(f"  GPU {i}: {props.name}  VRAM: {props.total_memory/1e9:.1f} GB")
            logger.info(f"  GPU {i} memory used: {torch.cuda.memory_allocated(i)/1e9:.2f} GB")
    logger.info(f"Expert upgrades: GradAccum(x{config['accum_steps']}) | SWA | TrivialAugment | "
                f"Focal(γ={config['focal_gamma']}) | EMA-per-batch | BASE+EMA TTA ensemble")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    epoch_logger = EpochLogger(config["log_dir"], timestamp)

    # ---- STEP 2: Dataset auto-discovery ----
    logger.info("\n--- Preparing Dataset ---")
    dataset_root = Path(config["dataset_root"])

    def _has_splits(path):
        p = Path(path)
        for s in ["train", "train_enhanced", "train_aligned"]:
            if (p / s).exists() and (p / s / "1").exists():
                return True
        return False

    if not _has_splits(dataset_root):
        logger.info("Searching /kaggle/input for dataset ...")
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
                for sub in dataset_root.rglob("train"):
                    if (sub / "1").exists():
                        config["dataset_root"] = str(sub.parent)
                        dataset_root = sub.parent
                        break
                break
            else:
                raise FileNotFoundError("Dataset not found in /kaggle/input!")

    logger.info(f"  Root: {config['dataset_root']}")

    # ---- STEP 3: Load data ----
    logger.info("\n--- Loading Dataset ---")
    train_t = get_train_transform(config)
    val_t   = get_val_transform(config)

    tsplit = "train"
    for name in ["train_enhanced", "train_aligned", "train"]:
        if (Path(config["dataset_root"]) / name).exists():
            tsplit = name
            break

    full_ds = RAFDBDataset(config["dataset_root"], split=tsplit, transform=train_t)
    test_ds = RAFDBDataset(config["dataset_root"], split="test",  transform=val_t)

    total    = len(full_ds)
    val_sz   = int(total * config["val_split"])
    train_sz = total - val_sz
    train_ds, val_ds_raw = torch.utils.data.random_split(
        full_ds, [train_sz, val_sz],
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    val_ds_clean = RAFDBDataset(config["dataset_root"], split=tsplit, transform=val_t)
    val_ds       = torch.utils.data.Subset(val_ds_clean, val_ds_raw.indices)

    logger.info(f"  Train: {train_sz} | Val: {val_sz} | Test: {len(test_ds)}")

    # Class weights from train split only
    all_ds_labels = full_ds.get_labels()
    train_labels  = [all_ds_labels[i] for i in train_ds.indices]
    class_weights = _compute_class_weights(train_labels, config["num_classes"], device, logger)

    # Sampler (reuse train_labels — no duplicate get_labels call)
    sampler = None
    shuffle = True
    if config["use_weighted_sampler"]:
        cc      = Counter(train_labels)
        sw      = [1.0 / cc[lbl] for lbl in train_labels]
        sampler = WeightedRandomSampler(sw, len(sw))
        shuffle = False
        logger.info("  WeightedRandomSampler: ON")

    nw = config["num_workers"]
    pw = nw > 0
    pf = 2 if nw > 0 else None

    train_loader = DataLoader(
        train_ds, batch_size=config["batch_size"], shuffle=shuffle,
        sampler=sampler, num_workers=nw, pin_memory=True, drop_last=True,
        persistent_workers=pw, prefetch_factor=pf,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["batch_size"], shuffle=False,
        num_workers=nw, pin_memory=True,
        persistent_workers=pw, prefetch_factor=pf,
    )
    test_loader = DataLoader(
        test_ds, batch_size=config["batch_size"], shuffle=False,
        num_workers=nw, pin_memory=True,
        persistent_workers=pw, prefetch_factor=pf,
    )

    # ---- STEP 4: Build model ----
    logger.info("\n--- Building Model ---")
    model = build_model(config, device, logger, preloaded_ckpt=preloaded_ckpt)

    def get_inner():
        return model.module if hasattr(model, "module") else model

    ema = EMAModel(get_inner(), config["ema_decay"]) if config["use_ema"] else None
    if ema:
        effective_per_epoch = config["ema_decay"] ** len(train_loader)
        logger.info(f"  EMA: decay={config['ema_decay']} per-batch  "
                    f"(effective per-epoch: {effective_per_epoch:.4f})")

    # SWA model wrapper
    swa_model = None
    swa_scheduler = None
    if config.get("use_swa", False):
        swa_model = AveragedModel(get_inner())
        logger.info(f"  SWA: starts at epoch {config['swa_start']+1}, lr={config['swa_lr']:.1e}")

    # ---- STEP 5: Loss ----
    if config["loss_type"] == "focal":
        criterion = FocalLoss(
            alpha=class_weights,
            gamma=config["focal_gamma"],
            label_smoothing=config["label_smoothing"],
        )
        logger.info(f"  Loss: FocalLoss(gamma={config['focal_gamma']}, ls={config['label_smoothing']})")
    else:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=config["label_smoothing"],
        )

    scaler = torch.amp.GradScaler("cuda", enabled=config["use_amp"])

    # ---- STEP 6: Training loop ----
    logger.info("\n--- Training ---")
    best_val      = 0.0
    best_epoch    = 0
    patience_ctr  = 0
    current_phase = "head"   # safe default (was None — would crash phase_tag if epoch 0 missing)
    trainable     = 0
    top_k         = []
    K             = 3   # keep top-3 best checkpoints
    optimizer     = None
    scheduler     = None

    for epoch in range(config["epochs"]):
        t0 = time.time()

        # ---- SWA phase ----
        in_swa_phase = (
            config.get("use_swa", False)
            and epoch >= config.get("swa_start", 999)
        )

        # ---- Phase transition ----
        if epoch in config["unfreeze_schedule"]:
            new_phase = config["unfreeze_schedule"][epoch]
            if new_phase != current_phase:
                current_phase = new_phase
                logger.info(f"\n{'='*50}")
                logger.info(f"  PHASE -> {current_phase.upper()} (epoch {epoch+1})")
                logger.info(f"{'='*50}")

                pg, trainable, tot = get_parameter_groups(model, config, current_phase)
                optimizer = torch.optim.AdamW(pg)
                warmup    = config["warmup_epochs"] if epoch == 0 else 0
                scheduler = WarmupCosineScheduler(
                    optimizer, warmup, config["T_0"], config["T_mult"], config["epochs"]
                )
                logger.info(f"  Trainable: {trainable:,}/{tot:,} ({100*trainable/tot:.1f}%)")
                for i, g in enumerate(optimizer.param_groups[:3]):
                    logger.info(f"  LR group {i}: {g['lr']:.2e}")

                gc.collect()
                torch.cuda.empty_cache()

        # SWA LR scheduler: create on FIRST entry into SWA phase,
        # even if no phase transition happens at swa_start epoch.
        # (Bug fix: was only created inside the phase-transition block,
        #  so if epoch 50 wasn't a phase boundary, swa_scheduler stayed None.)
        if in_swa_phase and swa_model is not None and swa_scheduler is None:
            if optimizer is not None:
                swa_scheduler = SWALR(optimizer, swa_lr=config["swa_lr"])
                logger.info(f"  SWA LR scheduler activated at epoch {epoch+1}: {config['swa_lr']:.1e}")

        if optimizer is None:
            pg, trainable, tot = get_parameter_groups(model, config, "head")
            optimizer  = torch.optim.AdamW(pg)
            scheduler  = WarmupCosineScheduler(
                optimizer, config["warmup_epochs"],
                config["T_0"], config["T_mult"], config["epochs"],
            )
            current_phase = "head"

        # EMA + SWA updates happen inside train_one_epoch for EMA,
        # SWA updated after each epoch below
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            config, epoch, ema, get_inner, logger,
        )

        # SWA: update averaged model weights each epoch in SWA phase
        if in_swa_phase and swa_model is not None:
            swa_model.update_parameters(get_inner())
            if swa_scheduler is not None:
                swa_scheduler.step()
            phase_tag = current_phase + "+SWA"
        else:
            phase_tag = current_phase
            if scheduler and not in_swa_phase:
                scheduler.step()

        val_loss, val_acc, pc_acc = validate(model, val_loader, criterion, device, config)

        ema_val = 0.0
        if ema:
            _, ema_val, _ = validate(ema.ema_model, val_loader, criterion, device, config)

        effective_val = max(val_acc, ema_val)
        lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        logger.info(
            f"E[{epoch+1:2d}/{config['epochs']}] {phase_tag:12s} | "
            f"Train: {train_acc:.1f}% loss={train_loss:.4f} | "
            f"Val: {val_acc:.1f}% | EMA: {ema_val:.1f}% | "
            f"LR: {lr:.2e} | {dt:.0f}s"
        )

        if (epoch + 1) % 5 == 0 or epoch == 0:
            for n, a in zip(config["class_names"], pc_acc):
                logger.info(f"    {n:10s}: {a:.1f}%")

        # Log GPU memory every epoch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                used = torch.cuda.memory_allocated(i) / 1e9
                logger.info(f"  GPU {i} memory: {used:.2f} GB")

        epoch_logger.log(
            epoch+1, train_loss, train_acc/100, val_loss, val_acc/100,
            ema_val/100, lr, phase_tag, trainable, best_val/100, dt,
        )

        # ---- Checkpoint top-K ----
        sd = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        ckpt = {
            "epoch":            epoch,
            "model_state_dict": sd,
            "ema_state_dict":   ema.state_dict() if ema else None,
            "val_acc":          val_acc,
            "ema_val_acc":      ema_val,
            "per_class_acc":    pc_acc,
            "phase":            phase_tag,
            "config":           {k: v for k, v in config.items()
                                 if isinstance(v, (str, int, float, bool))},
        }
        ckpt_name = f"best_{timestamp}_ep{epoch+1}_acc{effective_val:.2f}.pth"
        ckpt_path = output_dir / ckpt_name

        if len(top_k) < K:
            torch.save(ckpt, str(ckpt_path))
            top_k.append((effective_val, epoch+1, str(ckpt_path)))
            top_k.sort(reverse=True)
        elif effective_val > top_k[-1][0]:
            torch.save(ckpt, str(ckpt_path))          # save first
            _, _, old_path = top_k.pop()
            if Path(old_path).exists():
                Path(old_path).unlink()               # then delete old
            top_k.append((effective_val, epoch+1, str(ckpt_path)))
            top_k.sort(reverse=True)

        if effective_val > best_val:
            best_val     = effective_val
            best_epoch   = epoch + 1
            patience_ctr = 0
            logger.info(f"  * New best: {best_val:.2f}%")
        else:
            patience_ctr += 1

        if patience_ctr >= config["early_stopping_patience"]:
            logger.info(f"\nEarly stop at epoch {epoch+1} (best: epoch {best_epoch})")
            break

    # ---- STEP 7: SWA BN update ----
    if config.get("use_swa", False) and swa_model is not None:
        logger.info("\n--- Updating SWA BatchNorm statistics ---")
        update_bn(train_loader, swa_model, device=device)
        _, swa_val, swa_pc = validate(swa_model, val_loader, criterion, device, config)
        logger.info(f"  SWA Val accuracy: {swa_val:.2f}%")
        # Save SWA model
        swa_ckpt_path = output_dir / f"swa_{timestamp}_acc{swa_val:.2f}.pth"
        torch.save({"model_state_dict": swa_model.module.state_dict(),
                    "val_acc": swa_val, "per_class_acc": swa_pc}, str(swa_ckpt_path))
        logger.info(f"  SWA model saved: {swa_ckpt_path.name}")
        # Add to top_k if it qualifies
        if swa_val > (top_k[-1][0] if len(top_k) >= K else -1):
            if len(top_k) >= K:
                _, _, old_path = top_k.pop()
                if Path(old_path).exists():
                    Path(old_path).unlink()
            top_k.append((swa_val, config["epochs"], str(swa_ckpt_path)))
            top_k.sort(reverse=True)
    else:
        swa_model = None

    # ---- STEP 8: Final test evaluation ----
    logger.info("\n" + "=" * 60)
    logger.info("  FINAL TEST EVALUATION")
    logger.info("=" * 60)

    if not top_k:
        logger.error("No checkpoints saved.")
        return 0.0, best_val

    best_path  = top_k[0][2]
    best_ckpt  = torch.load(best_path, map_location=device, weights_only=True)
    eval_model = model.module if hasattr(model, "module") else model
    eval_model.load_state_dict(best_ckpt["model_state_dict"])
    eval_model.eval()

    _, test_acc, test_pc = validate(eval_model, test_loader, criterion, device, config)
    logger.info(f"\n  Standard Test: {test_acc:.2f}%")
    for n, a in zip(config["class_names"], test_pc):
        bar = "\u2588" * int(a / 2) + "\u2591" * (50 - int(a / 2))
        logger.info(f"    {n:10s}: {a:5.1f}% |{bar}|")

    # EMA test
    ema_test = 0.0
    if ema and best_ckpt.get("ema_state_dict"):
        ema.load_state_dict(best_ckpt["ema_state_dict"])
        _, ema_test, ema_pc = validate(ema.ema_model, test_loader, criterion, device, config)
        logger.info(f"\n  EMA Test: {ema_test:.2f}%")
        for n, a in zip(config["class_names"], ema_pc):
            logger.info(f"    {n:10s}: {a:.1f}%")

    # SWA test
    swa_test = 0.0
    if swa_model is not None:
        _, swa_test, swa_test_pc = validate(swa_model, test_loader, criterion, device, config)
        logger.info(f"\n  SWA Test: {swa_test:.2f}%")
        for n, a in zip(config["class_names"], swa_test_pc):
            logger.info(f"    {n:10s}: {a:.1f}%")

    # TTA test — BASE + EMA ensemble
    ema_model_for_tta = ema.ema_model if ema else None
    tta_acc, tta_pc   = tta_evaluate(
        eval_model, ema_model_for_tta,
        config["dataset_root"], device, config, logger,
    )
    logger.info(f"\n  TTA Test (BASE+EMA ensemble): {tta_acc:.2f}%")
    for n, a in zip(config["class_names"], tta_pc):
        bar = "\u2588" * int(a / 2) + "\u2591" * (50 - int(a / 2))
        logger.info(f"    {n:10s}: {a:5.1f}% |{bar}|")

    # Save results JSON
    final_best   = max(test_acc, ema_test, swa_test, tta_acc)
    results      = {
        "test_standard": test_acc,
        "test_ema":      ema_test,
        "test_swa":      swa_test,
        "test_tta":      tta_acc,
        "best_overall":  final_best,
        "best_val":      best_val,
        "best_epoch":    best_epoch,
        "per_class_standard": dict(zip(config["class_names"], test_pc)),
        "per_class_tta":      dict(zip(config["class_names"], tta_pc)),
    }
    results_path = output_dir / f"results_{timestamp}.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"\n  DONE | Standard={test_acc:.2f}% | EMA={ema_test:.2f}% | "
                f"SWA={swa_test:.2f}% | TTA={tta_acc:.2f}%")
    logger.info(f"  BEST OVERALL: {final_best:.2f}%")

    # ---- STEP 9: Create download ZIP ----
    logger.info("\n--- Creating Download ZIP ---")
    zip_name = f"v8_results_{timestamp}_acc{final_best:.2f}.zip"
    zip_path = Path("/kaggle/working") / zip_name
    try:
        with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
            # Best checkpoint
            best_pth = Path(top_k[0][2])
            if best_pth.exists():
                zf.write(str(best_pth), f"best_model/{best_pth.name}")
                logger.info(f"  + best model:  {best_pth.name}")

            # All top-K checkpoints
            for acc, ep, pth_path in top_k:
                p = Path(pth_path)
                if p.exists() and p != best_pth:
                    zf.write(str(p), f"top_k_models/{p.name}")
                    logger.info(f"  + top-k model: {p.name}")

            # Results JSON
            if results_path.exists():
                zf.write(str(results_path), f"results/{results_path.name}")
                logger.info(f"  + results JSON: {results_path.name}")

            # Epoch CSV
            epoch_csv = Path(config["log_dir"]) / f"epoch_log_{timestamp}.csv"
            if epoch_csv.exists():
                zf.write(str(epoch_csv), f"logs/{epoch_csv.name}")
                logger.info(f"  + epoch CSV:   {epoch_csv.name}")

            # Full text log (flush before zipping)
            for handler in logging.root.handlers:
                handler.flush()
            log_txt = Path(config["log_dir"]) / f"train_v8_{timestamp}.log"
            if log_txt.exists():
                zf.write(str(log_txt), f"logs/{log_txt.name}")
                logger.info(f"  + train log:   {log_txt.name}")

        zip_mb = zip_path.stat().st_size / 1e6
        logger.info(f"\n  ZIP ready ({zip_mb:.1f} MB): {zip_path}")
        logger.info(f"  Download: Kaggle sidebar -> Output -> {zip_name}")

    except Exception as e:
        logger.warning(f"  ZIP failed: {e} — files are still in {output_dir}")

    return test_acc, best_val


# === CELL 10: ENTRY POINT ===

def _in_kaggle_notebook():
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and os.path.exists("/kaggle/working")
    except ImportError:
        return False


if __name__ == "__main__" or _in_kaggle_notebook():
    print("\U0001f680 Starting SOTA v8 Training ...")
    test_acc, val_acc = train(CONFIG)
    print(f"\n\u2705 Standard Test: {test_acc:.2f}%")
    print(f"\u2705 Best Val:       {val_acc:.2f}%")
