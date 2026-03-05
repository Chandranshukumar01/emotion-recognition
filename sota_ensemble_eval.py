#!/usr/bin/env python3
"""
Expert Tool: SOTA Ensemble Evaluator
====================================
Combines the outputs of multiple training runs (Bagging) to reduce 
variance and push accuracy by another 1-2%.

Strategy 2026: Multi-model consensus is the only way to reach 92%+ targets.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from pathlib import Path
from tqdm import tqdm
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    # Provide multiple best checkpoints from different runs/seeds
    "checkpoints": [
        r"C:\facial recogintion\trained model\ensemble_seed123_acc_88.53_epoch_28.pth",
    ],
    "test_dir": r"C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET\test",
    "batch_size": 16,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

def load_model(ckpt_path, device):
    model = models.convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 7)
    
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = ckpt.get('model_state_dict', ckpt)
    adapted = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(adapted, strict=False)
    return model.to(device).eval()

def run_ensemble_test(config):
    device = config["device"]
    
    # 1. Load Models
    models_list = []
    for ckpt in config["checkpoints"]:
        if Path(ckpt).exists():
            models_list.append(load_model(ckpt, device))
    
    if not models_list:
        print("No valid checkpoints found for ensemble.")
        return

    # 2. Data Loader
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Using ImageFolder-like structure
    from torchvision.datasets import ImageFolder
    test_dataset = ImageFolder(config["test_dir"], transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    # 3. Predict with Consensus
    correct = 0
    total = 0
    
    print(f"Running Ensemble of {len(models_list)} models...")
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader):
            images, labels = images.to(device), labels.to(device)
            
            # Sum the probabilities from all models
            ensemble_probs = None
            for model in models_list:
                outputs = torch.softmax(model(images), dim=1)
                if ensemble_probs is None:
                    ensemble_probs = outputs
                else:
                    ensemble_probs += outputs
            
            avg_probs = ensemble_probs / len(models_list)
            _, predicted = avg_probs.max(1)
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    acc = 100 * correct / total
    print(f"\nFinal SOTA Ensemble Accuracy: {acc:.2f}%")
    return acc

if __name__ == "__main__":
    run_ensemble_test(CONFIG)
