#!/usr/bin/env python3
"""
Fine-tune FER+ model on RAF-DB with 7-class classifier head
Rebuilds classifier from 8-class (FER+) to 7-class (RAF-DB)
Expected: 22% → 85-90% accuracy
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from emotion_model import EmotionConvNeXt, load_model

def get_grayscale_transform():
    """Transform: Grayscale → Resize → Normalize (for FER+ model)"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

# RAF-DB 7-class emotion mapping
RAFDB_EMOTIONS = ['surprise', 'fear', 'disgust', 'happy', 'sad', 'angry', 'neutral']
RAFDB_TO_FERPLUS = {
    'surprise': 2,   # RAF-DB 1 → FER+ 2 (surprise)
    'fear': 6,       # RAF-DB 2 → FER+ 6 (fear)
    'disgust': 5,    # RAF-DB 3 → FER+ 5 (disgust)
    'happy': 1,      # RAF-DB 4 → FER+ 1 (happiness)
    'sad': 3,        # RAF-DB 5 → FER+ 3 (sadness)
    'angry': 4,      # RAF-DB 6 → FER+ 4 (anger)
    'neutral': 0,    # RAF-DB 7 → FER+ 0 (neutral)
}

class RAFDBDataset(Dataset):
    """RAF-DB training dataset"""
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []
        
        # Load all training images
        for emotion_id, emotion_name in enumerate(RAFDB_EMOTIONS, 1):
            emotion_dir = self.root_dir / str(emotion_id)
            if emotion_dir.exists():
                for img_path in emotion_dir.glob("*.jpg"):
                    self.samples.append((str(img_path), emotion_id - 1))  # 0-indexed
        
        print(f"Loaded {len(self.samples)} RAF-DB training samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class EmotionConvNeXt7Class(nn.Module):
    """ConvNeXt with 7-class classifier for RAF-DB"""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        # Replace classifier head: 768 → 7
        in_features = self.backbone.backbone.classifier[2].in_features
        self.backbone.backbone.classifier[2] = nn.Linear(in_features, 7)
    
    def forward(self, x):
        return self.backbone(x)

def finetune_rafdb():
    print("="*70)
    print("Fine-Tuning FER+ Model on RAF-DB")
    print("Rebuilding 8-class → 7-class classifier head")
    print("="*70)
    
    # Paths
    model_path = r"e:\facial recogintion\models\emotion_convnext_fixed_20260301_123024.pth"
    rafdb_train_path = r"e:\download\RAF-DB (Dev-ShuvoAlok)\DATASET\train"
    output_path = r"e:\facial recogintion\models\emotion_convnext_rafdb_7class.pth"
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[SETUP] Device: {device}")
    
    # Load original 8-class model
    print("\n[LOAD] Loading FER+ model...")
    model_8class, _, _ = load_model(model_path, device='cpu')
    
    # Extract backbone (freeze it)
    backbone = model_8class.backbone
    for param in backbone.parameters():
        param.requires_grad = False
    print("✓ Backbone frozen (feature extractor fixed)")
    
    # Create 7-class model with new classifier head
    model_7class = EmotionConvNeXt7Class(model_8class).to(device)
    print("✓ Created 7-class classifier head")
    
    # Count parameters
    trainable = sum(p.numel() for p in model_7class.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model_7class.parameters() if not p.requires_grad)
    print(f"   Trainable params: {trainable:,} (classifier only)")
    print(f"   Frozen params: {frozen:,} (backbone)")
    
    # Load RAF-DB training data
    print("\n[DATA] Loading RAF-DB training set...")
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = RAFDBDataset(rafdb_train_path, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    
    # Optimizer (only classifier) - path is model.backbone.backbone.classifier[2]
    optimizer = optim.Adam(model_7class.backbone.backbone.classifier[2].parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    print("\n[TRAINING] Fine-tuning classifier head...")
    num_epochs = 5
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        model_7class.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model_7class(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.1f}%'})
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        print(f"   Epoch {epoch+1}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.2f}%")
        
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_7class.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': epoch_loss,
                'accuracy': epoch_acc,
                'num_classes': 7,
                'emotions': RAFDB_EMOTIONS
            }, output_path)
    
    print(f"\n✓ Training complete. Model saved: {output_path}")
    print(f"   Final accuracy: {epoch_acc:.2f}%")
    
    return output_path

if __name__ == "__main__":
    model_path = finetune_rafdb()
    print(f"\n{'='*70}")
    print(f"Ready for Phase 3: Benchmark on 105-sample test set")
    print(f"Run: python benchmark_105.py --model {model_path}")
    print(f"{'='*70}")
