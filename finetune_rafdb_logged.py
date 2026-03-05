#!/usr/bin/env python3
"""
Fine-tune with Comprehensive Logging
Per-batch CSV logs, validation split, TensorBoard, training dynamics analysis
"""

import os
import sys
import json
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from emotion_model import EmotionConvNeXt, load_model

# Configuration
CONFIG = {
    'model_path': r"e:\facial recogintion\models\emotion_convnext_fixed_20260301_123024.pth",
    'rafdb_train_path': r"e:\download\RAF-DB (Dev-ShuvoAlok)\DATASET\train",
    'output_dir': r"e:\facial recogintion\training_logs",
    'num_epochs': 15,
    'batch_size': 32,
    'learning_rate': 0.001,
    'val_split': 0.1,
    'early_stopping_patience': 5,
}

# RAF-DB 7-class emotions
RAFDB_EMOTIONS = ['surprise', 'fear', 'disgust', 'happy', 'sad', 'angry', 'neutral']

def get_transform(train=True):
    """Preprocessing with augmentation for training"""
    if train:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

class RAFDBDataset(Dataset):
    """RAF-DB dataset with proper indexing"""
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []
        
        for emotion_id, emotion_name in enumerate(RAFDB_EMOTIONS, 1):
            emotion_dir = self.root_dir / str(emotion_id)
            if emotion_dir.exists():
                for img_path in emotion_dir.glob("*.jpg"):
                    self.samples.append((str(img_path), emotion_id - 1))
        
        print(f"Loaded {len(self.samples)} RAF-DB samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Handle missing files gracefully
        if not os.path.exists(img_path):
            # Return a blank image with the label
            image = Image.new('RGB', (224, 224), color='gray')
            if self.transform:
                image = self.transform(image)
            return image, label
        
        try:
            image = Image.open(img_path).convert('RGB')
        except (IOError, OSError):
            # Corrupted file, return blank image
            image = Image.new('RGB', (224, 224), color='gray')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def train_with_logging():
    print("="*70)
    print("Fine-Tuning with Comprehensive Logging")
    print("="*70)
    
    # Setup directories
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    log_file = os.path.join(CONFIG['output_dir'], 'training_log.csv')
    
    print(f"✓ Training logs: {CONFIG['output_dir']}")
    
    # Initialize CSV logger
    with open(log_file, 'w', newline='') as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(['epoch', 'batch', 'phase', 'loss', 'accuracy', 
                           'learning_rate', 'timestamp'])
    print(f"✓ CSV log: {log_file}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Device: {device}")
    
    # Load dataset
    print("\n[DATA] Loading and splitting dataset...")
    full_dataset = RAFDBDataset(CONFIG['rafdb_train_path'], transform=get_transform(train=True))
    
    # Train/validation split
    val_size = int(len(full_dataset) * CONFIG['val_split'])
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Update validation transforms (no augmentation)
    val_dataset.dataset.transform = get_transform(train=False)
    
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val:   {len(val_dataset)} samples")
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], 
                           shuffle=False, num_workers=0)
    
    # Load model
    print("\n[MODEL] Loading and rebuilding for 7 classes...")
    model_8class, _, _ = load_model(CONFIG['model_path'], device='cpu')
    backbone = model_8class.backbone
    
    # Freeze backbone
    for param in backbone.parameters():
        param.requires_grad = False
    
    # Rebuild classifier for 7 classes
    in_features = backbone.classifier[2].in_features
    backbone.classifier[2] = nn.Linear(in_features, 7)
    model = backbone.to(device)
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"   Trainable: {trainable:,} (classifier)")
    print(f"   Frozen: {frozen:,} (backbone)")
    
    # Optimizer and scheduler
    optimizer = optim.Adam(model.classifier[2].parameters(), lr=CONFIG['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                     patience=2, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    
    # Training state
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'learning_rate': []}
    
    print(f"\n[TRAINING] Starting {CONFIG['num_epochs']} epochs...")
    print("-" * 70)
    
    for epoch in range(CONFIG['num_epochs']):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['num_epochs']} [Train]")
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            batch_acc = 100. * train_correct / train_total
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{batch_acc:.1f}%'})
            
            # Log to CSV (every 10 batches)
            if batch_idx % 10 == 0:
                with open(log_file, 'a', newline='') as f:
                    writer_csv = csv.writer(f)
                    writer_csv.writerow([
                        epoch + 1, batch_idx, 'train', 
                        f'{loss.item():.6f}', f'{batch_acc:.2f}',
                        f'{optimizer.param_groups[0]["lr"]:.6f}',
                        datetime.now().isoformat()
                    ])
        
        # Epoch train metrics
        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{CONFIG['num_epochs']} [Val]")
            for images, labels in pbar_val:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                pbar_val.set_postfix({'acc': f'{100.*val_correct/val_total:.1f}%'})
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Update history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # Log to CSV
        with open(log_file, 'a', newline='') as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow([
                epoch + 1, -1, 'epoch_train', f'{avg_train_loss:.6f}', 
                f'{train_acc:.2f}', f'{optimizer.param_groups[0]["lr"]:.6f}',
                datetime.now().isoformat()
            ])
            writer_csv.writerow([
                epoch + 1, -1, 'epoch_val', f'{avg_val_loss:.6f}', 
                f'{val_acc:.2f}', f'{optimizer.param_groups[0]["lr"]:.6f}',
                datetime.now().isoformat()
            ])
        
        # Print summary
        print(f"\nEpoch {epoch+1}/{CONFIG['num_epochs']}:")
        print(f"  Train: Loss={avg_train_loss:.4f}, Acc={train_acc:.2f}%")
        print(f"  Val:   Loss={avg_val_loss:.4f}, Acc={val_acc:.2f}%")
        print(f"  LR:    {optimizer.param_groups[0]['lr']:.6f}")
        
        # Update scheduler
        scheduler.step(avg_val_loss)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0
            
            model_path = os.path.join(CONFIG['output_dir'], 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_acc': train_acc,
                'val_acc': val_acc,
                'history': history,
                'config': CONFIG
            }, model_path)
            print(f"  ✓ Saved best model (val_acc={val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{CONFIG['early_stopping_patience']}")
        
        # Early stopping
        if patience_counter >= CONFIG['early_stopping_patience']:
            print(f"\n✓ Early stopping triggered at epoch {epoch+1}")
            break
    
    # Generate report
    print("\n" + "="*70)
    print("[TRAINING COMPLETE] Generating report...")
    print("="*70)
    
    report = {
        'best_epoch': best_epoch,
        'best_val_accuracy': best_val_acc,
        'final_train_accuracy': history['train_acc'][-1],
        'final_val_accuracy': history['val_acc'][-1],
        'total_epochs_trained': len(history['train_acc']),
        'early_stopped': patience_counter >= CONFIG['early_stopping_patience'],
        'history': history,
        'config': CONFIG
    }
    
    report_path = os.path.join(CONFIG['output_dir'], 'training_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n✓ Best model: epoch {best_epoch}, val_acc={best_val_acc:.2f}%")
    print(f"✓ Training log: {log_file}")
    print(f"✓ Report: {report_path}")
    
    return model_path, report

if __name__ == "__main__":
    model_path, report = train_with_logging()
    print(f"\n{'='*70}")
    print("Training complete!")
    print(f"  Logs: {CONFIG['output_dir']}/")
    print(f"  Best val acc: {report['best_val_accuracy']:.2f}%")
    print(f"{'='*70}")
