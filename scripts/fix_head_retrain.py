#!/usr/bin/env python3
"""
Fix Head Retrain Script
Retrain only the classifier head with correct 8-class FER+ labels.
Keeps the backbone (good features), fixes the broken classifier.

Usage:
    cd backend
    python scripts/fix_head_retrain.py

Expected: 75-85% accuracy in 10 epochs (30 min on GPU)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import sys
from pathlib import Path
from datetime import datetime

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.models.emotion_convnext import EmotionConvNeXt
from evaluate_emotion import FERPlusDataset, EMOTIONS


def fix_head_retrain(data_dir='data/fer_plus', epochs=10, batch_size=32, lr=1e-3, device=None):
    """
    Retrain only the classifier head with correct FER+ labels.
    Backbone remains frozen (preserves good ImageNet + learned features).
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"{'='*60}")
    print("VoiceForge Emotion Model - Head Retraining")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}, LR: {lr}")
    print(f"Classes: 8 (FER+ standard order)")
    print(f"Backbone: FROZEN (keeping learned features)")
    print(f"Head: RETRAINING (fixing classifier)")
    print(f"{'='*60}\n")
    
    # Initialize NEW model with 8 classes (correct FER+ order)
    model = EmotionConvNeXt(num_classes=8)
    model = model.to(device)
    
    # Try to load old 7-class model weights for backbone
    old_model_path = Path('models/emotion_convnext_88.53.pth')
    if old_model_path.exists():
        print(f"Loading backbone from: {old_model_path}")
        old_checkpoint = torch.load(old_model_path, map_location=device)
        
        # Load old state dict
        old_state = old_checkpoint.get('model_state_dict', old_checkpoint)
        
        # Filter out the old classifier weights (7 classes -> incompatible with 8)
        # Keep only backbone weights
        backbone_state = {}
        for key, value in old_state.items():
            if 'classifier.2' not in key:  # Skip the final linear layer
                backbone_state[key] = value
        
        # Load backbone weights into new model
        missing, unexpected = model.load_state_dict(backbone_state, strict=False)
        if missing:
            print(f"  New layers (expected): {len(missing)} parameters")
        if unexpected:
            print(f"  Skipped old classifier: {len(unexpected)} parameters")
        print("  Backbone weights loaded successfully")
    else:
        print(f"WARNING: Old model not found at {old_model_path}")
        print("  Using ImageNet pretrained backbone only")
    
    # Freeze backbone (all layers except classifier)
    frozen_params = 0
    trainable_params = 0
    
    for name, param in model.named_parameters():
        if 'classifier.2' in name:  # Only the final linear layer
            param.requires_grad = True
            trainable_params += param.numel()
        else:
            param.requires_grad = False
            frozen_params += param.numel()
    
    print(f"\nParameter counts:")
    print(f"  Frozen (backbone): {frozen_params:,}")
    print(f"  Trainable (head): {trainable_params:,}")
    print(f"  Total: {frozen_params + trainable_params:,}")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Load FER+ datasets
    try:
        train_dataset = FERPlusDataset(data_dir, split='train', transform=train_transform)
        val_dataset = FERPlusDataset(data_dir, split='valid', transform=val_transform)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\nTo download FER+ dataset:")
        print("1. Download FER2013 from Kaggle")
        print("2. Clone https://github.com/microsoft/FERPlus.git")
        print("3. Run: python FERPlus/generate_training_data.py -d data/fer_plus -fer fer2013.csv -ferplus fer2013new.csv")
        return None
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    
    print(f"\nDataset loaded:")
    print(f"  Train samples: {len(train_dataset):,}")
    print(f"  Val samples: {len(val_dataset):,}")
    print(f"  Classes: {EMOTIONS}")
    
    # Optimizer (only for trainable parameters)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=0.01
    )
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )
    
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    best_acc = 0.0
    best_epoch = 0
    
    print(f"\n{'='*60}")
    print("Starting head retraining...")
    print(f"{'='*60}\n")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if (batch_idx + 1) % 50 == 0:
                print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
        
        train_acc = 100 * train_correct / train_total
        avg_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch [{epoch+1:2d}/{epochs}] "
              f"Train Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Learning rate scheduling
        scheduler.step(val_acc)
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            best_path = f'models/emotion_convnext_fixed_{timestamp}.pth'
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'emotions': EMOTIONS,
            }, best_path)
            print(f"  -> New best model saved: {best_path} (val acc: {val_acc:.2f}%)")
    
    print(f"\n{'='*60}")
    print("Head retraining complete!")
    print(f"Best validation accuracy: {best_acc:.2f}% (epoch {best_epoch})")
    print(f"{'='*60}")
    
    # Final recommendation
    if best_acc >= 80:
        print("\n✅ EXCELLENT: Model is production-ready!")
        print(f"   Update README badge: {best_acc:.1f}%")
    elif best_acc >= 70:
        print("\n✅ GOOD: Model is usable, consider more epochs for 80%+")
    else:
        print("\n⚠️  Model needs more training or investigation")
    
    return best_acc


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Fix emotion model by retraining head')
    parser.add_argument('--data', type=str, default='data/fer_plus',
                       help='Path to FER+ dataset directory')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate for head training')
    args = parser.parse_args()
    
    # Check if old model exists
    if not Path('models/emotion_convnext_88.53.pth').exists():
        print("WARNING: Old model 'models/emotion_convnext_88.53.pth' not found!")
        print("Will use ImageNet pretrained backbone only.")
        print("Results may be lower than expected.\n")
    
    best_acc = fix_head_retrain(
        data_dir=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )
    
    if best_acc:
        print(f"\n{'='*60}")
        print("Next steps:")
        print(f"  1. Run evaluation: python scripts/evaluate_emotion.py")
        print(f"  2. Update model loading code to use new model")
        print(f"  3. Update README with real accuracy: {best_acc:.1f}%")
        print(f"{'='*60}")
    else:
        print("\nRetraining failed - check dataset availability")
