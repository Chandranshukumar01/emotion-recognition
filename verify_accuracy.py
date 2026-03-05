"""
Model Accuracy Verification + FER+ Dataset Setup
Verify claimed 88.53% vs actual performance, then apply your research fixes.
"""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json

from emotion_model import load_model, EmotionConvNeXt, EMOTIONS_7


class FER2013Dataset(Dataset):
    """Standard FER2013 7-class dataset (pixels in CSV)."""
    
    def __init__(self, csv_path, split='train', transform=None):
        self.transform = transform
        self.samples = []
        
        if not Path(csv_path).exists():
            print(f"[FER2013] CSV not found: {csv_path}")
            return
        
        df = pd.read_csv(csv_path)
        
        # Map Usage to split
        if 'Usage' in df.columns:
            usage_map = {'Training': 'train', 'PublicTest': 'val', 'PrivateTest': 'test'}
            df = df[df['Usage'].map(usage_map) == split]
        
        # Find columns
        pixel_col = 'pixels' if 'pixels' in df.columns else ' pixels' if ' pixels' in df.columns else None
        emotion_col = 'emotion' if 'emotion' in df.columns else df.columns[0]
        
        for _, row in df.iterrows():
            try:
                emotion = int(row[emotion_col])
                if emotion < 7:  # Only 0-6 (7 classes)
                    pixels = np.array(row[pixel_col].split(), dtype=np.uint8).reshape(48, 48)
                    self.samples.append((pixels, emotion))
            except:
                continue
        
        print(f"[FER2013] Loaded {len(self.samples)} {split} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        pixels, label = self.samples[idx]
        img = np.stack([pixels] * 3, axis=-1)  # Grayscale to RGB
        img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        
        return img, label


class FERPlusDataset(Dataset):
    """FER+ 8-class dataset (requires fer2013new.csv)."""
    
    def __init__(self, fer2013_csv, ferplus_csv, split='train', transform=None):
        self.transform = transform
        self.samples = []
        
        if not Path(ferplus_csv).exists():
            print(f"[FER+] FER+ labels not found: {ferplus_csv}")
            print("[FER+] Download from: https://github.com/microsoft/FERPlus")
            return
        
        # Load FER2013 pixels
        fer_df = pd.read_csv(fer2013_csv)
        plus_df = pd.read_csv(ferplus_csv)
        
        # Map Usage to split
        usage_map = {'Training': 'train', 'PublicTest': 'val', 'PrivateTest': 'test'}
        
        for idx, row in fer_df.iterrows():
            usage = row.get('Usage', 'Training')
            if usage_map.get(usage) != split:
                continue
            
            # Get FER+ labels (columns: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt, unknown, NF)
            plus_row = plus_df.iloc[idx]
            
            # Find majority vote (excluding unknown=8 and NF=9)
            votes = [plus_row[i] for i in range(8)]  # 0-7 are valid emotions
            max_vote = max(votes)
            
            # Only use if clear majority and not unknown/NF
            if max_vote > 0 and plus_row[8] == 0 and plus_row[9] == 0:  # No unknown/NF votes
                emotion = votes.index(max_vote)
                
                # Get pixels
                pixels = np.array(row['pixels'].split(), dtype=np.uint8).reshape(48, 48)
                self.samples.append((pixels, emotion))
        
        print(f"[FER+] Loaded {len(self.samples)} {split} samples (8-class)")
        
        # Show distribution
        counts = [0] * 8
        for _, label in self.samples:
            counts[label] += 1
        
        emotions = ['neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear', 'contempt']
        print("[FER+] Class distribution:")
        for i, (emotion, count) in enumerate(zip(emotions, counts)):
            print(f"  {emotion}: {count} ({100*count/len(self.samples):.1f}%)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        pixels, label = self.samples[idx]
        img = np.stack([pixels] * 3, axis=-1)
        img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        
        return img, label


def verify_model_accuracy(model_path, dataset_type='fer2013', data_dir=None, split='test'):
    """
    Verify claimed accuracy vs real performance on test data.
    
    Args:
        model_path: Path to checkpoint
        dataset_type: 'fer2013' (7-class) or 'ferplus' (8-class)
        data_dir: Directory containing dataset
        split: 'train', 'val', or 'test'
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model
    print(f"\n{'='*60}")
    print(f"VERIFYING: {Path(model_path).name}")
    print(f"{'='*60}")
    
    model, device, num_classes = load_model(model_path, device=device)
    
    # Get claimed accuracy from checkpoint
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    claimed_acc = ckpt.get('accuracy', ckpt.get('val_acc', 'N/A'))
    print(f"Claimed accuracy: {claimed_acc}")
    print(f"Model classes: {num_classes}")
    
    # Setup transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    dataset = None
    if dataset_type == 'fer2013':
        csv_path = Path(data_dir) / 'fer2013.csv' if data_dir else 'fer2013.csv'
        if csv_path.exists():
            dataset = FER2013Dataset(csv_path, split=split, transform=transform)
    elif dataset_type == 'ferplus':
        fer2013_csv = Path(data_dir) / 'fer2013.csv'
        ferplus_csv = Path(data_dir) / 'fer2013new.csv'
        if ferplus_csv.exists():
            dataset = FERPlusDataset(fer2013_csv, ferplus_csv, split=split, transform=transform)
    
    if dataset is None or len(dataset) == 0:
        print(f"\n⚠️  Dataset not found. Cannot verify accuracy.")
        print(f"   Expected: {dataset_type} data in {data_dir or 'current directory'}")
        return None
    
    # Evaluate
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    print(f"\nEvaluating on {len(dataset)} {split} samples...")
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    real_acc = accuracy_score(all_labels, all_preds) * 100
    
    print(f"\n{'='*60}")
    print(f"RESULTS:")
    print(f"{'='*60}")
    print(f"Claimed accuracy: {claimed_acc if claimed_acc != 'N/A' else 'N/A'}")
    print(f"REAL accuracy:    {real_acc:.2f}%")
    
    if claimed_acc != 'N/A':
        diff = real_acc - claimed_acc
        print(f"Difference:       {diff:+.2f}%")
        if abs(diff) < 2:
            print("✅ VERIFIED: Claimed accuracy matches real performance")
        elif diff > 0:
            print("⚠️  Real accuracy is BETTER than claimed")
        else:
            print("❌ Real accuracy is WORSE than claimed (possible overfit)")
    
    # Per-class accuracy
    print(f"\nPer-class accuracy:")
    emotions = EMOTIONS_7 if num_classes == 7 else ['neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear', 'contempt']
    
    for i in range(min(num_classes, 8)):
        mask = all_labels == i
        if mask.sum() > 0:
            class_acc = (all_preds[mask] == i).mean() * 100
            print(f"  {emotions[i]:<12}: {class_acc:>5.1f}% ({mask.sum()} samples)")
    
    # Save report
    report = {
        'model': str(model_path),
        'claimed_accuracy': claimed_acc,
        'real_accuracy': real_acc,
        'dataset': dataset_type,
        'split': split,
        'num_samples': len(dataset),
        'per_class': {}
    }
    
    for i in range(min(num_classes, 8)):
        mask = all_labels == i
        if mask.sum() > 0:
            report['per_class'][emotions[i]] = {
                'accuracy': float((all_preds[mask] == i).mean() * 100),
                'samples': int(mask.sum())
            }
    
    return report


def check_contempt_class(data_dir=None):
    """Check if contempt class (label 7) exists in dataset."""
    print(f"\n{'='*60}")
    print("CHECKING FOR CONTEMPT CLASS (Label 7)")
    print(f"{'='*60}")
    
    # Check FER2013
    fer2013_csv = Path(data_dir) / 'fer2013.csv' if data_dir else 'fer2013.csv'
    if fer2013_csv.exists():
        df = pd.read_csv(fer2013_csv)
        
        # Count emotions
        if 'emotion' in df.columns:
            emotion_counts = df['emotion'].value_counts().sort_index()
            print(f"\nFER2013 emotion distribution:")
            emotions_7 = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
            for i in range(7):
                count = emotion_counts.get(i, 0)
                print(f"  {i} ({emotions_7[i]:<12}): {count} samples")
            
            contempt_count = emotion_counts.get(7, 0)
            print(f"\n  7 (contempt): {contempt_count} samples")
            
            if contempt_count == 0:
                print("\n⚠️  NO CONTEMPT CLASS in FER2013")
                print("   You need FER+ dataset for 8-class training")
    
    # Check FER+
    ferplus_csv = Path(data_dir) / 'fer2013new.csv' if data_dir else 'fer2013new.csv'
    if ferplus_csv.exists():
        print(f"\n✅ FER+ labels found: {ferplus_csv}")
        print("   Run verify_model_accuracy with dataset_type='ferplus'")
    else:
        print(f"\n❌ FER+ labels NOT found: {ferplus_csv}")
        print("   Download from: https://github.com/microsoft/FERPlus")


if __name__ == '__main__':
    import sys
    
    print("="*60)
    print("Model Accuracy Verification + Dataset Checker")
    print("="*60)
    
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python verify_accuracy.py check                    # Check dataset")
        print("  python verify_accuracy.py verify <model.pth>         # Verify model")
        print("\nExamples:")
        print("  python verify_accuracy.py verify 'New folder/ensemble_seed123_acc_88.53_epoch_28.pth'")
        sys.exit(1)
    
    if sys.argv[1] == 'check':
        check_contempt_class()
    
    elif sys.argv[1] == 'verify' and len(sys.argv) > 2:
        model_path = sys.argv[2]
        data_dir = sys.argv[3] if len(sys.argv) > 3 else None
        
        # Auto-detect dataset type based on available files
        dataset_type = 'fer2013'
        if data_dir and Path(data_dir).exists():
            if (Path(data_dir) / 'fer2013new.csv').exists():
                dataset_type = 'ferplus'
        
        verify_model_accuracy(model_path, dataset_type=dataset_type, data_dir=data_dir)
    
    else:
        print("Unknown command")
