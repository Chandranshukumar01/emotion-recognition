#!/usr/bin/env python3
"""
FER+ Emotion Recognition Evaluation Script for VoiceForge
Validates actual accuracy on official FER+ test set

Usage:
    python evaluate_emotion.py --model path/to/model.pth --data data/fer_plus
    
Without trained model (baseline):
    python evaluate_emotion.py --data data/fer_plus
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from pathlib import Path
import json
import sys
import argparse
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.models.emotion_convnext import EmotionConvNeXt

# FER+ Emotion labels (8 classes)
EMOTIONS = ['neutral', 'happiness', 'surprise', 'sadness', 
            'anger', 'disgust', 'fear', 'contempt']


class FERPlusDataset(Dataset):
    """FER+ dataset loader with proper label processing"""
    
    def __init__(self, data_dir, split='test', transform=None):
        self.data_dir = Path(data_dir) / f'FER2013{split.capitalize()}'
        self.transform = transform
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset not found at {self.data_dir}")
        
        # Load labels
        label_file = self.data_dir / 'label.csv'
        if not label_file.exists():
            raise FileNotFoundError(f"Label file not found: {label_file}")
            
        self.labels_df = pd.read_csv(label_file, header=None)
        self.labels_df.columns = ['image', 'labels']
        
        # Process FER+ labels (majority vote from 10 annotators)
        self.valid_samples = []
        
        for _, row in self.labels_df.iterrows():
            img_name = row['image']
            label_str = row['labels']
            
            # Parse label string: "0:1,1:0,2:0..." -> get majority
            votes = {}
            for pair in label_str.split(','):
                if ':' in pair:
                    emotion, count = pair.split(':')
                    votes[int(emotion)] = int(count)
            
            # Get majority emotion (ignore 'unknown' class 9)
            total_votes = sum(votes.values())
            if total_votes == 0:
                continue
                
            majority_emotion = max(votes.items(), key=lambda x: x[1])[0]
            if majority_emotion == 9:  # Unknown/invalid
                continue
                
            self.valid_samples.append((img_name, majority_emotion))
    
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        img_name, label = self.valid_samples[idx]
        img_path = self.data_dir / img_name
        
        # Load image (48x48 grayscale -> RGB)
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label


def evaluate_model(model_path=None, data_dir='data/fer_plus', batch_size=32):
    """Run full evaluation on FER+ test set"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating on: {device}")
    
    # Data transforms (same as training)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Load test dataset
    try:
        test_dataset = FERPlusDataset(data_dir, split='test', transform=transform)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                                shuffle=False, num_workers=4, pin_memory=True)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nTo download FER+ dataset:")
        print("1. Download FER2013 from Kaggle")
        print("2. Clone https://github.com/microsoft/FERPlus.git")
        print("3. Run: python FERPlus/generate_training_data.py -d data/fer_plus -fer fer2013.csv -ferplus fer2013new.csv")
        return None
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Load model
    model = EmotionConvNeXt(num_classes=8)
    # Load trained model if provided
    if model_path and Path(model_path).exists():
        try:
            checkpoint = torch.load(model_path, map_location=device)
            # Handle both full checkpoint dict and raw state dict
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                reported_acc = checkpoint.get('accuracy', checkpoint.get('val_acc', 0))
                print(f"Loaded checkpoint: Epoch {checkpoint.get('epoch', 'N/A')}, Accuracy: {reported_acc:.2f}%")
            else:
                state_dict = checkpoint
            model.load_state_dict(state_dict, strict=False)
            print(f"Loaded trained model: {model_path}")
        except Exception as e:
            print(f"Warning: Could not load model weights: {e}")
            print("Using ImageNet pretrained weights only")
    else:
        if model_path:
            print(f"Model file not found: {model_path}")
        print("WARNING: Using untrained model (ImageNet weights only)")
        print("Expected accuracy: ~15-20% (random guessing is 12.5%)")
    
    model = model.to(device)
    model.eval()
    
    # Evaluation
    all_preds = []
    all_labels = []
    
    print("\nRunning evaluation...")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(test_loader)} complete")
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, 
                                  target_names=EMOTIONS,
                                  labels=list(range(8)),
                                  output_dict=True)
    
    results = {
        'accuracy': float(accuracy),
        'total_samples': len(all_labels),
        'per_class_f1': {
            EMOTIONS[i]: report.get(str(i), {}).get('f1-score', 0.0) 
            for i in range(8)
        },
        'per_class_precision': {
            EMOTIONS[i]: report.get(str(i), {}).get('precision', 0.0) 
            for i in range(8)
        },
        'per_class_recall': {
            EMOTIONS[i]: report.get(str(i), {}).get('recall', 0.0) 
            for i in range(8)
        },
        'confusion_matrix': conf_matrix.tolist()
    }
    
    # Print results
    print(f"\n{'='*60}")
    print(f"FER+ Test Set Evaluation Results")
    print(f"{'='*60}")
    print(f"Overall Accuracy: {accuracy*100:.2f}%")
    
    print(f"\nPer-Class Metrics:")
    print(f"{'Emotion':<12s} {'Precision':>10s} {'Recall':>10s} {'F1-Score':>10s}")
    print("-" * 50)
    for emotion in EMOTIONS:
        p = results['per_class_precision'][emotion]
        r = results['per_class_recall'][emotion]
        f1 = results['per_class_f1'][emotion]
        print(f"{emotion:<12s} {p*100:>9.1f}% {r*100:>9.1f}% {f1*100:>9.1f}%")
    
    # Save results
    output_file = 'emotion_evaluation_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_file}")
    
    # Recommendation
    print(f"\n{'='*60}")
    if accuracy < 0.20:
        print("Status: ⚠️  UNTRAINED MODEL - Accuracy matches random guessing")
        print("Action: Train model on FER+ dataset to achieve 80%+ accuracy")
    elif accuracy < 0.60:
        print("Status: ⚠️  PARTIALLY TRAINED - Needs more epochs")
        print("Action: Continue training with data augmentation")
    elif accuracy < 0.80:
        print("Status: ✅ DECENT - Approaching competitive accuracy")
        print("Action: Fine-tune backbone for better results")
    else:
        print("Status: ✅ EXCELLENT - Production-ready accuracy")
        print("Action: Update README badge with verified accuracy")
    print(f"{'='*60}")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate VoiceForge emotion recognition on FER+')
    parser.add_argument('--model', type=str, default=None, 
                       help='Path to trained model checkpoint (.pth file)')
    parser.add_argument('--data', type=str, default='data/fer_plus',
                       help='Path to FER+ dataset directory')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for evaluation')
    args = parser.parse_args()
    
    results = evaluate_model(args.model, args.data, args.batch_size)
    
    if results:
        sys.exit(0)
    else:
        sys.exit(1)
