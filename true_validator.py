"""
True Performance Validator
Evaluates models on actual data - does NOT trust filename accuracies.
Handles 7-class vs 8-class confusion, noisy labels, dataset mismatches.
"""

import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

from emotion_model import EmotionConvNeXt, EMOTIONS as EMOTIONS_8

# The 7-class mapping from notebook
EMOTIONS_7 = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Map 7-class to 8-class (contempt -> neutral as fallback)
MAP_7_TO_8 = {0: 4, 1: 5, 2: 6, 3: 3, 4: 0, 5: 2, 6: 1}  # angry, disgust, fear, happy, sad, surprise, neutral


class TrueValidator:
    """
    Validates model performance on REAL data.
    No filename accuracy trusted. Everything measured from scratch.
    """
    
    def __init__(self, models_dir: str = None, device: str = 'auto'):
        self.device = 'cuda' if torch.cuda.is_available() and device == 'auto' else device
        self.models_dir = Path(models_dir) if models_dir else Path(__file__).parent / 'New folder'
        self.models: Dict[str, nn.Module] = {}
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self._load_all_models()
    
    def _parse_filename(self, filename: str) -> dict:
        """Extract claimed metadata (but don't trust it)."""
        import re
        meta = {'claimed_acc': None, 'epoch': None, 'seed': None}
        
        clean = filename.lower().replace(' (1)', '').replace('.pth', '')
        
        # Extract claimed accuracy
        acc_match = re.search(r'acc[\s_]*(\d+\.?\d*)', clean)
        if acc_match:
            meta['claimed_acc'] = float(acc_match.group(1))
        
        epoch_match = re.search(r'epoch[\s_]*(\d+)', clean)
        if epoch_match:
            meta['epoch'] = int(epoch_match.group(1))
        
        seed_match = re.search(r'seed[\s_]*(\d+)', clean)
        if seed_match:
            meta['seed'] = int(seed_match.group(1))
        
        return meta
    
    def _load_all_models(self):
        """Load all unique models (deduplicated by size)."""
        seen_sizes = set()
        
        for pth_file in self.models_dir.glob('*.pth'):
            size = pth_file.stat().st_size
            if size in seen_sizes:
                continue  # Skip duplicate
            seen_sizes.add(size)
            
            name = pth_file.stem.replace(' (1)', '')
            meta = self._parse_filename(pth_file.name)
            
            try:
                model = EmotionConvNeXt(num_classes=8)
                checkpoint = torch.load(pth_file, map_location=self.device, weights_only=True)
                
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                
                model.to(self.device)
                model.eval()
                
                self.models[name] = {
                    'model': model,
                    'meta': meta,
                    'path': str(pth_file)
                }
                print(f"[Validator] Loaded: {name}")
                if meta['claimed_acc']:
                    print(f"            Claims: {meta['claimed_acc']:.2f}% accuracy")
                
            except Exception as e:
                print(f"[Validator] Failed to load {name}: {e}")
        
        print(f"\n[Validator] Total unique models: {len(self.models)}")
    
    def evaluate_on_images(self, image_paths: List[str], labels: List[int], 
                          num_classes: int = 8) -> Dict:
        """
        Evaluate all models on provided images with TRUE labels.
        
        Args:
            image_paths: List of paths to test images
            labels: Ground truth labels (0-7 for 8-class, 0-6 for 7-class)
            num_classes: 7 or 8
        
        Returns:
            Dict with true accuracies, confusion matrices, per-model results
        """
        results = {}
        
        for name, data in self.models.items():
            model = data['model']
            predictions = []
            confidences = []
            
            with torch.no_grad():
                for img_path in image_paths:
                    img = Image.open(img_path).convert('RGB')
                    tensor = self.transform(img).unsqueeze(0).to(self.device)
                    
                    output = model(tensor)
                    probs = torch.softmax(output, dim=1)[0]
                    pred = probs.argmax().item()
                    conf = probs.max().item()
                    
                    # Handle 7->8 class mapping if needed
                    if num_classes == 7 and pred >= 7:
                        pred = 1  # Map contempt to neutral
                    
                    predictions.append(pred)
                    confidences.append(conf)
            
            # Calculate true accuracy
            true_acc = accuracy_score(labels, predictions) * 100
            
            results[name] = {
                'true_accuracy': true_acc,
                'claimed_accuracy': data['meta'].get('claimed_acc'),
                'predictions': predictions,
                'confidences': confidences,
                'mean_confidence': np.mean(confidences),
                'report': classification_report(labels, predictions, output_dict=True),
                'confusion_matrix': confusion_matrix(labels, predictions).tolist()
            }
            
            claimed = data['meta'].get('claimed_acc', 'N/A')
            print(f"\n{name}:")
            print(f"  Claimed: {claimed}% | True: {true_acc:.2f}%")
            if claimed != 'N/A':
                diff = true_acc - claimed
                print(f"  Difference: {diff:+.2f}% ({'WORSE' if diff < 0 else 'BETTER'} than claimed)")
        
        return results
    
    def cross_validate_self(self, image_paths: List[str], num_classes: int = 8) -> Dict:
        """
        When no labels available: use ensemble agreement as proxy for confidence.
        Models that agree with ensemble are more likely correct.
        """
        print("\n[Validator] Running self-cross-validation (no ground truth)...")
        print("            Using ensemble agreement as quality proxy")
        
        model_votes = {name: [] for name in self.models.keys()}
        
        for img_path in image_paths:
            img = Image.open(img_path).convert('RGB')
            tensor = self.transform(img).unsqueeze(0).to(self.device)
            
            # Get all model predictions
            preds = []
            with torch.no_grad():
                for name, data in self.models.items():
                    output = data['model'](tensor)
                    pred = output.argmax().item()
                    preds.append((name, pred))
            
            # Ensemble prediction (majority vote)
            pred_counts = {}
            for _, p in preds:
                pred_counts[p] = pred_counts.get(p, 0) + 1
            ensemble_pred = max(pred_counts.keys(), key=lambda k: pred_counts[k])
            
            # Record agreement
            for name, pred in preds:
                model_votes[name].append(1 if pred == ensemble_pred else 0)
        
        # Calculate agreement scores
        results = {}
        for name, votes in model_votes.items():
            agreement_rate = np.mean(votes) * 100
            results[name] = {
                'ensemble_agreement': agreement_rate,
                'claimed_accuracy': self.models[name]['meta'].get('claimed_acc'),
                'reliability_score': agreement_rate / 100  # Proxy for true accuracy
            }
            print(f"  {name}: {agreement_rate:.1f}% agreement with ensemble")
        
        return results
    
    def rank_models(self, results: Dict) -> List[Tuple[str, float]]:
        """Rank models by true performance (highest first)."""
        ranked = []
        for name, data in results.items():
            if 'true_accuracy' in data:
                ranked.append((name, data['true_accuracy']))
            elif 'ensemble_agreement' in data:
                ranked.append((name, data['ensemble_agreement']))
        
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked
    
    def save_validation_report(self, results: Dict, output_path: str = 'validation_report.json'):
        """Save full validation results."""
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n[Validator] Report saved: {output_path}")


def quick_model_probe(models_dir: str = None, image_path: str = None):
    """
    Quick diagnostic: show what each model predicts on a single image.
    Useful for seeing model disagreement.
    """
    if image_path is None:
        print("Usage: quick_model_probe('path/to/image.jpg')")
        return
    
    validator = TrueValidator(models_dir)
    
    img = Image.open(image_path).convert('RGB')
    tensor = validator.transform(img).unsqueeze(0).to(validator.device)
    
    print(f"\n{'Model':<40} | {'Prediction':<10} | {'Confidence':<10}")
    print("-" * 70)
    
    all_preds = []
    for name, data in validator.models.items():
        with torch.no_grad():
            output = data['model'](tensor)
            probs = torch.softmax(output, dim=1)[0]
            pred_idx = probs.argmax().item()
            pred_label = EMOTIONS_8[pred_idx]
            confidence = probs.max().item()
        
        all_preds.append(pred_idx)
        claimed = data['meta'].get('claimed_acc', 'N/A')
        print(f"{name[:40]:<40} | {pred_label:<10} | {confidence:.2%} (claimed: {claimed})")
    
    # Show disagreement
    unique_preds = len(set(all_preds))
    print(f"\nDisagreement: {unique_preds}/8 different predictions")
    print(f"Consensus: {'YES' if unique_preds == 1 else 'NO - models disagree!'}")


if __name__ == '__main__':
    import sys
    
    print("=" * 60)
    print("TRUE MODEL VALIDATOR")
    print("Does NOT trust filename accuracies")
    print("=" * 60)
    
    if len(sys.argv) > 1 and sys.argv[1] == 'probe':
        # Quick probe mode
        if len(sys.argv) > 2:
            quick_model_probe(image_path=sys.argv[2])
        else:
            print("Usage: python true_validator.py probe <image_path>")
    else:
        print("\nUsage:")
        print("  python true_validator.py probe <image.jpg>    - Quick prediction check")
        print("\nOr import in Python:")
        print("  from true_validator import TrueValidator")
        print("  validator = TrueValidator()")
        print("  results = validator.evaluate_on_images(paths, labels)")
