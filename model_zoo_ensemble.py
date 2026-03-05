"""
Model Zoo Ensemble - For Noisy/Duplicate Model Checkpoints
Handles: duplicates, unknown true performance, inconsistent naming
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Union
from PIL import Image
from collections import defaultdict
import hashlib


class ModelZoo:
    """Manage collection of model checkpoints with deduplication."""
    
    def __init__(self, models_dir: str):
        self.dir = Path(models_dir)
        self.models = {}  # name -> {model, hash, meta}
        self._load_unique()
    
    def _file_hash(self, path: Path) -> str:
        """Quick hash of first/last 1MB for deduplication."""
        size = path.stat().st_size
        with open(path, 'rb') as f:
            # Hash first 1MB + size + last 1MB
            start = f.read(1024 * 1024)
            f.seek(max(0, size - 1024 * 1024))
            end = f.read(1024 * 1024)
            return hashlib.sha256(start + str(size).encode() + end).hexdigest()[:16]
    
    def _parse_meta(self, filename: str) -> dict:
        """Extract metadata from noisy filenames."""
        import re
        meta = {'claimed_acc': None, 'epoch': None, 'seed': None}
        clean = filename.lower().replace(' (1)', '').replace('.pth', '')
        
        # Extract accuracy
        if m := re.search(r'acc[\s_]*(\d+\.?\d*)', clean):
            meta['claimed_acc'] = float(m.group(1))
        
        # Extract epoch
        if m := re.search(r'epoch[\s_]*(\d+)', clean):
            meta['epoch'] = int(m.group(1))
        
        # Extract seed
        if m := re.search(r'seed[\s_]*(\d+)', clean):
            meta['seed'] = int(m.group(1))
        
        return meta
    
    def _load_unique(self):
        """Load only unique models (deduplicated by content hash)."""
        seen_hashes = {}
        
        for pth in sorted(self.dir.glob('*.pth')):
            h = self._file_hash(pth)
            
            if h in seen_hashes:
                print(f"[Zoo] Skip duplicate: {pth.name} (same as {seen_hashes[h]})")
                continue
            
            seen_hashes[h] = pth.name
            meta = self._parse_meta(pth.name)
            
            self.models[pth.stem.replace(' (1)', '')] = {
                'path': pth,
                'hash': h,
                'meta': meta
            }
        
        print(f"[Zoo] Loaded {len(self.models)} unique models from {len(list(self.dir.glob('*.pth')))} files")
    
    def get_best_by_claimed(self) -> Tuple[str, dict]:
        """Return model with highest claimed accuracy."""
        valid = [(n, m) for n, m in self.models.items() if m['meta']['claimed_acc']]
        if not valid:
            return None, None
        return max(valid, key=lambda x: x[1]['meta']['claimed_acc'])
    
    def list_models(self):
        """Print all models with metadata."""
        print(f"\n{'Model':<35} | {'Claimed':<8} | {'Epoch':<6} | {'Seed':<6}")
        print("-" * 70)
        for name, data in sorted(self.models.items()):
            m = data['meta']
            acc = f"{m['claimed_acc']:.2f}%" if m['claimed_acc'] else "???"
            epoch = str(m['epoch']) if m['epoch'] else "?"
            seed = str(m['seed']) if m['seed'] else "?"
            print(f"{name[:35]:<35} | {acc:<8} | {epoch:<6} | {seed:<6}")


class EnsemblePredictor:
    """Predict using ensemble of models with uncertainty quantification."""
    
    def __init__(self, model_zoo: ModelZoo, num_classes: int = 8, device: str = 'auto'):
        self.zoo = model_zoo
        self.num_classes = num_classes
        self.device = 'cuda' if torch.cuda.is_available() and device == 'auto' else device
        self.loaded = {}  # name -> model
        
        # Lazy load on first predict
        self.transform = None
    
    def _load_model(self, name: str):
        """Load a model checkpoint."""
        if name in self.loaded:
            return self.loaded[name]
        
        data = self.zoo.models[name]
        
        # Import here to avoid circular dependency
        from emotion_model import EmotionConvNeXt
        
        model = EmotionConvNeXt(num_classes=self.num_classes)
        checkpoint = torch.load(data['path'], map_location=self.device, weights_only=True)
        
        # Handle different checkpoint formats
        state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
        model.load_state_dict(state, strict=False)
        
        model.to(self.device)
        model.eval()
        
        self.loaded[name] = model
        return model
    
    def _get_transform(self):
        """Lazy init transform."""
        if self.transform is None:
            from torchvision import transforms
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        return self.transform
    
    def predict_single(self, model_name: str, image: Union[str, Image.Image]) -> Tuple[int, float, np.ndarray]:
        """Predict with single model. Returns (class, confidence, probs)."""
        model = self._load_model(model_name)
        
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        
        tensor = self._get_transform()(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = model(tensor)
            probs = torch.softmax(output, dim=1)[0].cpu().numpy()
        
        pred = probs.argmax()
        return pred, probs[pred], probs
    
    def predict_ensemble(self, image: Union[str, Image.Image], 
                         method: str = 'mean',
                         uncertainty_threshold: float = 0.3) -> Dict:
        """
        Ensemble prediction with uncertainty quantification.
        
        Methods:
            - 'mean': Average probabilities
            - 'weighted': Weight by claimed accuracy
            - 'best': Use single best model (by claimed accuracy)
            - 'vote': Hard majority vote
        
        Returns:
            {
                'prediction': int,
                'confidence': float,
                'uncertainty': float,  # std dev across models
                'disagreement': float,   # % models that disagree
                'method': str,
                'per_model': {name: {'pred': int, 'conf': float, 'probs': array}}
            }
        """
        # Collect predictions from all models
        all_probs = []
        all_preds = []
        per_model = {}
        
        for name in self.zoo.models.keys():
            pred, conf, probs = self.predict_single(name, image)
            all_probs.append(probs)
            all_preds.append(pred)
            per_model[name] = {
                'pred': int(pred),
                'conf': float(conf),
                'probs': probs
            }
        
        all_probs = np.array(all_probs)  # (n_models, n_classes)
        
        # Apply ensemble method
        if method == 'mean':
            ensemble_probs = all_probs.mean(axis=0)
        
        elif method == 'weighted':
            weights = []
            for name in self.zoo.models.keys():
                acc = self.zoo.models[name]['meta'].get('claimed_acc') or 50.0
                weights.append(acc / 100.0)
            weights = np.array(weights)
            weights /= weights.sum()
            ensemble_probs = np.average(all_probs, axis=0, weights=weights)
        
        elif method == 'best':
            best_name, _ = self.zoo.get_best_by_claimed()
            ensemble_probs = per_model[best_name]['probs']
        
        elif method == 'vote':
            # Hard voting
            votes = np.bincount(all_preds, minlength=self.num_classes)
            ensemble_probs = votes / votes.sum()
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        final_pred = ensemble_probs.argmax()
        confidence = ensemble_probs[final_pred]
        
        # Uncertainty metrics
        pred_std = all_probs[:, final_pred].std()  # Std dev for predicted class
        disagreement = (np.array(all_preds) != final_pred).mean()  # % disagreeing
        
        # Calibrate confidence by uncertainty
        calibrated_conf = confidence * (1 - disagreement)
        
        return {
            'prediction': int(final_pred),
            'confidence': float(confidence),
            'calibrated_confidence': float(calibrated_conf),
            'uncertainty': float(pred_std),
            'disagreement': float(disagreement),
            'method': method,
            'all_probs': ensemble_probs.tolist(),
            'per_model': per_model,
            'reliability': 'HIGH' if disagreement < 0.2 else 'MEDIUM' if disagreement < 0.5 else 'LOW'
        }
    
    def predict_smart(self, image: Union[str, Image.Image]) -> Dict:
        """
        Smart prediction: use ensemble if agreement is high, 
        otherwise fall back to best single model.
        """
        # Try ensemble first
        result = self.predict_ensemble(image, method='mean')
        
        # If high disagreement, use best single model
        if result['disagreement'] > 0.3:
            best_name, _ = self.zoo.get_best_by_claimed()
            pred, conf, probs = self.predict_single(best_name, image)
            
            return {
                'prediction': int(pred),
                'confidence': float(conf),
                'calibrated_confidence': float(conf),
                'uncertainty': 0.0,
                'disagreement': 0.0,
                'method': 'best_single_fallback',
                'fallback_reason': f'High disagreement ({result["disagreement"]:.1%})',
                'model_used': best_name,
                'reliability': 'SINGLE_MODEL'
            }
        
        return result


# Convenience functions
def quick_ensemble(image_path: str, models_dir: str = 'New folder') -> Dict:
    """One-shot ensemble prediction."""
    zoo = ModelZoo(models_dir)
    predictor = EnsemblePredictor(zoo)
    return predictor.predict_smart(image_path)


if __name__ == '__main__':
    import sys
    
    print("=" * 60)
    print("Model Zoo Ensemble")
    print("=" * 60)
    
    zoo = ModelZoo('New folder')
    zoo.list_models()
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        print(f"\n🔍 Analyzing: {image_path}")
        
        predictor = EnsemblePredictor(zoo)
        result = predictor.predict_smart(image_path)
        
        from emotion_model import EMOTIONS
        
        print(f"\n📊 RESULT:")
        print(f"  Prediction: {EMOTIONS[result['prediction']]}")
        print(f"  Confidence: {result['confidence']:.1%}")
        print(f"  Calibrated: {result['calibrated_confidence']:.1%}")
        print(f"  Reliability: {result['reliability']}")
        print(f"  Method: {result['method']}")
        
        if 'fallback_reason' in result:
            print(f"  Note: {result['fallback_reason']}")
    else:
        print("\nUsage: python model_zoo_ensemble.py <image_path>")
