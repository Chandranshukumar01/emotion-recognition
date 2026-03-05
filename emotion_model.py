"""
Standalone Facial Emotion Recognition Model
ConvNeXt-Tiny with 8-class FER+ classification

Usage:
    from emotion_model import load_model, predict, EMOTIONS
    
    model = load_model('models/emotion_convnext_fixed_20260301_123024.pth')
    emotion, confidence = predict(model, image_path)
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
from typing import Tuple, Union

# FER+ standard label order (8-class)
EMOTIONS_8 = ['neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear', 'contempt']
# 7-class version (no contempt) - used by trained models
EMOTIONS_7 = ['neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear']
# Default to 7-class for backward compatibility with trained models
EMOTIONS = EMOTIONS_7

class EmotionConvNeXt(nn.Module):
    """ConvNeXt-Tiny for 8-class facial emotion recognition"""
    
    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.backbone = models.convnext_tiny(weights='IMAGENET1K_V1')
        self.backbone.classifier[2] = nn.Linear(
            self.backbone.classifier[2].in_features, 
            num_classes
        )
        
    def forward(self, x):
        return self.backbone(x)

# Standard preprocessing
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def load_model(model_path: str = None, num_classes: int = None, device: str = 'auto') -> Tuple[nn.Module, str, int]:
    """
    Load trained emotion recognition model
    
    Args:
        model_path: Path to model weights
        num_classes: Force specific class count (auto-detected if None)
        device: 'cuda', 'cpu', or 'auto'
    
    Returns:
        Tuple of (model, device, actual_num_classes)
    """
    if model_path is None:
        script_dir = Path(__file__).parent
        # Try to find any .pth file in models/ or New folder/
        for search_dir in ['models', 'New folder']:
            model_dir = script_dir / search_dir
            if model_dir.exists():
                pth_files = list(model_dir.glob('*.pth'))
                if pth_files:
                    model_path = pth_files[0]
                    break
        if model_path is None:
            raise FileNotFoundError("No .pth model found in models/ or New folder/")
    
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Auto device selection
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load checkpoint first to detect architecture
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    
    # Extract state dict
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Auto-detect number of classes from checkpoint
    detected_classes = None
    for key in ['head.fc.weight', 'classifier.2.weight', 'fc.weight', 'backbone.classifier.2.weight']:
        if key in state_dict:
            detected_classes = state_dict[key].shape[0]
            print(f"[load_model] Detected {detected_classes} classes from {key}")
            break
    
    if num_classes is None:
        num_classes = detected_classes or 7  # Default to 7 if can't detect
    
    # Create model with correct class count
    model = EmotionConvNeXt(num_classes=num_classes)
    
    # Handle naming mismatch: checkpoint uses 'head.fc', model uses 'classifier.2'
    # Create mapping
    mapped_state = {}
    for key, value in state_dict.items():
        # Map head.fc -> classifier.2
        if key.startswith('head.'):
            new_key = key.replace('head.', 'backbone.classifier.2.')
            mapped_state[new_key] = value
        # Keep backbone layers as-is
        elif key.startswith('stages.') or key.startswith('stem.') or key.startswith('norm.'):
            new_key = f'backbone.{key}'
            mapped_state[new_key] = value
        else:
            mapped_state[key] = value
    
    # Load with strict=False to handle any remaining mismatches
    missing, unexpected = model.load_state_dict(mapped_state, strict=False)
    if missing:
        print(f"[load_model] Missing keys (new layers): {len(missing)}")
    if unexpected:
        print(f"[load_model] Unexpected keys (old layers): {len(unexpected)}")
    
    model.to(device)
    model.eval()
    
    print(f"[load_model] Loaded {num_classes}-class model from {model_path}")
    print(f"[load_model] Accuracy: {checkpoint.get('accuracy', checkpoint.get('val_acc', 'N/A'))}")
    
    return model, device, num_classes

def predict(model: nn.Module, image: Union[str, Image.Image], 
            device: str = 'cpu', num_classes: int = 7) -> Tuple[str, float, dict]:
    """
    Predict emotion from image
    
    Args:
        model: Loaded EmotionConvNeXt model
        image: Path to image or PIL Image
        device: Device to run inference on
        num_classes: Number of classes (7 or 8)
    
    Returns:
        Tuple of (emotion_name, confidence, all_probabilities)
    """
    transform = get_transform()
    
    # Load image if path provided
    if isinstance(image, (str, Path)):
        image = Image.open(image).convert('RGB')
    
    # Preprocess
    tensor = transform(image).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
    
    # Get prediction
    conf, idx = probs.max(0)
    emotions_list = EMOTIONS_7 if num_classes == 7 else EMOTIONS_8
    emotion = emotions_list[idx.item()]
    
    # All probabilities as dict
    prob_dict = {emotions_list[i]: probs[i].item() for i in range(len(emotions_list))}
    
    return emotion, conf.item(), prob_dict

def predict_batch(model: nn.Module, images: list, device: str = 'cpu') -> list:
    """
    Predict emotions for batch of images
    
    Args:
        model: Loaded model
        images: List of image paths or PIL Images
        device: Device to run on
    
    Returns:
        List of (emotion, confidence, probs_dict) tuples
    """
    transform = get_transform()
    
    # Load and preprocess all images
    tensors = []
    for img in images:
        if isinstance(img, (str, Path)):
            img = Image.open(img).convert('RGB')
        tensor = transform(img)
        tensors.append(tensor)
    
    # Stack into batch
    batch = torch.stack(tensors).to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(batch)
        probs = torch.softmax(outputs, dim=1)
    
    # Process results
    results = []
    for i in range(len(images)):
        conf, idx = probs[i].max(0)
        emotion = EMOTIONS[idx.item()]
        prob_dict = {EMOTIONS[j]: probs[i][j].item() for j in range(len(EMOTIONS))}
        results.append((emotion, conf.item(), prob_dict))
    
    return results

# Backwards compatibility
EmotionConvNeXtModel = EmotionConvNeXt
