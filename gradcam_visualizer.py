#!/usr/bin/env python3
"""
Expert Tool: Grad-CAM Explainable AI (XAI)
==========================================
Generates heatmaps showing exactly WHICH facial pixels caused the model 
to predict a specific emotion.

Essential for Stage 5 (Explainability) of the Project Strategy.
"""

import os
import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "checkpoint": r"C:\facial recogintion\ensemble_seed123_acc_88.53_epoch_28.pth",
    "image_path": r"C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET\test\2\test_0001.jpg", # Test sample
    "output_dir": r"C:\facial recogintion\xai_results",
    "classes": ["Surprise", "Fear", "Disgust", "Happy", "Sad", "Angry", "Neutral"]
}

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x):
        return self.model(x)

def run_gradcam_audit(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(config["output_dir"]).mkdir(exist_ok=True)
    
    # 1. Load Model (ConvNeXt-Tiny)
    model = models.convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 7)
    
    ckpt = torch.load(config["checkpoint"], map_location=device, weights_only=True)
    sd = ckpt.get('model_state_dict', ckpt)
    adapted = {k.replace("backbone.", ""): v for k, v in sd.items()}
    model.load_state_dict(adapted, strict=False)
    model.to(device).eval()
    
    # Target Stage 4 for ConvNeXt
    target_layer = model.features[-1][-1] # Final conv stage
    cam = GradCAM(model, target_layer)
    
    # 2. Process Image
    img_pil = Image.open(config["image_path"]).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img_pil).unsqueeze(0).to(device)
    
    # 3. Backward Pass
    output = cam(input_tensor)
    pred_idx = output.argmax(dim=1).item()
    target_score = output[0, pred_idx]
    
    model.zero_grad()
    target_score.backward()
    
    # 4. Generate CAM
    grads = cam.gradients.cpu().data.numpy()
    acts = cam.activations.cpu().data.numpy()
    
    weights = np.mean(grads, axis=(2, 3))[0, :]
    heatmap = np.zeros(acts.shape[2:], dtype=np.float32)
    
    for i, w in enumerate(weights):
        heatmap += w * acts[0, i, :, :]
        
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) + 1e-10
    
    # 5. Visualize
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    
    img_orig = cv2.resize(cv2.imread(config["image_path"]), (224, 224))
    result = cv2.addWeighted(img_orig, 0.6, heatmap_colored, 0.4, 0)
    
    out_path = Path(config["output_dir"]) / f"gradcam_{config['classes'][pred_idx]}.jpg"
    cv2.imwrite(str(out_path), result)
    print(f"XAI Report generated: {out_path}")
    print(f"Prediction: {config['classes'][pred_idx]}")

if __name__ == "__main__":
    if Path(CONFIG["image_path"]).exists():
        run_gradcam_audit(CONFIG)
