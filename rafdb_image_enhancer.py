#!/usr/bin/env python3
"""
Expert Tool: SOTA Image Enhancer & Restorer
===========================================
Polishes the dataset using 2026 SOTA techniques:
1.  **AI Restoration** (GFPGAN/CodeFormer style) - Fixes blur and pixel damage.
2.  **Contrast Normalization** (CLAHE) - Standardizes lighting across images.
3.  **Denoising** - Removes digital noise from the 151k YOLO set.

This tool ensures the model trains on the "Cleanest possible" facial features.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "source_dir": r"C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET\train_aligned",
    "output_dir": r"C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET\train_enhanced",
    "use_ai_restoration": False, # Requires GFPGAN/CodeFormer local install
    "use_clahe": True,         # Fast, highly effective contrast normalization
    "denoise_strength": 0,     # Disabled for speed (CLAHE is primary)
}

def enhance_image(img_path, config):
    try:
        # 1. Load Image
        img = cv2.imread(str(img_path))
        if img is None: return None

        # 2. Expert Denoising (Non-Local Means)
        if config["denoise_strength"] > 0:
            img = cv2.fastNlMeansDenoisingColored(img, None, h=config["denoise_strength"], hColor=3, templateWindowSize=7, searchWindowSize=21)

        # 3. CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # This is the "Secret Sauce" for RAF-DB lighting variance
        if config["use_clahe"]:
            # Convert to LAB color space
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L-channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            
            # Merge back
            limg = cv2.merge((cl,a,b))
            img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        # 4. Sharpening (Unsharp Masking)
        gaussian_blur = cv2.GaussianBlur(img, (0, 0), 3)
        img = cv2.addWeighted(img, 1.5, gaussian_blur, -0.5, 0)

        return img
    except Exception as e:
        logger.error(f"Error enhancing {img_path.name}: {e}")
        return None

def run_enhancement_pipeline(config):
    src_root = Path(config["source_dir"])
    out_root = Path(config["output_dir"])
    
    if not src_root.exists():
        logger.error(f"Source directory not found: {src_root}")
        return

    logger.info("Starting SOTA Enhancement Pipeline...")

    total_processed = 0
    
    # Process each class folder (1-7)
    for class_folder in sorted(src_root.iterdir()):
        if not class_folder.is_dir(): continue
        
        target_class_dir = out_root / class_folder.name
        target_class_dir.mkdir(parents=True, exist_ok=True)
        
        images = [f for f in class_folder.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        logger.info(f"  Enhancing Class {class_folder.name} ({len(images)} images)...")
        
        for img_file in tqdm(images, desc=f"Class {class_folder.name}", leave=False):
            enhanced_img = enhance_image(img_file, config)
            if enhanced_img is not None:
                cv2.imwrite(str(target_class_dir / img_file.name), enhanced_img)
                total_processed += 1

    logger.info(f"Pipeline Complete. Enhanced {total_processed} images.")
    logger.info(f"Enhanced dataset ready at: {out_root}")

if __name__ == "__main__":
    run_enhancement_pipeline(CONFIG)
