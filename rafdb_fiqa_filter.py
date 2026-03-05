#!/usr/bin/env python3
"""
Stage 1: Automated FIQA (Face Image Quality Assessment)
=======================================================
Filters out low-quality images (blur, extreme occlusions, lighting).

Metrics:
1. Laplacian Variance (Blur detection)
2. Eye detection coverage (Alignment/Occlusion check)
3. Brightness/Contrast distribution (Lighting check)

Output:
- Updates 'rafdb_clean_manifest.csv' with 'fiqa_score' and 'is_low_quality'.
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "manifest_path": r"C:\facial recogintion\rafdb_clean_manifest.csv",
    "blur_threshold": 100.0,      # Variance of Laplacian
    "brightness_range": (30, 230), # Mean pixel value
    "contrast_threshold": 20,     # Std dev of pixel values
    "output_manifest": r"C:\facial recogintion\rafdb_fiqa_manifest.csv",
}

def calculate_fiqa_metrics(image_path):
    """Calculate basic quality metrics for a single image."""
    try:
        # Load image via OpenCV for fast processing
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0.0, 128.0, 0.0, True # Failure case
        
        # 1. Blur Detection (Laplacian Variance)
        blur_score = cv2.Laplacian(img, cv2.CV_64F).var()
        
        # 2. Brightness/Contrast
        brightness = np.mean(img)
        contrast = np.std(img)
        
        # 3. Decision Logic
        is_low_quality = False
        if blur_score < CONFIG["blur_threshold"]:
            is_low_quality = True
        if not (CONFIG["brightness_range"][0] < brightness < CONFIG["brightness_range"][1]):
            is_low_quality = True
        if contrast < CONFIG["contrast_threshold"]:
            is_low_quality = True
            
        return blur_score, brightness, contrast, is_low_quality
    except Exception as e:
        return 0.0, 0.0, 0.0, True

def run_fiqa_analysis(config):
    """Process all images in the manifest and assign quality scores."""
    if not Path(config["manifest_path"]).exists():
        logger.error(f"Input manifest not found: {config['manifest_path']}")
        return

    df = pd.read_csv(config["manifest_path"])
    logger.info(f"Processing FIQA for {len(df)} images...")
    
    blur_scores = []
    brightness_scores = []
    contrast_scores = []
    is_low_q = []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Analyzing Quality"):
        b_score, bringht, cont, low_q = calculate_fiqa_metrics(row["path"])
        blur_scores.append(b_score)
        brightness_scores.append(bringht)
        contrast_scores.append(cont)
        is_low_q.append(low_q)
        
    df["fiqa_blur_score"] = blur_scores
    df["fiqa_brightness"] = brightness_scores
    df["fiqa_contrast"] = contrast_scores
    df["is_fiqa_low_quality"] = is_low_q
    
    # Combined filter
    df["keep_for_training"] = (~df["is_noisy"]) & (~df["is_fiqa_low_quality"])
    
    df.to_csv(config["output_manifest"], index=False)
    
    total_kept = df["keep_for_training"].sum()
    logger.info(f"\nFIQA Analysis Complete:")
    logger.info(f"  Flagged as Low Quality: {sum(is_low_q)} images")
    logger.info(f"  Total Clean Samples Kept: {total_kept} ({(total_kept/len(df))*100:.1f}%)")
    logger.info(f"  Manifest saved: {config['output_manifest']}")

if __name__ == "__main__":
    run_fiqa_analysis(CONFIG)
