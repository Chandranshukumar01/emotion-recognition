#!/usr/bin/env python3
"""
Expert Tool: YOLO Fear Harvester
================================
Scans the 151k YOLO dataset for hidden 'Fear' and 'Disgust' samples to 
bolster the training set from 281 -> 1000+.

This solves the 'Hard Emotion' bottleneck identified in the audit.
"""

import os
import shutil
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "yolo_root": r"C:\facial recogintion\download\9 Facial Expressions YOLO",
    "target_root": r"C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET\train",
    # Maps YOLO folder names to our RAF-DB class IDs
    "class_map": {
        "fear": "2",
        "disgust": "3",
        "angry": "6",
    }
}

def harvest_emotions(config):
    yolo_path = Path(config["yolo_root"])
    if not yolo_path.exists():
        logger.error(f"YOLO dataset not found at {yolo_path}. Extraction might still be running.")
        return

    logger.info("Starting Expert Harvesting process...")
    
    total_harvested = 0
    
    # YOLO typically structured as folders by emotion name
    for emotion_name, class_id in config["class_map"].items():
        harvest_dir = yolo_path / emotion_name
        if not harvest_dir.exists():
            # Try recursive search in case structure is nested
            harvest_dirs = list(yolo_path.rglob(f"*{emotion_name}*"))
        else:
            harvest_dirs = [harvest_dir]
            
        target_dir = Path(config["target_root"]) / class_id
        target_dir.mkdir(parents=True, exist_ok=True)
        
        emotion_count = 0
        for h_dir in harvest_dirs:
            if h_dir.is_dir():
                for img_file in h_dir.iterdir():
                    if img_file.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                        # Copy to train set with a prefix to avoid name collisions
                        dest_name = f"harvester_yolo_{img_file.name}"
                        dest_path = target_dir / dest_name
                        
                        if not dest_path.exists():
                            shutil.copy2(img_file, dest_path)
                            emotion_count += 1
                            total_harvested += 1
                            
        logger.info(f"  Harvested {emotion_count} new images for Class {class_id} ({emotion_name})")

    logger.info(f"Successfully bolstered dataset with {total_harvested} SOTA samples.")

if __name__ == "__main__":
    # Wait for extraction to be mostly done before running
    harvest_emotions(CONFIG)
