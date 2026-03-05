#!/usr/bin/env python3
"""
Convert FER2013 folder structure to FER+ format with label.csv files
MANUAL CSV WRITING - NO PANDAS QUOTING ISSUES
"""

import os
import csv
import shutil
from pathlib import Path
from PIL import Image

def convert_to_ferplus_format(data_dir='data/fer_plus'):
    """Convert folder structure to FER+ format with label.csv files"""
    data_path = Path(data_dir)
    
    # FER+ emotion order: neutral=0, happiness=1, surprise=2, sadness=3, anger=4, disgust=5, fear=6, contempt=7
    emotion_to_idx = {
        'neutral': 0, 'happy': 1, 'happiness': 1, 'surprise': 2,
        'sad': 3, 'sadness': 3, 'angry': 4, 'anger': 4,
        'disgust': 5, 'fear': 6, 'contempt': 7
    }
    
    def process_split(split, fer_name):
        split_path = data_path / split
        if not split_path.exists():
            print(f"Skipping {split} - not found")
            return []
        
        fer_dir = data_path / fer_name
        fer_dir.mkdir(exist_ok=True)
        
        samples = []
        for emotion_folder in split_path.iterdir():
            if not emotion_folder.is_dir():
                continue
            
            emotion_name = emotion_folder.name.lower()
            if emotion_name not in emotion_to_idx:
                print(f"  Skipping unknown: {emotion_name}")
                continue
            
            emotion_idx = emotion_to_idx[emotion_name]
            
            for img_file in emotion_folder.glob('*'):
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.gif']:
                    new_name = f"{emotion_name}_{img_file.name}"
                    new_path = fer_dir / new_name
                    
                    try:
                        img = Image.open(img_file)
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                        img = img.resize((48, 48))
                        img.save(new_path)
                        
                        # FER+ label format: votes for each emotion 0-9 in order
                        # emotion_idx gets 10 votes, others get 0, emotion 9 (unknown) gets 0
                        votes = ['0'] * 10
                        votes[emotion_idx] = '10'
                        label_str = ','.join([f"{i}:{v}" for i, v in enumerate(votes)])
                        samples.append([new_name, label_str])
                    except Exception as e:
                        print(f"  Error: {img_file} - {e}")
        
        # Write CSV manually
        if samples:
            with open(fer_dir / 'label.csv', 'w', newline='') as f:
                writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
                writer.writerows(samples)
            print(f"Created {fer_name}: {len(samples)} images")
        return samples
    
    # Process splits
    train_samples = process_split('train', 'FER2013Train')
    process_split('test', 'FER2013Test')
    
    # Create validation (10% of train)
    if train_samples:
        train_dir = data_path / 'FER2013Train'
        valid_dir = data_path / 'FER2013Valid'
        valid_dir.mkdir(exist_ok=True)
        
        valid_samples = []
        kept_samples = []
        
        for i, sample in enumerate(train_samples):
            img_name = sample[0]
            if i % 10 == 0:
                valid_samples.append(sample)
                src = train_dir / img_name
                dst = valid_dir / img_name
                if src.exists():
                    shutil.move(str(src), str(dst))
            else:
                kept_samples.append(sample)
        
        # Rewrite CSV files
        with open(train_dir / 'label.csv', 'w', newline='') as f:
            csv.writer(f, quoting=csv.QUOTE_MINIMAL).writerows(kept_samples)
        
        with open(valid_dir / 'label.csv', 'w', newline='') as f:
            csv.writer(f, quoting=csv.QUOTE_MINIMAL).writerows(valid_samples)
        
        print(f"Created FER2013Valid: {len(valid_samples)} images")
        print(f"Updated FER2013Train: {len(kept_samples)} images")
    
    print("\n✅ Conversion complete!")

if __name__ == '__main__':
    convert_to_ferplus_format()
