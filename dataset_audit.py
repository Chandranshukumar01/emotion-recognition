#!/usr/bin/env python3
"""
Comprehensive Dataset & Sample Integrity Audit
Checks: file corruption, readability, dimensions, label consistency, duplicates
"""
import os
import sys
import json
from pathlib import Path
from collections import defaultdict
import hashlib
from PIL import Image
import numpy as np

def check_image(path):
    """Check if image is readable and not corrupted"""
    try:
        img = Image.open(path)
        img.verify()
        img = Image.open(path)
        w, h = img.size
        mode = img.mode
        return {'ok': True, 'width': w, 'height': h, 'mode': mode, 'size_bytes': os.path.getsize(path)}
    except Exception as e:
        return {'ok': False, 'error': str(e)}

def quick_hash(path, sample_size=4096):
    """Quick hash for duplicate detection"""
    try:
        with open(path, 'rb') as f:
            data = f.read(sample_size)
            size = os.path.getsize(path)
            return hashlib.md5(data + str(size).encode()).hexdigest()
    except:
        return None

def audit_rafdb():
    """Audit RAF-DB dataset"""
    print("=" * 70)
    print("AUDIT 1: RAF-DB Dataset")
    print("=" * 70)
    
    base = Path(r"e:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET")
    emotions = ['surprise', 'fear', 'disgust', 'happy', 'sad', 'angry', 'neutral']
    
    for split in ['train', 'test']:
        total_ok = 0
        total_bad = 0
        total = 0
        hashes = defaultdict(list)
        
        for i, emotion in enumerate(emotions, 1):
            folder = base / split / str(i)
            if not folder.exists():
                print(f"  MISSING: {folder}")
                continue
            
            files = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))
            ok = 0
            bad = 0
            dims = set()
            modes = set()
            sizes = []
            
            for f in files:
                info = check_image(f)
                if info['ok']:
                    ok += 1
                    dims.add((info['width'], info['height']))
                    modes.add(info['mode'])
                    sizes.append(info['size_bytes'])
                    h = quick_hash(f)
                    if h:
                        hashes[h].append(str(f))
                else:
                    bad += 1
                    print(f"    CORRUPT: {f.name} - {info['error']}")
            
            total_ok += ok
            total_bad += bad
            total += len(files)
            
            avg_kb = round(np.mean(sizes)/1024, 1) if sizes else 0
            unique_dims = len(dims)
            status = "OK" if bad == 0 else "BAD"
            print(f"  [{split}] {status} {emotion:>10}: {ok}/{len(files)} ok, {unique_dims} dim variants, modes={list(modes)}, avg={avg_kb}KB")
        
        # Check for duplicates
        duplicates = {h: paths for h, paths in hashes.items() if len(paths) > 1}
        
        print(f"\n  [{split.upper()}] TOTAL: {total_ok}/{total} ok, {total_bad} corrupt, {len(duplicates)} duplicate groups\n")

def audit_105_testset():
    """Audit the 105-sample quality-stratified test set"""
    print("=" * 70)
    print("AUDIT 2: 105-Sample Test Set")
    print("=" * 70)
    
    test_dir = Path(r"e:\test_samples_expanded")
    manifest_path = test_dir / "manifest.csv"
    
    if not manifest_path.exists():
        print("  MISSING: manifest.csv")
        return
    
    import pandas as pd
    manifest = pd.read_csv(manifest_path)
    print(f"  Manifest: {len(manifest)} entries")
    print(f"  Columns: {list(manifest.columns)}")
    
    ok = 0
    missing = 0
    corrupt = 0
    emotions = defaultdict(int)
    
    for _, row in manifest.iterrows():
        path = row.get('original_path', row.get('path', ''))
        emotion = row.get('emotion', 'unknown')
        
        if not os.path.exists(path):
            missing += 1
            continue
        
        info = check_image(path)
        if info['ok']:
            ok += 1
            emotions[emotion] += 1
        else:
            corrupt += 1
            print(f"    CORRUPT: {path} - {info['error']}")
    
    print(f"  Result: {ok} ok, {missing} missing, {corrupt} corrupt")
    for e, c in sorted(emotions.items()):
        print(f"    {e:>10}: {c} samples")
    
    if 'quality_score' in manifest.columns:
        print(f"  Quality: min={manifest['quality_score'].min():.3f}, max={manifest['quality_score'].max():.3f}, mean={manifest['quality_score'].mean():.3f}")

def audit_ckplus():
    """Audit CK+ dataset"""
    print("\n" + "=" * 70)
    print("AUDIT 3: CK+ Dataset")
    print("=" * 70)
    
    base = Path(r"e:\facial recogintion\download\CK+ (Davi Sena)")
    if not base.exists():
        print("  MISSING")
        return
    
    for f in base.iterdir():
        if f.is_file():
            print(f"  {f.name} ({f.stat().st_size/1024:.1f} KB)")
        else:
            subcount = sum(1 for _ in f.rglob("*") if _.is_file())
            print(f"  {f.name}/ ({subcount} files)")
    
    csvs = list(base.glob("*.csv"))
    for csv_file in csvs:
        import pandas as pd
        df = pd.read_csv(csv_file)
        print(f"  CSV {csv_file.name}: {len(df)} rows, columns={list(df.columns)[:5]}")
        if 'emotion' in df.columns:
            print(f"  Emotions: {df['emotion'].value_counts().to_dict()}")

def audit_yolo():
    """Audit YOLO 9 Facial Expressions dataset"""
    print("\n" + "=" * 70)
    print("AUDIT 4: YOLO 9 Facial Expressions")
    print("=" * 70)
    
    base = Path(r"e:\facial recogintion\download\9 Facial Expressions YOLO")
    if not base.exists():
        print("  MISSING")
        return
    
    for item in sorted(base.iterdir()):
        if item.is_dir():
            subcount = 0
            for sub in item.iterdir():
                if sub.is_dir():
                    fcount = len(list(sub.iterdir()))
                    subcount += fcount
                    print(f"  {item.name}/{sub.name}/: {fcount} files")
                else:
                    subcount += 1
        else:
            print(f"  {item.name} ({item.stat().st_size/1024:.1f} KB)")
    
    # Check data.yaml
    yaml_path = base / "data.yaml"
    if yaml_path.exists():
        print(f"\n  data.yaml:")
        with open(yaml_path) as f:
            for line in f:
                print(f"    {line.rstrip()}")
    
    # Sample image check
    for split in ['train', 'test', 'valid']:
        img_dir = base / split / 'images'
        if img_dir.exists():
            imgs = list(img_dir.iterdir())[:3]
            ok = sum(1 for img in imgs if check_image(img)['ok'])
            total_count = len(list(img_dir.iterdir()))
            print(f"  [{split}] Sample: {ok}/{len(imgs)} ok, total={total_count} files")

def audit_landmarks():
    """Audit 478-Point Landmark Dataset"""
    print("\n" + "=" * 70)
    print("AUDIT 5: 478-Point Landmark Dataset")
    print("=" * 70)
    
    base = Path(r"e:\facial recogintion\download\Optimized 478-Point 3D Facial Landmark Dataset")
    if not base.exists():
        print("  MISSING")
        return
    
    for item in base.iterdir():
        sz = item.stat().st_size / 1024 / 1024
        print(f"  {item.name} ({sz:.1f} MB)" if item.is_file() else f"  {item.name}/ (dir)")

def audit_checkpoints():
    """Verify model checkpoints"""
    print("\n" + "=" * 70)
    print("AUDIT 6: Model Checkpoints")
    print("=" * 70)
    
    import torch
    
    paths = [
        r"e:\facial recogintion\models\emotion_convnext_fixed_20260301_123024.pth",
        r"e:\facial recogintion\models\emotion_convnext_rafdb_7class.pth",
        r"e:\facial recogintion\training_logs\best_model.pth",
        r"e:\facial recogintion\New folder\ensemble_seed123_acc_88.53_epoch_28.pth",
        r"e:\facial recogintion\New folder\best_model_acc_86.93_epoch_26.pth",
        r"e:\facial recogintion\New folder\ensemble_seed456_acc_87.42_epoch_24.pth",
    ]
    
    for ckpt_path in paths:
        p = Path(ckpt_path)
        if not p.exists():
            print(f"  MISSING: {p.name}")
            continue
        
        try:
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            size_mb = p.stat().st_size / 1024 / 1024
            
            if isinstance(ckpt, dict):
                sd = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
                num_classes = None
                for k in ['backbone.classifier.2.weight', 'classifier.2.weight', 'head.fc.weight']:
                    if k in sd:
                        num_classes = sd[k].shape[0]
                        break
                meta = {k: ckpt[k] for k in ['epoch', 'accuracy', 'val_acc', 'train_acc', 'num_classes'] if k in ckpt}
                print(f"  OK {p.name} ({size_mb:.0f}MB, classes={num_classes}, meta={meta})")
            else:
                print(f"  OK {p.name} ({size_mb:.0f}MB, raw state_dict)")
        except Exception as e:
            print(f"  CORRUPT: {p.name} - {e}")

def check_label_csv():
    """Check RAF-DB label CSVs"""
    print("\n" + "=" * 70)
    print("AUDIT 7: RAF-DB Label CSVs")
    print("=" * 70)
    
    import pandas as pd
    base = Path(r"e:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)")
    
    for csv_name in ['train_labels.csv', 'test_labels.csv']:
        csv_path = base / csv_name
        if not csv_path.exists():
            print(f"  MISSING: {csv_name}")
            continue
        
        df = pd.read_csv(csv_path)
        print(f"\n  {csv_name}: {len(df)} rows, cols={list(df.columns)}")
        print(f"  First 3 rows:\n{df.head(3).to_string()}")
        
        if 'label' in df.columns:
            print(f"\n  Label distribution:")
            for label, count in df['label'].value_counts().sort_index().items():
                print(f"    Label {label}: {count}")

if __name__ == '__main__':
    print("=" * 70)
    print("  COMPREHENSIVE DATASET & SAMPLE INTEGRITY AUDIT")
    print("=" * 70 + "\n")
    
    audit_rafdb()
    audit_105_testset()
    audit_ckplus()
    audit_yolo()
    audit_landmarks()
    audit_checkpoints()
    check_label_csv()
    
    print("\n" + "=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)
