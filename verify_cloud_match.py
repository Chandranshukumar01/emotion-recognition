import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import timm

# ========== CONFIGURATION ==========
IMG_SIZE = 128
BATCH_SIZE = 32
NUM_CLASSES = 7
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Cloud Mapping from Colab
RAF_MAP = {1:5, 2:2, 3:1, 4:3, 5:4, 6:0, 7:6}
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Model Paths
MODEL_DIR = r"C:\facial recogintion\trained model"
MODEL_PATHS = [
    os.path.join(MODEL_DIR, "best_model_acc_86.93_epoch_26 (1).pth"),         # Seed 42
    os.path.join(MODEL_DIR, "ensemble_seed123_acc_88.53_epoch_28 (1).pth"), # Seed 123
    os.path.join(MODEL_DIR, "ensemble_seed456_acc_87.42_epoch_24 (1).pth"), # Seed 456
]

# Dataset Path
DATASET_ROOT = r"C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)"

class SimpleRAFDataset(Dataset):
    def __init__(self, root_dir, split='test', transform=None):
        self.transform = transform
        self.samples = []
        root = Path(root_dir)
        csv_path = root / f"{split}_labels.csv"
        img_dir = root / "DATASET" / split
        
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
            
        df = pd.read_csv(csv_path)
        for _, r in df.iterrows():
            img_name = r.iloc[0]
            lbl = int(r.iloc[1])
            if lbl in RAF_MAP:
                p = img_dir / str(lbl) / img_name
                if p.exists():
                    self.samples.append((str(p), RAF_MAP[lbl]))
        print(f"Loaded {len(self.samples)} samples for {split}")

    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, lbl = self.samples[i]
        img = Image.open(path).convert('RGB')
        img_np = np.array(img)
        if self.transform:
            img = self.transform(image=img_np)['image']
        return img, lbl

@torch.no_grad()
def evaluate_ensemble_tta(models, loader):
    for m in models: m.eval()
    correct, total = 0, 0
    tally = [] # To store per-image correctness
    
    for imgs, lbls in tqdm(loader, desc="Ensemble + TTA"):
        imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
        imgs_flip = torch.flip(imgs, [3]) # Horizontal flip TTA
        
        # Average all model outputs (logits)
        out = torch.zeros(imgs.size(0), NUM_CLASSES).to(DEVICE)
        for m in models:
            out += m(imgs)
            out += m(imgs_flip)
        
        out /= (len(models) * 2)
        _, pred = out.max(1)
        total += lbls.size(0)
        correct += pred.eq(lbls).sum().item()
        
    return 100 * correct / total

def load_model(path):
    print(f"Loading: {os.path.basename(path)}")
    model = timm.create_model('convnext_tiny', pretrained=False, num_classes=NUM_CLASSES)
    ckpt = torch.load(path, map_location=DEVICE)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    elif 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
    else:
        model.load_state_dict(ckpt)
        
    model = model.to(DEVICE)
    model.eval()
    return model

if __name__ == "__main__":
    # 1. Setup Dataset
    val_tf = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    try:
        test_ds = SimpleRAFDataset(DATASET_ROOT, 'test', val_tf)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        exit()

    # 2. Load Models
    models = []
    for p in MODEL_PATHS:
        if os.path.exists(p):
            models.append(load_model(p))
        else:
            print(f"MISSING MODEL: {p}")

    if not models:
        print("No models loaded. Exiting.")
        exit()

    # 3. Evaluate
    print("\n" + "="*30)
    print("🚀 RUNNING FINAL VERIFICATION")
    print(f"Target: Cloud Ensemble (v8-v10)")
    print(f"Res: {IMG_SIZE}x{IMG_SIZE}, TTA=ON")
    print("="*30)
    
    acc = evaluate_ensemble_tta(models, test_loader)
    
    print("\n" + "="*30)
    print(f"🏆 FINAL LOCAL ACCURACY: {acc:.2f}%")
    print(f"Cloud Target: ~88.62%")
    print("="*30)
