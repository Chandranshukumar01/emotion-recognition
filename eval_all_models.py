import os
import torch
import torch.nn as nn
from torchvision import models, transforms
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import timm
import re

class RAFDBTestDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        for class_idx in range(1, 8):
            class_dir = os.path.join(root_dir, str(class_idx))
            if os.path.isdir(class_dir):
                for img_name in sorted(os.listdir(class_dir)):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        self.samples.append((os.path.join(class_dir, img_name), class_idx - 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced, bias=False)
        self.fc2 = nn.Linear(reduced, channels, bias=False)
    def forward(self, x):
        y = torch.relu(self.fc1(x))
        y = torch.sigmoid(self.fc2(y))
        return x * y

def load_model(path, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    sd = ckpt.get('model_state_dict', ckpt)
    
    # Determine architecture
    is_timm = any('head.fc' in k for k in sd.keys())
    has_se = any('classifier.2.fc1' in k for k in sd.keys())
    
    if is_timm:
        model = timm.create_model('convnext_tiny', num_classes=7)
    elif has_se:
        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier = nn.Sequential(
            model.classifier[0], 
            model.classifier[1], 
            SEBlock(in_features, reduction=16), 
            nn.Dropout(0.4), 
            nn.Linear(in_features, 7) 
        )
    else:
        model = models.convnext_tiny(weights=None)
        # Check for 8-class versions (e.g. emotion_convnext_fixed_20260301_123024.pth)
        num_classes = 7
        if any('classifier.2.weight' in k and sd[k].shape[0] == 8 for k in sd.keys()):
             num_classes = 8
        elif any('backbone.classifier.2.weight' in k and sd[k].shape[0] == 8 for k in sd.keys()):
             num_classes = 8
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    
    # Clean keys recursively
    adapted = {}
    for k, v in sd.items():
        nk = k
        while nk.startswith(("module.", "backbone.", "model.", "head.")):
             if nk.startswith("module."): nk = nk[len("module."):]
             if nk.startswith("backbone."): nk = nk[len("backbone."):]
             if nk.startswith("model."): nk = nk[len("model."):]
             if nk.startswith("head."): nk = nk[len("head."):]
        
        # Handle timm to torchvision mapping
        if nk == "fc.weight": nk = "classifier.4.weight"
        if nk == "fc.bias": nk = "classifier.4.bias"
        
        adapted[nk] = v
        
    model.load_state_dict(adapted, strict=False)
    model.to(device)
    model.eval()
    return model

def benchmark_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_dir = r"C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET\test"
    model_dir = r"C:\facial recogintion\trained model"
    
    # Auto-find all unique models
    all_files = [f for f in os.listdir(model_dir) if f.endswith(".pth") and "(1)" not in f and "_1" not in f]
    # Add v9/v10 back in manually if they're in subdirs
    paths = {}
    for f in all_files:
        paths[f] = os.path.join(model_dir, f)
        
    # Manual additions for v9/v10 temp folders
    v9_path = r"C:\facial recogintion\trained model\v9_temp\training_output_v9\best_20260304_185537_ep1_acc82.07.pth"
    if os.path.exists(v9_path): paths["v9 (SOTA 85.17%)"] = v9_path
    v10_path = r"C:\facial recogintion\trained model\v10_temp\training_output_v10\best_20260305_040536_ep8_acc83.54.pth"
    if os.path.exists(v10_path): paths["v10 (Distill 84.3%)"] = v10_path
    
    sz = 224
    norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    
    std_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(sz),
        transforms.ToTensor(),
        norm
    ])
    
    tta_transforms = [
        transforms.Compose([transforms.Resize((sz, sz)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((int(sz*1.1), int(sz*1.1))), transforms.CenterCrop(sz), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.Lambda(lambda img: TF.adjust_brightness(img, 1.15)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.Lambda(lambda img: TF.adjust_contrast(img, 1.15)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.RandomRotation(degrees=(5, 5)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((sz, sz)), transforms.RandomRotation(degrees=(-5, -5)), transforms.ToTensor(), norm]),
    ]
    
    print("\nStarting Consolidated Benchmarks (Dataset: %s)" % test_dir)
    print("-" * 100)
    print(f"{'Model File':<45} | {'Cloud %':<8} | {'Local Std':<10} | {'Local TTA':<10}")
    print("-" * 100)
    
    for name, path in sorted(paths.items()):
        # Infer cloud score from filename
        acc_match = re.search(r"acc[_]?([\d]+\.[\d]+)", name)
        cloud_score = acc_match.group(1) if acc_match else "???"
        if "88.53" in name: cloud_score = "88.53"
        elif "83.78" in name: cloud_score = "83.83"
        
        print(f"Loading {name[:43]:<43}...", end="", flush=True)
        try:
            model = load_model(path, device)
        except Exception as e:
            print(f" Error: {str(e)}")
            continue
            
        print(" Done. Evaluating...", end="", flush=True)
        
        # Standard Eval
        ds_std = RAFDBTestDataset(test_dir, transform=std_transform)
        dl_std = DataLoader(ds_std, batch_size=128, shuffle=False)
        
        correct_std = 0
        total = 0
        all_tta_logits = None
        all_labels = None
        
        with torch.no_grad():
            for imgs, lbls in dl_std:
                imgs, lbls = imgs.to(device), lbls.to(device)
                out = model(imgs)
                # Handle 8-class models (ignore last logit if testing on 7-class local)
                if out.shape[1] == 8:
                    out = out[:, :7]
                correct_std += out.argmax(1).eq(lbls).sum().item()
                total += lbls.size(0)
                
        acc_std = correct_std / total * 100
        
        # TTA Eval
        for tta_t in tta_transforms:
            ds_tta = RAFDBTestDataset(test_dir, transform=tta_t)
            dl_tta = DataLoader(ds_tta, batch_size=128, shuffle=False)
            
            batch_logits = []
            if all_labels is None:
                lbl_list = []
                
            with torch.no_grad():
                for imgs, lbls in dl_tta:
                    imgs = imgs.to(device)
                    out = model(imgs)
                    if out.shape[1] == 8:
                        out = out[:, :7]
                    batch_logits.append(out.cpu().float())
                    if all_labels is None:
                        lbl_list.extend(lbls.tolist())
                        
            logits = torch.cat(batch_logits)
            if all_tta_logits is None:
                all_tta_logits = logits
                all_labels = torch.tensor(lbl_list)
            else:
                all_tta_logits += logits
                
        all_tta_logits /= len(tta_transforms)
        acc_tta = all_tta_logits.argmax(1).eq(all_labels).sum().item() / len(all_labels) * 100
        
        print(f"\r{name[:45]:<45} | {cloud_score:<8} | {acc_std:>9.2f}% | {acc_tta:>9.2f}%")

if __name__ == "__main__":
    benchmark_models()
