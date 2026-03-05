"""
Complete Audit of New Folder - The "Gift"
Recheck everything with 100% certainty
"""

import torch
import hashlib
from pathlib import Path
from collections import defaultdict

models_dir = Path('e:/facial recogintion/New folder')

print('='*80)
print('COMPLETE AUDIT: New folder (The "Gift")')
print('='*80)

# 1. ALL FILES CHECK
all_files = list(models_dir.glob('*'))
print(f'\n1. ALL FILES IN DIRECTORY ({len(all_files)} items):')
for f in sorted(all_files):
    if f.is_file():
        size_mb = f.stat().st_size / (1024*1024)
        print(f'   {f.name:<50} {size_mb:>8.1f} MB')
    else:
        print(f'   {f.name:<50} <DIR>')

# 2. SHA256 HASH CHECK (full file)
print('\n2. SHA256 HASH VERIFICATION (Exact Duplicates):')
pth_files = list(models_dir.glob('*.pth'))
hashes = {}
for pth in sorted(pth_files):
    h = hashlib.sha256(pth.read_bytes()).hexdigest()
    hashes[pth.name] = h
    status = 'DUPLICATE' if h in [hashes.get(k) for k in hashes if k != pth.name] else 'UNIQUE'
    print(f'   {h[:16]}... {pth.name[:45]:<45} {status}')

unique_hashes = set(hashes.values())
print(f'\n   Total files: {len(pth_files)}')
print(f'   Unique hashes: {len(unique_hashes)}')
print(f'   Exact duplicates: {len(pth_files) - len(unique_hashes)}')

# 3. DEEP MODEL INSPECTION
print('\n3. MODEL METADATA EXTRACTION:')
models = []
seen_hashes = set()

for pth in sorted(pth_files):
    h = hashlib.sha256(pth.read_bytes()).hexdigest()
    if h in seen_hashes:
        continue
    seen_hashes.add(h)
    
    try:
        ckpt = torch.load(pth, map_location='cpu', weights_only=True)
        state = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
        
        # Detect classes
        classes = None
        for key in ['head.fc.weight', 'classifier.2.weight', 'fc.weight']:
            if key in state:
                classes = state[key].shape[0]
                layer_name = key
                break
        
        # Extract all metadata
        meta = {
            'file': pth.name,
            'hash': h[:16],
            'classes': classes,
            'layer': layer_name if classes else 'UNKNOWN',
            'accuracy': ckpt.get('accuracy'),
            'val_acc': ckpt.get('val_acc'),
            'epoch': ckpt.get('epoch'),
            'seed': ckpt.get('seed'),
            'size_mb': pth.stat().st_size / (1024*1024),
            'param_count': sum(p.numel() for p in state.values() if hasattr(p, 'numel'))
        }
        models.append(meta)
        
    except Exception as e:
        print(f'   ERROR loading {pth.name}: {e}')

# Sort by accuracy
models.sort(key=lambda x: x['accuracy'] if x['accuracy'] else 0, reverse=True)

print(f'\n   Found {len(models)} unique models:')
print()
print(f'{"Rank":<5} {"File":<40} {"Acc":<8} {"Epoch":<6} {"Seed":<6} {"Arch":<15}')
print('-'*80)

for i, m in enumerate(models, 1):
    acc = f"{m['accuracy']:.2f}%" if m['accuracy'] else 'N/A'
    epoch = str(m['epoch']) if m['epoch'] else '?'
    seed = str(m['seed']) if m['seed'] else '?'
    arch = f"{m['classes']}-class {m['layer'][:10]}" if m['classes'] else 'UNKNOWN'
    print(f"{i:<5} {m['file'][:40]:<40} {acc:<8} {epoch:<6} {seed:<6} {arch:<15}")

# 4. CROSS-VALIDATION WITH NOTEBOOK
print('\n4. NOTEBOOK CONSISTENCY CHECK:')

# Expected from notebook
notebook_emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
print(f'   Notebook EMOTIONS: {len(notebook_emotions)} classes')
print(f'   Model architectures: {set(m["classes"] for m in models if m["classes"])} classes')

if all(m['classes'] == 7 for m in models if m['classes']):
    print('   ✓ CONSISTENT: All models use 7-class (matches notebook)')
else:
    print('   ✗ MISMATCH: Some models have different class counts')

# 5. DUPLICATE ANALYSIS
print('\n5. DUPLICATE FILE MAPPING:')
hash_to_files = defaultdict(list)
for fname, h in hashes.items():
    hash_to_files[h].append(fname)

for h, files in hash_to_files.items():
    if len(files) > 1:
        print(f'\n   Hash {h[:16]}... ({len(files)} files):')
        for f in files:
            print(f'     - {f}')

# 6. SEED ANALYSIS
print('\n6. TRAINING SEED ANALYSIS:')
seeds = defaultdict(list)
for m in models:
    if m['seed']:
        seeds[m['seed']].append(m)

for seed, seed_models in sorted(seeds.items()):
    print(f'\n   Seed {seed}: {len(seed_models)} checkpoint(s)')
    for sm in sorted(seed_models, key=lambda x: x['epoch'] or 0):
        acc_str = f"{sm['accuracy']:.2f}%" if sm['accuracy'] else 'N/A'
        print(f'     Epoch {sm["epoch"]:>2}: {acc_str} ({sm["file"][:40]})')

# 7. CORRUPTION CHECK
print('\n7. FILE INTEGRITY CHECK:')
for m in models:
    expected_size = 111376571  # Minimum valid size
    actual_size = m['size_mb'] * 1024 * 1024
    if actual_size < expected_size * 0.9:  # 90% threshold
        print(f'   ⚠ {m["file"]}: Size {m["size_mb"]:.1f}MB (suspicious)')
    else:
        print(f'   ✓ {m["file"][:40]:<40} {m["size_mb"]:>6.1f}MB OK')

print('\n' + '='*80)
print('AUDIT COMPLETE')
print('='*80)

# Final summary
print(f'\nFINAL SUMMARY:')
print(f'  Total files scanned: {len(pth_files)}')
print(f'  Unique models: {len(models)}')
print(f'  Exact duplicates: {len(pth_files) - len(unique_hashes)}')
print(f'  All 7-class architecture: {all(m["classes"] == 7 for m in models if m["classes"])}')
print(f'  Accuracies range: {min(m["accuracy"] for m in models if m["accuracy"]):.2f}% - {max(m["accuracy"] for m in models if m["accuracy"]):.2f}%')

best = models[0] if models else None
if best:
    print(f'\n  BEST MODEL: {best["file"]}')
    print(f'    Accuracy: {best["accuracy"]:.2f}%')
    print(f'    Epoch: {best["epoch"]}')
    print(f'    Seed: {best["seed"]}')
