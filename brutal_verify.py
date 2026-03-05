"""
BRUTAL METADATA VERIFICATION
Checks EVERYTHING by actually loading and inspecting - no trust.
"""

import torch
import hashlib
from pathlib import Path

models_dir = Path('e:/facial recogintion/New folder')

print("="*70)
print("BRUTAL VERIFICATION: Code-Extracted Metadata Only")
print("="*70)

# Process each unique model (skip duplicates)
seen_hashes = set()
results = []

for pth in sorted(models_dir.glob('*.pth')):
    # Full file hash
    file_hash = hashlib.sha256(pth.read_bytes()).hexdigest()
    
    if file_hash in seen_hashes:
        continue  # Skip duplicate
    seen_hashes.add(file_hash)
    
    print(f"\n{pth.name}")
    print("-" * 70)
    
    # Load checkpoint and EXTRACT metadata
    ckpt = torch.load(pth, map_location='cpu', weights_only=True)
    
    # Must be a dict with metadata
    if not isinstance(ckpt, dict):
        print(f"  ERROR: Not a dict, type={type(ckpt)}")
        continue
    
    # EXTRACT actual values
    actual = {
        'accuracy': ckpt.get('accuracy'),
        'val_acc': ckpt.get('val_acc'),
        'epoch': ckpt.get('epoch'),
        'seed': ckpt.get('seed'),
    }
    
    # PARSE filename claims
    fname = pth.stem.replace(' (1)', '')
    import re
    claimed = {}
    
    if m := re.search(r'acc[\s_]*(\d+\.?\d*)', fname.lower()):
        claimed['accuracy'] = float(m.group(1))
    if m := re.search(r'epoch[\s_]*(\d+)', fname.lower()):
        claimed['epoch'] = int(m.group(1))
    if m := re.search(r'seed[\s_]*(\d+)', fname.lower()):
        claimed['seed'] = int(m.group(1))
    
    # CHECK architecture
    state = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
    classes = None
    for k, v in state.items():
        if 'head.fc.weight' in k:
            classes = v.shape[0]
            break
    
    # COMPARE: Filename vs Actual
    print(f"  File hash: {file_hash[:16]}...")
    print(f"  Classes: {classes}")
    print()
    
    print(f"  {'Field':<15} {'Filename Claim':<20} {'Actual in File':<20} {'Match?':<10}")
    print(f"  {'-'*15} {'-'*20} {'-'*20} {'-'*10}")
    
    for field in ['accuracy', 'epoch', 'seed']:
        claim = claimed.get(field, 'N/A')
        real = actual.get(field, 'N/A')
        
        if claim != 'N/A' and real != 'N/A':
            if field == 'accuracy':
                match = abs(claim - real) < 0.1
            else:
                match = claim == real
        else:
            match = claim == real  # Both N/A = match
        
        status = '✓ TRUE' if match else '✗ FALSE'
        
        claim_str = f"{claim:.2f}" if isinstance(claim, float) else str(claim)
        real_str = f"{real:.2f}" if isinstance(real, float) else str(real)
        
        print(f"  {field:<15} {claim_str:<20} {real_str:<20} {status:<10}")
    
    results.append({
        'file': pth.name,
        'hash': file_hash[:16],
        'classes': classes,
        'claimed': claimed,
        'actual': actual,
        'all_true': all(
            abs(claimed.get(f, 0) - actual.get(f, 0)) < 0.1 if f == 'accuracy' 
            else claimed.get(f) == actual.get(f) 
            for f in ['accuracy', 'epoch', 'seed']
            if claimed.get(f) is not None
        )
    })

# SUMMARY
print("\n" + "="*70)
print("VERIFICATION SUMMARY")
print("="*70)

all_match = all(r['all_true'] for r in results)
print(f"\nAll metadata matches filenames: {'YES ✓' if all_match else 'NO ✗'}")
print()

for r in results:
    status = "✓ VERIFIED" if r['all_true'] else "✗ MISMATCH"
    acc = r['actual'].get('accuracy')
    acc_str = f"{acc:.2f}%" if acc else "N/A"
    print(f"  {status} {r['file'][:45]:<45} Acc: {acc_str}")
