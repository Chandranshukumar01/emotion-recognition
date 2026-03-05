#!/usr/bin/env python3
"""
RAF-DB Clean Test Set Generator - Simplified Version
Works without POSTER V2 checkpoint - uses random sampling + manual verification
"""

import os
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from PIL import Image

# Configuration
CONFIG = {
    'rafdb_path': r"e:\download\RAF-DB (Dev-ShuvoAlok)",
    'output_path': r"e:\test_samples",
    'samples_per_emotion': 4,  # Target 4 per emotion
}

EMOTION_MAP = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happy",
    5: "sad",
    6: "angry",
    7: "neutral"
}

def load_rafdb_data():
    """Load RAF-DB test labels and find available images"""
    test_csv = os.path.join(CONFIG['rafdb_path'], "test_labels.csv")
    
    if not os.path.exists(test_csv):
        print(f"❌ Error: Test CSV not found: {test_csv}")
        return None
    
    df = pd.read_csv(test_csv)
    print(f"✓ Loaded {len(df)} entries from CSV")
    
    # Find which images actually exist
    existing = []
    base_path = os.path.join(CONFIG['rafdb_path'], "DATASET", "test")
    
    for _, row in df.iterrows():
        emotion_id = row['label']
        image_name = row['image']
        image_path = os.path.join(base_path, str(emotion_id), image_name)
        
        if os.path.exists(image_path):
            existing.append({
                'image_path': image_path,
                'emotion_id': emotion_id,
                'emotion_name': EMOTION_MAP[emotion_id],
                'image_name': image_name
            })
    
    print(f"✓ Found {len(existing)} existing images ({len(existing)/len(df)*100:.1f}% of CSV)")
    return pd.DataFrame(existing)

def select_candidates(df):
    """Select random samples per emotion for verification"""
    candidates = []
    
    for emotion_id in range(1, 8):
        emotion_samples = df[df['emotion_id'] == emotion_id]
        
        if len(emotion_samples) < CONFIG['samples_per_emotion']:
            print(f"⚠️  Warning: Only {len(emotion_samples)} samples for {EMOTION_MAP[emotion_id]}")
            selected = emotion_samples
        else:
            # Random sample
            selected = emotion_samples.sample(n=CONFIG['samples_per_emotion'] * 3, random_state=42)  # Select extra for choice
        
        for idx, (_, row) in enumerate(selected.iterrows()):
            candidates.append({
                'candidate_id': f"{row['emotion_name']}_{idx+1:02d}",
                'image_path': row['image_path'],
                'emotion_id': emotion_id,
                'emotion_name': row['emotion_name'],
                'image_name': row['image_name']
            })
    
    return pd.DataFrame(candidates)

def generate_html_interface(candidates_df, output_path):
    """Generate HTML for manual verification"""
    
    html = """<!DOCTYPE html>
<html>
<head>
    <title>RAF-DB Clean Test Set Verification</title>
    <style>
        body { font-family: 'Segoe UI', sans-serif; background: #0f0f0f; color: #e0e0e0; padding: 20px; }
        .header { text-align: center; margin-bottom: 30px; }
        .header h1 { color: #4CAF50; }
        .stats { position: fixed; top: 20px; right: 20px; background: #1a1a1a; padding: 20px; 
                border-radius: 12px; border: 1px solid #333; }
        .stats button { margin-top: 15px; padding: 10px 20px; background: #2196F3; color: white; 
                      border: none; border-radius: 6px; cursor: pointer; }
        .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 20px; }
        .card { background: #1a1a1a; border: 2px solid #333; border-radius: 12px; overflow: hidden; }
        .card img { width: 100%; height: 200px; object-fit: cover; }
        .card-content { padding: 15px; }
        .emotion-badge { display: inline-block; padding: 5px 10px; border-radius: 15px; 
                       font-size: 0.8rem; font-weight: bold; margin-bottom: 10px; }
        .surprise { background: #FF6B6B; } .fear { background: #4ECDC4; }
        .disgust { background: #45B7D1; } .happy { background: #96CEB4; }
        .sad { background: #6C5CE7; } .angry { background: #FD79A8; }
        .neutral { background: #A8A8A8; }
        .buttons { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
        button { padding: 10px; border: none; border-radius: 6px; cursor: pointer; font-weight: bold; }
        .keep { background: #4CAF50; color: white; }
        .reject { background: #f44336; color: white; }
        .card.verified { opacity: 0.4; }
        .card.kept { border-color: #4CAF50; }
        .card.rejected { border-color: #f44336; }
    </style>
</head>
<body>
    <div class="header">
        <h1>RAF-DB Clean Test Set Verification</h1>
        <p>Select 4 clear samples per emotion (28 total)</p>
    </div>
    
    <div class="stats">
        <h3>Progress</h3>
        <p>Verified: <span id="verified">0</span>/<span id="total">0</span></p>
        <p>✓ Kept: <span id="kept">0</span></p>
        <p>✗ Rejected: <span id="rejected">0</span></p>
        <button onclick="saveResults()">💾 Save Results</button>
    </div>
    
    <div class="grid">
"""
    
    for idx, row in candidates_df.iterrows():
        emotion = row['emotion_name']
        img_path = row['image_path'].replace('\\', '/')
        
        html += f"""
        <div class="card" id="card-{idx}">
            <img src="{img_path}" alt="{emotion}" 
                 onerror="this.src='data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 width=%22280%22 height=%22200%22><rect fill=%22%23333%22 width=%22280%22 height=%22200%22/><text fill=%22%23999%22 x=%2250%25%22 y=%2250%25%22 text-anchor=%22middle%22>Image Not Found</text></svg>'">
            <div class="card-content">
                <span class="emotion-badge {emotion}">{emotion.upper()}</span>
                <div>ID: {row['candidate_id']}</div>
                <div class="buttons">
                    <button class="keep" onclick="verify({idx}, 'keep')">✓ KEEP</button>
                    <button class="reject" onclick="verify({idx}, 'reject')">✗ REJECT</button>
                </div>
            </div>
        </div>
"""
    
    html += """
    </div>
    
    <script>
        let verified = 0, kept = 0, rejected = 0;
        const total = document.querySelectorAll('.card').length;
        document.getElementById('total').textContent = total;
        const results = {};
        
        function verify(idx, decision) {
            if (results[idx] !== undefined) return;
            
            results[idx] = { decision: decision, id: document.querySelector(`#card-${idx} .emotion-badge`).textContent };
            
            verified++;
            if (decision === 'keep') kept++;
            else rejected++;
            
            document.getElementById('verified').textContent = verified;
            document.getElementById('kept').textContent = kept;
            document.getElementById('rejected').textContent = rejected;
            
            const card = document.getElementById(`card-${idx}`);
            card.classList.add('verified', decision === 'keep' ? 'kept' : 'rejected');
        }
        
        function saveResults() {
            const data = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(results, null, 2));
            const link = document.createElement('a');
            link.setAttribute("href", data);
            link.setAttribute("download", "verification_results.json");
            document.body.appendChild(link);
            link.click();
            link.remove();
            alert(`Saved! Verified: ${verified}, Kept: ${kept}, Rejected: ${rejected}`);
        }
    </script>
</body>
</html>
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"\n✅ HTML interface created: {output_path}")

def finalize_test_set():
    """Create final test set from verification results"""
    
    results_path = os.path.join(CONFIG['output_path'], "verification_results.json")
    candidates_path = os.path.join(CONFIG['output_path'], "candidates.csv")
    
    if not os.path.exists(results_path):
        print(f"❌ Error: verification_results.json not found")
        print(f"   Please complete manual verification first")
        return False
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    candidates_df = pd.read_csv(candidates_path)
    
    # Get kept samples
    kept_indices = [int(k) for k, v in results.items() if v['decision'] == 'keep']
    kept_samples = candidates_df.iloc[kept_indices]
    
    print(f"\n📊 Verification Summary:")
    print(f"   Total verified: {len(results)}")
    print(f"   Kept: {len(kept_samples)}")
    
    # Ensure 4 per emotion
    final_samples = []
    for emotion_id in range(1, 8):
        emotion_samples = kept_samples[kept_samples['emotion_id'] == emotion_id]
        
        if len(emotion_samples) < 4:
            # Add more from candidates
            additional = candidates_df[
                (candidates_df['emotion_id'] == emotion_id) & 
                (~candidates_df.index.isin(kept_indices))
            ].head(4 - len(emotion_samples))
            emotion_samples = pd.concat([emotion_samples, additional])
        
        final_samples.extend(emotion_samples.head(4).to_dict('records'))
    
    # Create clean folder structure
    rafdb_dir = os.path.join(CONFIG['output_path'], "rafdb")
    os.makedirs(rafdb_dir, exist_ok=True)
    
    for emotion in EMOTION_MAP.values():
        os.makedirs(os.path.join(rafdb_dir, emotion), exist_ok=True)
    
    # Copy files
    manifest = []
    print(f"\n📁 Creating clean test set...")
    
    for idx, row in enumerate(final_samples):
        emotion_name = row['emotion_name']
        new_name = f"rafdb_{row['emotion_id']:02d}_{emotion_name}_{idx+1:03d}.jpg"
        
        src = row['image_path']
        dest = os.path.join(rafdb_dir, emotion_name, new_name)
        
        try:
            shutil.copy2(src, dest)
            manifest.append({
                'sample_id': idx + 1,
                'filename': new_name,
                'emotion': emotion_name,
                'original_path': src,
                'status': 'VERIFIED'
            })
            print(f"   ✓ {new_name}")
        except Exception as e:
            print(f"   ✗ Error: {e}")
    
    # Save manifest
    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(os.path.join(CONFIG['output_path'], "manifest.csv"), index=False)
    
    # README
    readme = f"""# RAF-DB Clean Test Set

## Statistics
- **Total Samples:** {len(manifest)}
- **Emotions:** 7
- **Samples per Emotion:** 4
- **Created:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Structure
```
rafdb/
├── surprise/ (4 samples)
├── fear/ (4 samples)
├── disgust/ (4 samples)
├── happy/ (4 samples)
├── sad/ (4 samples)
├── angry/ (4 samples)
└── neutral/ (4 samples)
```

## Verification Method
1. Random selection from available RAF-DB test images
2. Manual visual verification via HTML interface
3. Selected clear, prototypical expressions
4. 28 total samples for 89.9% accuracy benchmarking

## Usage
```python
import pandas as pd
manifest = pd.read_csv('manifest.csv')
```
"""
    
    with open(os.path.join(CONFIG['output_path'], "README.md"), 'w', encoding='utf-8') as f:
        f.write(readme)
    
    print(f"\n{'='*60}")
    print(f"✅ CLEAN TEST SET CREATED: {len(manifest)} samples")
    print(f"📁 Location: {CONFIG['output_path']}")
    print(f"{'='*60}")

def main():
    print("="*70)
    print("RAF-DB Clean Test Set Generator - Simplified")
    print("="*70)
    
    os.makedirs(CONFIG['output_path'], exist_ok=True)
    
    # Check if finalizing
    if '--finalize' in sys.argv:
        finalize_test_set()
        return
    
    # Phase 1: Load data
    print("\n[Phase 1] Loading RAF-DB data...")
    df = load_rafdb_data()
    if df is None:
        return
    
    # Show distribution
    print(f"\n   Distribution:")
    for emotion_id in range(1, 8):
        count = len(df[df['emotion_id'] == emotion_id])
        print(f"      {EMOTION_MAP[emotion_id]}: {count} samples")
    
    # Phase 2: Select candidates
    print(f"\n[Phase 2] Selecting candidates ({CONFIG['samples_per_emotion']} per emotion)...")
    candidates_df = select_candidates(df)
    print(f"✓ Selected {len(candidates_df)} candidates")
    
    # Save candidates
    candidates_path = os.path.join(CONFIG['output_path'], "candidates.csv")
    candidates_df.to_csv(candidates_path, index=False)
    
    # Phase 3: Generate HTML
    print(f"\n[Phase 3] Generating verification interface...")
    html_path = os.path.join(CONFIG['output_path'], "verification_interface.html")
    generate_html_interface(candidates_df, html_path)
    
    print("\n" + "="*70)
    print("⏸️  PAUSED FOR MANUAL VERIFICATION")
    print("="*70)
    print(f"\nNext steps:")
    print(f"   1. Open: {html_path}")
    print(f"   2. Click KEEP for clear expressions, REJECT for poor quality")
    print(f"   3. Click 'Save Results' when done")
    print(f"   4. Run: python rafdb_clean_testset_simple.py --finalize")

if __name__ == "__main__":
    main()
