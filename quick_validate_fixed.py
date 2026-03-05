#!/usr/bin/env python3
"""
Quick Validation with Preprocessing Fix
Converts RAF-DB color images to grayscale for FER+ model compatibility
Expected improvement: 11% → 40-60%
"""

import os
import sys
import json
import pandas as pd
import torch
import numpy as np
from pathlib import Path
from PIL import Image

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from emotion_model import load_model, EMOTIONS_7, EMOTIONS_8
from torchvision import transforms

# Configuration
TEST_SET_PATH = r"e:\test_samples_expanded\manifest.csv"
MODEL_PATH = r"e:\facial recogintion\models\emotion_convnext_fixed_20260301_123024.pth"

# Fixed preprocessing for FER+ model on RAF-DB
def get_grayscale_transform():
    """Transform: Grayscale → Resize → Normalize (for FER+ model)"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # Convert to 3-channel grayscale
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def predict_grayscale(model, image_path, device, num_classes=8):
    """Predict with grayscale preprocessing"""
    transform = get_grayscale_transform()
    
    # Load image
    image = Image.open(image_path).convert('RGB')
    
    # Preprocess
    tensor = transform(image).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
    
    # Get prediction
    conf, idx = probs.max(0)
    emotions_list = EMOTIONS_7 if num_classes == 7 else EMOTIONS_8
    emotion = emotions_list[idx.item()]
    
    return emotion, conf.item()

def select_stratified_samples(manifest_df):
    """Select same 10 samples as before for comparison"""
    samples = []
    
    # 2 fear (lowest quality)
    fear_samples = manifest_df[manifest_df['emotion'] == 'fear'].nsmallest(2, 'quality_score')
    samples.append(fear_samples)
    
    # 2 disgust
    disgust_samples = manifest_df[manifest_df['emotion'] == 'disgust'].nsmallest(2, 'quality_score')
    samples.append(disgust_samples)
    
    # 1 each of others
    for emotion in ['happy', 'neutral', 'surprise', 'sad', 'angry']:
        emotion_sample = manifest_df[manifest_df['emotion'] == emotion].sample(1, random_state=42)
        samples.append(emotion_sample)
    
    return pd.concat(samples, ignore_index=True)

def run_inference_fixed(model, device, sample_df, num_classes):
    """Run inference with grayscale preprocessing"""
    results = []
    
    print("\n[INFERENCE - FIXED PREPROCESSING]")
    print("Converting color → grayscale, 224×224, ImageNet norm")
    print("-" * 70)
    
    for idx, row in sample_df.iterrows():
        image_path = row['original_path']
        true_emotion = row['emotion']
        quality_score = row['quality_score']
        
        if not os.path.exists(image_path):
            print(f"   ✗ Missing: {image_path}")
            continue
        
        try:
            # Run prediction with grayscale preprocessing
            emotion, confidence = predict_grayscale(model, image_path, device, num_classes)
            
            # Map prediction
            predicted_emotion = emotion.lower()
            
            # Check correctness
            correct = predicted_emotion == true_emotion.lower()
            
            result = {
                'image': row['filename'],
                'true_emotion': true_emotion,
                'predicted_emotion': predicted_emotion,
                'confidence': confidence,
                'correct': correct,
                'quality_score': quality_score
            }
            results.append(result)
            
            status = "✓" if correct else "✗"
            print(f"   {status} {row['filename']}: {true_emotion} → {predicted_emotion} "
                  f"(conf={confidence:.2f}, qual={quality_score:.2f})")
            
        except Exception as e:
            print(f"   ✗ Error on {row['filename']}: {e}")
            continue
    
    return results

def analyze_results(results, prev_results=None):
    """Analyze and compare with previous results"""
    if len(results) == 0:
        print("\n❌ No valid results collected")
        return None
    
    # Calculate accuracy
    correct_count = sum(r['correct'] for r in results)
    accuracy = correct_count / len(results) * 100
    
    print("\n[COMPARISON: BEFORE vs AFTER PREPROCESSING FIX]")
    print("=" * 70)
    
    if prev_results:
        prev_correct = sum(r['correct'] for r in prev_results)
        prev_accuracy = prev_correct / len(prev_results) * 100
        improvement = accuracy - prev_accuracy
        
        print(f"   BEFORE (RGB):     {prev_accuracy:5.1f}% ({prev_correct}/{len(prev_results)} correct)")
        print(f"   AFTER (Grayscale): {accuracy:5.1f}% ({correct_count}/{len(results)} correct)")
        print(f"   IMPROVEMENT:      {improvement:+5.1f}% ({improvement/prev_accuracy*100:+.0f}% relative)")
    else:
        print(f"   AFTER (Grayscale): {accuracy:.1f}% ({correct_count}/{len(results)} correct)")
    
    print("=" * 70)
    
    # Per-emotion breakdown
    print("\n[PER-EMOTION BREAKDOWN]")
    print("-" * 70)
    
    emotions_tested = set(r['true_emotion'] for r in results)
    for emotion in sorted(emotions_tested):
        emotion_results = [r for r in results if r['true_emotion'] == emotion]
        emotion_correct = sum(r['correct'] for r in emotion_results)
        emotion_acc = emotion_correct / len(emotion_results) * 100 if emotion_results else 0
        avg_conf = np.mean([r['confidence'] for r in emotion_results]) if emotion_results else 0
        avg_qual = np.mean([r['quality_score'] for r in emotion_results]) if emotion_results else 0
        
        # Compare with previous if available
        if prev_results:
            prev_emotion_results = [r for r in prev_results if r['true_emotion'] == emotion]
            prev_emotion_correct = sum(r['correct'] for r in prev_emotion_results)
            prev_emotion_acc = prev_emotion_correct / len(prev_emotion_results) * 100 if prev_emotion_results else 0
            delta = emotion_acc - prev_emotion_acc
            print(f"   {emotion:>10}: {emotion_correct}/{len(emotion_results)} correct "
                  f"({emotion_acc:5.1f}%, {delta:+5.1f}%) | conf={avg_conf:.2f}")
        else:
            print(f"   {emotion:>10}: {emotion_correct}/{len(emotion_results)} correct "
                  f"({emotion_acc:5.1f}%) | conf={avg_conf:.2f}")
    
    # Decision for Phase 2
    print("\n[DECISION FOR PHASE 2]")
    print("-" * 70)
    
    if accuracy >= 40:
        decision = "PROCEED TO FINE-TUNING"
        reason = f"Preprocessing fix successful ({accuracy:.1f}%). Rebuild classifier head for 7-class and fine-tune 5 epochs."
        expected_final = "85-90%"
    elif accuracy >= 25:
        decision = "EXTENDED FINE-TUNING"
        reason = f"Moderate improvement ({accuracy:.1f}%). Need 10+ epochs and architecture review."
        expected_final = "70-80%"
    else:
        decision = "INVESTIGATE CLASS MAPPING"
        reason = f"Minimal improvement ({accuracy:.1f}%). Check FER+→RAF-DB class label alignment."
        expected_final = "Unknown"
    
    print(f"   Decision: {decision}")
    print(f"   Reason: {reason}")
    print(f"   Expected final: {expected_final}")
    
    return {
        'accuracy': accuracy,
        'improvement': improvement if prev_results else None,
        'decision': decision,
        'expected_final': expected_final
    }

def main():
    print("="*70)
    print("Quick Validation with Preprocessing Fix")
    print("Color → Grayscale conversion for FER+ model compatibility")
    print("="*70)
    
    # Load manifest
    if not os.path.exists(TEST_SET_PATH):
        print(f"❌ Test set manifest not found: {TEST_SET_PATH}")
        return
    
    manifest_df = pd.read_csv(TEST_SET_PATH)
    print(f"✓ Loaded {len(manifest_df)} samples from manifest")
    
    # Select same stratified samples
    validation_df = select_stratified_samples(manifest_df)
    print(f"✓ Selected {len(validation_df)} stratified samples")
    
    # Load model
    print("\n[SETUP] Loading model...")
    try:
        model, device, num_classes = load_model(MODEL_PATH)
        print(f"✓ Model loaded: {num_classes} classes on {device}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    # Load previous results for comparison
    prev_results = None
    prev_results_path = r"e:\test_samples_expanded\quick_validation_results.json"
    if os.path.exists(prev_results_path):
        with open(prev_results_path, 'r') as f:
            prev_data = json.load(f)
            prev_results = prev_data.get('per_sample_results', None)
        print(f"✓ Loaded previous results for comparison")
    
    # Run inference with fixed preprocessing
    results = run_inference_fixed(model, device, validation_df, num_classes)
    
    # Analyze and compare
    decision = analyze_results(results, prev_results)
    
    # Save results
    if decision:
        output_path = r"e:\test_samples_expanded\quick_validation_fixed_results.json"
        with open(output_path, 'w') as f:
            json.dump({
                'decision': decision,
                'per_sample_results': results,
                'comparison': {
                    'previous_accuracy': sum(r['correct'] for r in prev_results) / len(prev_results) * 100 if prev_results else None,
                    'new_accuracy': decision['accuracy'],
                    'improvement': decision['improvement']
                } if prev_results else None
            }, f, indent=2)
        print(f"\n✓ Results saved: {output_path}")

if __name__ == "__main__":
    main()
