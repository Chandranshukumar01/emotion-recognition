#!/usr/bin/env python3
"""
Quick Validation: 10-sample domain gap assessment
Stratified selection: 2 fear, 2 disgust, 1 each of others
Tests worst-case (fear/disgust) and best-case (happy/neutral) scenarios
"""

import os
import sys
import json
import pandas as pd
import torch
import numpy as np
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from emotion_model import load_model, predict, EMOTIONS

# Configuration
TEST_SET_PATH = r"e:\test_samples_expanded\manifest.csv"
MODEL_PATH = r"e:\facial recogintion\models\emotion_convnext_fixed_20260301_123024.pth"

# RAF-DB to FER+ emotion mapping (7 classes)
RAFDB_EMOTIONS = ['surprise', 'fear', 'disgust', 'happy', 'sad', 'angry', 'neutral']

def select_stratified_samples(manifest_df):
    """Select stratified 10-sample validation set"""
    samples = []
    
    # 2 fear (lowest quality, hardest class)
    fear_samples = manifest_df[manifest_df['emotion'] == 'fear'].nsmallest(2, 'quality_score')
    samples.append(fear_samples)
    
    # 2 disgust (second hardest)
    disgust_samples = manifest_df[manifest_df['emotion'] == 'disgust'].nsmallest(2, 'quality_score')
    samples.append(disgust_samples)
    
    # 1 each of others
    for emotion in ['happy', 'neutral', 'surprise', 'sad', 'angry']:
        emotion_sample = manifest_df[manifest_df['emotion'] == emotion].sample(1, random_state=42)
        samples.append(emotion_sample)
    
    return pd.concat(samples, ignore_index=True)

def run_inference(model, device, sample_df, num_classes):
    """Run inference on samples and collect results"""
    results = []
    
    print("\n[INFERENCE] Running predictions...")
    print("-" * 70)
    
    for idx, row in sample_df.iterrows():
        image_path = row['original_path']
        true_emotion = row['emotion']
        quality_score = row['quality_score']
        
        if not os.path.exists(image_path):
            print(f"   ✗ Missing: {image_path}")
            continue
        
        try:
            # Run prediction with correct num_classes
            emotion, confidence, prob_dict = predict(model, image_path, device, num_classes)
            
            # Map prediction to RAF-DB emotion names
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

def analyze_results(results):
    """Analyze validation results and provide recommendation"""
    if len(results) == 0:
        print("\n❌ No valid results collected")
        return None
    
    # Calculate accuracy
    correct_count = sum(r['correct'] for r in results)
    accuracy = correct_count / len(results) * 100
    
    # Per-emotion breakdown
    print("\n[PER-EMOTION RESULTS]")
    print("-" * 70)
    
    emotions_tested = set(r['true_emotion'] for r in results)
    for emotion in sorted(emotions_tested):
        emotion_results = [r for r in results if r['true_emotion'] == emotion]
        emotion_correct = sum(r['correct'] for r in emotion_results)
        emotion_acc = emotion_correct / len(emotion_results) * 100 if emotion_results else 0
        avg_conf = np.mean([r['confidence'] for r in emotion_results]) if emotion_results else 0
        avg_qual = np.mean([r['quality_score'] for r in emotion_results]) if emotion_results else 0
        
        print(f"   {emotion:>10}: {emotion_correct}/{len(emotion_results)} correct "
              f"({emotion_acc:5.1f}%) | avg conf={avg_conf:.2f}, avg qual={avg_qual:.2f}")
    
    # Quality-confidence correlation
    qualities = [r['quality_score'] for r in results]
    confidences = [r['confidence'] for r in results]
    
    if len(qualities) > 2:
        correlation = np.corrcoef(qualities, confidences)[0, 1]
        print(f"\n   Quality-Confidence correlation: {correlation:.3f}")
        if correlation > 0.5:
            print("   ✓ Strong positive correlation - quality filtering validated")
        elif correlation > 0.2:
            print("   ~ Weak positive correlation - moderate validation")
        else:
            print("   ✗ No correlation - quality metrics may need recalibration")
    
    # Decision recommendation
    print("\n" + "="*70)
    print("[DECISION RECOMMENDATION]")
    print("="*70)
    
    fear_acc = None
    happy_acc = None
    
    for emotion in ['fear', 'happy']:
        emotion_results = [r for r in results if r['true_emotion'] == emotion]
        if emotion_results:
            acc = sum(r['correct'] for r in emotion_results) / len(emotion_results) * 100
            if emotion == 'fear':
                fear_acc = acc
            else:
                happy_acc = acc
    
    # Determine path
    if accuracy >= 80:
        path = "PROCEED"
        action = "Run full 105-sample benchmark"
        reason = "Minimal domain gap detected"
    elif accuracy >= 60:
        path = "FINE-TUNE"
        action = "Fine-tune 5 epochs on RAF-DB training set"
        reason = f"Moderate domain gap (fear: {fear_acc:.0f}%, happy: {happy_acc:.0f}%)"
    else:
        path = "PIVOT"
        action = "Create FER+ test set instead"
        reason = f"Severe domain gap - models trained on FER+ don't generalize to RAF-DB"
    
    print(f"   Aggregate Accuracy: {accuracy:.1f}% ({correct_count}/{len(results)} correct)")
    print(f"   Decision: {path}")
    print(f"   Action: {action}")
    print(f"   Reason: {reason}")
    print("="*70)
    
    return {
        'accuracy': accuracy,
        'samples_tested': len(results),
        'correct': correct_count,
        'path': path,
        'reason': reason,
        'fear_accuracy': fear_acc,
        'happy_accuracy': happy_acc
    }

def main():
    print("="*70)
    print("Quick Validation: 10-Sample Domain Gap Assessment")
    print("="*70)
    
    # Load manifest
    if not os.path.exists(TEST_SET_PATH):
        print(f"❌ Test set manifest not found: {TEST_SET_PATH}")
        return
    
    manifest_df = pd.read_csv(TEST_SET_PATH)
    print(f"✓ Loaded {len(manifest_df)} samples from manifest")
    
    # Select stratified samples
    validation_df = select_stratified_samples(manifest_df)
    print(f"✓ Selected {len(validation_df)} stratified samples:")
    
    for _, row in validation_df.iterrows():
        print(f"   - {row['emotion']:>10}: {row['filename']} (quality={row['quality_score']:.2f})")
    
    # Load model
    print("\n[SETUP] Loading model...")
    try:
        model, device, num_classes = load_model(MODEL_PATH)
        print(f"✓ Model loaded: {num_classes} classes on {device}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    # Run inference
    results = run_inference(model, device, validation_df, num_classes)
    
    # Analyze
    decision = analyze_results(results)
    
    # Save results
    if decision:
        output_path = r"e:\test_samples_expanded\quick_validation_results.json"
        with open(output_path, 'w') as f:
            json.dump({
                'decision': decision,
                'per_sample_results': results
            }, f, indent=2)
        print(f"\n✓ Results saved: {output_path}")

if __name__ == "__main__":
    main()
