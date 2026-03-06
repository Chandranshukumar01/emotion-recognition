# SOTA Training History

## Run: SOTA v6 (2026-03-03)

**Model:** ConvNeXt-Small + SEBlock (7-class head)
**Environment:** Kaggle Dual T4 (2x16GB)
**Timestamp:** 2026-03-03 12:23:25

### Results Summary
| Metric | Value |
| :--- | :--- |
| **Standard Test Accuracy** | 53.72% |
| **EMA Test Accuracy** | **8.21%** (⚠️ Issue detected) |
| **TTA Test Accuracy (5 augs)** | 54.14% |
| **Best Val Accuracy** | 53.87% |

### Class-wise Performance (TTA)
| Emotion | Accuracy |
| :--- | :--- |
| Surprise | 88.1% |
| Fear | 56.8% |
| Disgust | 80.6% |
| Happy | 40.5% |
| Sad | 42.3% |
| Angry | 70.4% |
| Neutral | 59.4% |

### Analysis & Observations
1.  **EMA Discrepancy:** The EMA test accuracy (8.21%) is significantly lower than the standard test accuracy (53.72%). In fact, it is lower than random guessing (~14.3%). This indicates a fundamental issue with how EMA is being updated or evaluated.
2.  **Performance Check:** 54.14% TTA accuracy is relatively low compared to the targeted v5/SOTA performance (previously 84.71% was mentioned). This run seems to have used a different dataset root or potentially suffered from the SAM disabling.
3.  **Inconsistent EMA Trend:** The logs show EMA validation accuracy decreasing from 24.1% (Epoch 1) down to 10.2% (Epoch 30), despite standard training and validation accuracy increasing.

### Artifacts (Kaggle)
- **JSON Results:** `/kaggle/working/training_output_v6/results_20260303_122325.json`
- **Output Directory:** `/kaggle/working/training_output_v6/`

## File Matching & Integrity

✅ **Verified:** The local directory `C:\Users\Extra\Downloads\6a` contains all 15 files shown in the Kaggle output screenshot.

### Primary Training Artifacts (Timestamp 122325)
- [x] `results_20260303_122325.json` (Full test metrics)
- [x] `train_v6_20260303_122325.log` (Training process logs)
- [x] `epoch_log_20260303_122325.csv` (Per-epoch performance data)
- [x] `best_20260303_122325_ep26_acc53.79.pth` (Checkpoint)
- [x] `best_20260303_122325_ep29_acc53.38.pth` (Checkpoint)
- [x] `best_20260303_122325_ep30_acc53.87.pth` (Checkpoint)

### Interrupted/Aborted Runs
The following files exist but contain only headers, indicating aborted attempts:
- `120742`, `121202`, `121354`, `121555`

## Technical Deep Dive & Bug Report

### 1. EMA Implementation Bug (Critical)
*   **Identified Issue:** In `sota_train_v6.py`, the `ema.update(model)` function is called at the end of each **epoch** (line 873) rather than after each **batch**.
*   **Impact:** With an `ema_decay` of 0.995, the EMA model only incorporates 0.5% of the trained weights every ~86 batches. After 30 epochs, the EMA model remains ~86% composed of its initial (random) weights.
*   **Proof:** EMA accuracy started at 24% and decayed toward 8% (random guessing noise) as the training weights moved further from the initial random state while the EMA remained "stuck".

### 2. Under-training / Iteration Deficit
*   **Observation:** The v6 run used a batch size of 128 for 11k images (~86 iterations per epoch). Total training was ~2,580 iterations.
*   **Impact:** For a `convnext_small` (50M params) with a randomized head, 2,500 iterations are insufficient for convergence, especially with progressive unfreezing. This explains the 54% accuracy vs. the ~88% seen in v5.
*   **Recommendation:** Increase epochs to 100+ or reduce batch size to 32/64 to increase the number of weight updates.

### 3. Checkpoint Loading Failure
*   **Observation:** The log shows `No checkpoint found`. The script searched `/kaggle/input` but likely the v5 checkpoint (`ensemble_seed123_acc_88.53_epoch_28.pth`) was not attached to the Kaggle kernel.
*   **Impact:** The model started Stage 1 training from ImageNet weights + a random head, rather than fine-tuning from the 88.53% state.
