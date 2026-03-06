# Goal Description
The objective is to create the ultimate `sota_train_v7.py` script for Kaggle. The goal is to shatter the current 88.53% accuracy ceiling and reach >90% on the RAF-DB dataset using an optimized ConvNeXt architecture. To achieve this, we will choose **Option 1: Fine-tune from the 88.53% checkpoint**.

Starting from scratch (Option 2) would take 30-50+ hours of compute time and is unnecessary since we already have excellent feature extractors learned in the 88% model. Fixing the bug and rerunning (Option 3) from scratch would just recreate the 8-hour waste. 

## Strategy: Hyper-Tuning the 88.53% Model
1. **Load the Champion (ConvNeXt-Tiny):** We must ensure the Kaggle environment correctly mounts the `ensemble_seed123_acc_88.53_epoch_28.pth` file. Crucially, the script will use the **ConvNeXt-Tiny** architecture to perfectly match these weights. We are dropping the `Small` and `SEBlock` changes from v6a because they are incompatible with this 88% intelligence.
2. **Fix EMA (The Secret Weapon):** The Exponential Moving Average (EMA) model was fundamentally broken in v6 (updating per-epoch). In v7, EMA will update **per-batch**, correctly capturing the smoothed weights across the loss landscape.
3. **Gentle Refinement:** Because the model is already 88% accurate, we don't need violent training. The learning rate will be lowered, and progressive unfreezing will be shorter.

## Proposed Changes
We will create `sota_train_v7.py`. 

### Training Script (`sota_train_v11.py`)
- **Combined Intelligence:** Merging the winning features of v9 (TrivialAugment, Stochastic Weight Averaging for the final 10 epochs) and v10 (Self-Distillation matching from a frozen teacher model to prevent forgetting deep layer knowledge).
- **Targeted 7-Hour Window:** Hardcoded for 25 epochs at 224px. Given the ~16 min/epoch speed observed, this will take exactly 6.6 hours, securely utilizing the remaining Kaggle allocation.
- **Micro-Learning Rates:** No complex unfreezing phases. The entire network is unfrozen from Epoch 1 (`full` phase), but protected by mathematically minimal learning rates (Head: 2e-5, deep layers scaling down to 5e-7).
- **Robustness Built-in:** Includes the full Catastrophe Detection system designed previously to instantly output emergency zips on failure to preserve logs.

## Verification Plan
### Automated Tests
- N/A (Kaggle execution)

### Manual Verification
- Verify the script prints `Loaded checkpoint: ...` instead of `No checkpoint found`.
- Verify the EMA accuracy tracks closely with or exceeds the validation accuracy (e.g., if Val is 89%, EMA should be ~89.2%), confirming the per-batch update works.
