# Overall Summary: SOTA v6a Kaggle Run

**Timestamp of Run:** 2026-03-03 12:23:25
**Hardware:** Kaggle Dual Tesla T4 GPUs
**Duration:** ~8 Hours
**Outcome Accuracy:** 54.14% TTA (Satisfactory? **NO.** Much lower than the 88.53% achieved in v5.)

## What We Tried (The Setup)
- You ran a customized script (`sota_train_v6.py`) on Kaggle using a `convnext_small` backbone with an added Squeeze-and-Excitation (SEBlock) attention mechanism.
- The training was configured for 30 epochs with a batch size of 128 and an aggressive progressive unfreezing schedule ("head" -> "stage34" -> "stage234" -> "full").
- Advanced augmentations (Mixup, CutMix, RandAugment) and Focal Loss were enabled.

## What We Acquired (The Results)
After 8 hours of training, the model yielded the following:
- **Best Validation Accuracy:** 53.87%
- **Standard Test Accuracy:** 53.72%
- **TTA Test Accuracy (5 Augmentations):** 54.14%
- **EMA Test Accuracy:** 8.21% (Random guessing / completely broken)

### Per-Class Breakdown (TTA)
- Surprise: 88.1% (Good)
- Fear: 56.8% (Struggling)
- Disgust: 80.6% (Good)
- Happy: 40.5% (Very Poor)
- Sad: 42.3% (Very Poor)
- Angry: 70.4% (Decent)
- Neutral: 59.4% (Average)

## Why Was the Result Unsatisfactory After 8 Hours? (The Diagnosis)

I have analyzed the `sota_train_v6.py` source code you ran and the `train_v6...log` file. Three critical issues sabotaged this 8-hour run:

### 1. The Model Started from Scratch (Missing Checkpoint)
Look at line 21 in your `train_v6_20260303_122325.log`:
> `WARNING | No checkpoint found — using ImageNet pretrained weights only.`

You did not correctly attach the 88.53% v5 weights to your Kaggle Notebook. Because of this, the script initialized a completely random, untrained classification head. You spent 8 hours trying to train a 50-million parameter model from scratch instead of fine-tuning an already-smart model.

### 2. Severe Under-training (Iteration Deficit)
Because the model started with a random head, it needed a massive amount of training to converge. However, you set `batch_size=128` and `epochs=30`.
- 11,044 training images / 128 batch size = Only **86 batches per epoch**.
- 86 batches × 30 epochs = **2,580 total gradient steps**.
It is mathematically impossible to train a randomized `convnext_small` head to 88% accuracy in just 2,500 steps. It requires tens of thousands of steps. 

### 3. The EMA Bug is Still Present in the Code
In the `sota_train_v6.py` code you ran, line 976 updates the EMA model:
```python
        # EMA update — always on the inner (non-DataParallel) model
        if ema:
            inner_model = model.module if hasattr(model, "module") else model
            ema.update(inner_model)
```
This block is inside the `for epoch in range(config["epochs"]):` loop. This means the EMA weights are only updated **once per epoch** (every 86 batches), rather than after every single batch. With a decay of 0.995, it barely moved from its random initialization, resulting in the abysmal **8.21%** EMA accuracy.

## Next Steps
This 8-hour run was essentially a wash because of the missing dataset/checkpoint link in Kaggle and the short iteration count. To fix this and guarantee an incredible run next time:
1. We must ensure the Kaggle notebook imports the 88.53% v5 `.pth` file as an input dataset.
2. We need to move the EMA update block inside the inner `for batch_idx ...` loop.
3. If starting from scratch, we need 100+ epochs or smaller batch sizes (32/64) to get enough gradient steps. If starting from 88%, 30 epochs is fine, but the checkpoint *must* load.
