# The SOTA Journey: From 83.83% to 85.17% (v7 to v11)

This document tracks the evolution of the facial emotion recognition codebase across multiple iterations, detailing what was tested, why it succeeded or failed, and how the state-of-the-art (SOTA) score was ultimately achieved.

---

## The Baseline: v7 (The Reference)
**Goal:** Establish a verified baseline using the 83.78% checkpoint with a clean architecture.

*   **Architecture & Setup:**
    *   ConvNeXt-Tiny (exact match to base weights).
    *   No SE-blocks (removed due to incompatibility).
    *   Focal Loss ($\gamma=2.0$).
*   **What was used:** Standard EMA (Exponential Moving Average) per-batch, MixUp (0.2), and basic augmentations.
*   **Results:**
    *   **Cloud Acc:** 83.83% TTA
    *   **Local Std:** 83.28%
    *   **Local TTA:** **85.17%** 🏆
*   **What we learned:** The base model is extremely strong. "Neutral" and "Happy" features are heavily entrenched. We need to focus on lifting "Fear" and "Disgust." Interestingly, v7 performs slightly better on the local test set than it did on the cloud.

---

## The Collapse: v8 (The Failed Experiment)
**Goal:** Aggressively penalize the easy classes to force the network to learn Fear and Disgust.

*   **What was changed:**
    *   Focal Loss $\gamma$ increased from 2.0 to 3.0.
    *   MixUp $\alpha$ doubled from 0.2 to 0.4.
    *   Added SE-blocks back into the architecture.
*   **Results (Local Cloud):**
    *   **Cloud Val:** ~47%
    *   **Local Std:** 19.65%
    *   **Local TTA:** **19.46%**
    *   **Failed:** The run was a disaster. Overall validation plummeted, and weights were corrupted.
    *   **Class Collapse:** The "Happy" class (usually the easiest) collapsed completely to 0.0% accuracy.
*   **What we learned:** The architecture change (SE-blocks) corrupted the pre-trained weights. Furthermore, $\gamma=3.0$ over-penalized the dominant classes so severely that the network forgot how to classify them entirely. This necessitated the creation of the **Catastrophe Detector**.

---

## The Breakthrough: v9 (Safe Expert - SOTA Record)
**Goal:** Break the 85% barrier using mathematically safe upgrades that protect the intelligence of the baseline model.

*   **What was changed:**
    *   Reverted to v7 (No SE-blocks, $\gamma=2.0$).
    *   **TrivialAugmentWide:** Replaced standard augmentations with a more robust, parameter-free augmentation suite.
    *   **Gradient Accumulation:** Doubled the effective batch size to 256 for smoother gradient steps.
    *   **SWA (Stochastic Weight Averaging):** Activated for the final 10 epochs to find a wider, flatter local minimum in the loss landscape.
*   **Results (Kaggle Cloud):**
    *   **Cloud Acc:** 85.17% TTA
    *   **Local Std:** 83.18%
    *   **Local TTA:** **85.07%**
*   **What we learned:** SWA and TrivialAugment are an incredibly powerful combination for fine-tuning. However, unfreezing the deepest layers with a standard learning rate schedule caused temporary validation drops, suggesting the features were slightly bruised before SWA rescued them.

---

## The Over-Correction: v10 (Deep Thinking)
**Goal:** Prevent the validation drop seen in v9 by adding extreme regularization and a Teacher model.

*   **What was changed:**
    *   **Self-Distillation (Teacher):** Used a frozen copy of the 83.78% model to guide the training and prevent "forgetting."
    *   Extreme Regularization: CutMix (70%), Label Smoothing (0.1), and progressive image resolution (192px -> 256px).
*   **Results (Kaggle Cloud):**
    *   **Cloud Acc:** 84.29% TTA
    *   **Local Std:** 82.76%
    *   **Local TTA:** **84.13%**
*   **What we learned:** The Self-Distillation Teacher *worked perfectly* (validation never dropped when layers were unfrozen). However, the extreme combination of CutMix + Label Smoothing + Distillation made the task *too hard*. The network under-fit and couldn't surpass the base model's knowledge.

---

## The Finale: v11 (7-Hour Sprint)
**Goal:** Combine the absolute best elements of v9 (TrivialAugment/SWA) and v10 (Teacher Distillation) into a single, highly-polished 7-hour run.

*   **What is being used:**
    *   TrivialAugment + SWA (from v9).
    *   Self-Distillation Teacher (from v10).
    *   **Microscopic Learning Rates:** The entire network is unfrozen, but learning rates are scaled from `2e-5` (head) down to `5e-7` (deep features) to safely *polish* the weights rather than rewrite them.
    *   Hard-capped at **25 Epochs**.
*   **Expected Results:** Currently running on Kaggle. The goal is to safely refine the 85.17% weights without breaking the underlying logic.
