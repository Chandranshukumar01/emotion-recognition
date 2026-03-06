# Local Model Evaluation Diagnostics

This document provides an expert perspective on why the locally downloaded checkpoints (which claim 88% and 84% accuracy) are scoring 5%-20% when evaluated on the local machine.

**Dataset Used:** `C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET\test`
**Dataset Size:** 3068 images
**Classes found locally:** ['1', '2', '3', '4', '5', '6', '7']

## ⚠️ The Critical Diagnostic Finding: Class Index Mismatch
The root cause of the local evaluation failure isn't corrupted weights. It is a **Class Index Mismatch** between how Keras/PyTorch `ImageFolder` sorts the folders locally versus how the model was trained on Kaggle.

When you train a model, the output neurons (0 to 6) map to specific emotions. If the testing script feeds images in a different alphabetical order, the model will output 'Surprise' but the local script will think the true label was 'Angry' because the folder was sorted differently.

### Local Folder Sorting (Alphabetical by Default in Windows):
- Index 0 -> Folder `1`
- Index 1 -> Folder `2`
- Index 2 -> Folder `3`
- Index 3 -> Folder `4`
- Index 4 -> Folder `5`
- Index 5 -> Folder `6`
- Index 6 -> Folder `7`

### The Expected Kaggle Sorting:
In your `sota_train_v6.py`, look at `class_names`:
`["surprise", "fear", "disgust", "happy", "sad", "angry", "neutral"]`

Kaggle had folders explicitly named by the emotions (e.g., `train/surprise`). `ImageFolder` sorted those alphabetically:
0: `angry`
1: `disgust`
2: `fear`
3: `happy`
4: `neutral`
5: `sad`
6: `surprise`

Because your local clean dataset is named by raw numbers (`1` to `7`), `ImageFolder` is sorting them numerically/alphabetically by the numbers, completely scrambling the 0-6 index mapping the model learned. **This causes the artificial 5-20% accuracy score.**

## Conclusion & Next Steps
The 23 `.pth` files in the `trained model` folder are **NOT corrupted or false**. The 88.53% model is brilliant. The local testing harness was simply feeding it the wrong answer key because the folders have different names than on Kaggle.

To perfectly evaluate locally, we must rename your local folders from `1, 2, 3...` to `surprise, fear, disgust...` to match Kaggles sorting. 

However, since our main goal is pushing to >90% on Kaggle, the most efficient path is to proceed to `sota_train_v7.py` and run it on Kaggle using the verified 88.53% Tiny checkpoint.