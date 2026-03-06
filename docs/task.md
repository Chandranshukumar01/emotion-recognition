# Task: Organize and Analyze All Models

- [x] Create `trained model` folder and move all `.pth` files into it (handling name conflicts) <!-- id: 15 -->
- [x] Analyze each model for Architecture, Layer info, Num classes, and Epoch <!-- id: 16 -->
- [x] Generate a detailed summary artifact comparing all gathered models <!-- id: 17 -->
- [x] Perform a comprehensive local evaluation of ALL checkpoints <!-- id: 19 -->
- [x] Write `sota_train_v7.py` (baseline, hit 83.83% TTA) <!-- id: 20 -->
- [x] Audit and fix bugs in `sota_train_v7.py` <!-- id: 22 -->
- [x] Audit and fix bugs in `sota_train_v8.py` (run failed: Happy=0%, val=47%) <!-- id: 23 -->
- [x] Develop `sota_train_v9.py` (Safe Expert: TrivialAugment + SWA + GradAccum) <!-- id: 24 -->
- [x] Develop `sota_train_v10.py` (Expert Deep: ProgRes + SelfDistill + CutMix70% + LS=0.1) <!-- id: 26 -->
- [x] Run v9 on Kaggle Account 1 and monitor results <!-- id: 25 -->
- [x] Run v10 on Kaggle Account 2 and monitor results <!-- id: 27 -->
- [x] Develop `sota_train_v11.py` (7-Hour Sprint: Distillation + SWA + Micro-LR) <!-- id: 28 -->
- [/] Run v11 on Kaggle and monitor results
