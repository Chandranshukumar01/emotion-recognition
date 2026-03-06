# Project Model Checkpoints Inventory

**Location:** `C:\facial recogintion\trained model`

I have successfully consolidated 23 scattered `.pth` files into the unified `trained model` directory. The table below provides a detailed structural and performance analysis of every checkpoint.

### The "Best" Model Verification
The analysis proves that your highest performing checkpoints (e.g., `ensemble_seed123_acc_88.53...`) are structured as **ConvNeXt-Tiny**. They expect 768 input features in the head. Using ConvNeXt-Small will not work with these files.

| Filename | Architecture | Final Layer Name (in state_dict) | Input Features | Classes | Epoch | Val Acc % |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ensemble_seed123_acc_88.53_epoch_28 (1).pth` | ConvNeXt-Tiny | `head.fc.weight` | 768 | 7 | 28 | 88.53 |
| `ensemble_seed123_acc_88.53_epoch_28.pth` | ConvNeXt-Tiny | `head.fc.weight` | 768 | 7 | 28 | 88.53 |
| `ensemble_seed123_acc_88.53_epoch_28_1.pth` | ConvNeXt-Tiny | `head.fc.weight` | 768 | 7 | 28 | 88.53 |
| `ensemble_seed456_acc_87.42_epoch_24 (1).pth` | ConvNeXt-Tiny | `head.fc.weight` | 768 | 7 | 24 | 87.42 |
| `ensemble_seed456_acc_87.42_epoch_24.pth` | ConvNeXt-Tiny | `head.fc.weight` | 768 | 7 | 24 | 87.42 |
| `best_model_acc_86.93_epoch_26 (1).pth` | ConvNeXt-Tiny | `head.fc.weight` | 768 | 7 | 26 | 86.93 |
| `best_model_acc_86.93_epoch_26.pth` | ConvNeXt-Tiny | `head.fc.weight` | 768 | 7 | 26 | 86.93 |
| `sota_best_20260302_142703.pth` | ConvNeXt-Tiny | `classifier.2.weight` | 768 | 7 | 37 | 84.03 |
| `best_20260302_180455_ep5_acc83.78.pth` | ConvNeXt-Tiny | `classifier.2.weight` | 768 | 7 | 4 | 83.78 |
| `best_20260302_180455_ep1_acc83.70.pth` | ConvNeXt-Tiny | `classifier.2.weight` | 768 | 7 | 0 | 83.70 |
| `best_20260302_180455_ep3_acc83.54.pth` | ConvNeXt-Tiny | `classifier.2.weight` | 768 | 7 | 2 | 83.54 |
| `sota_rafdb_best_20260302_101016.pth` | ConvNeXt-Tiny | `classifier.2.weight` | 768 | 7 | 9 | 79.54 |
| `sota_rafdb_e10_20260302_101016.pth` | ConvNeXt-Tiny | `classifier.2.weight` | 768 | 7 | 9 | 79.54 |
| `sota_rafdb_best_20260302_115916.pth` | ConvNeXt-Tiny | `classifier.2.weight` | 768 | 7 | 10 | 78.73 |
| `sota_rafdb_e10_20260302_115916.pth` | ConvNeXt-Tiny | `classifier.2.weight` | 768 | 7 | 9 | 77.10 |
| `best_model.pth` | ConvNeXt-Tiny | `classifier.2.weight` | 768 | 7 | 8 | 67.40 |
| `emotion_convnext_fixed_20260301_123024.pth` | ConvNeXt-Tiny | `backbone.classifier.2.weight` | 768 | 8 | 14 | 67.01 |
| `best_20260303_122325_ep30_acc53.87.pth` | ConvNeXt-Tiny | `classifier.4.weight` | 768 | 7 | 29 | 53.87 |
| `best_20260303_122325_ep26_acc53.79.pth` | ConvNeXt-Tiny | `classifier.4.weight` | 768 | 7 | 25 | 53.79 |
| `best_20260303_122325_ep29_acc53.38.pth` | ConvNeXt-Tiny | `classifier.4.weight` | 768 | 7 | 28 | 53.38 |
| `ensemble_seed123_acc_38.62_epoch_1.pth` | ConvNeXt-Tiny | `head.fc.weight` | 768 | 7 | 1 | 38.62 |
| `emotion_convnext_rafdb_7class.pth` | ConvNeXt-Tiny | `backbone.backbone.classifier.2.weight` | 768 | 7 | 4 | N/A |
| `f.pth` | ConvNeXt-Tiny | `head.fc.weight` | 768 | 7 | 19 | N/A |
