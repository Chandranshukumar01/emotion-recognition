import torch
import os

paths = {
    'v6': r'C:\facial recogintion\trained model\ensemble_seed123_acc_88.53_epoch_28.pth',
    'v7': r'C:\facial recogintion\trained model\best_20260302_180455_ep5_acc83.78.pth',
    'v8': r'C:\facial recogintion\trained model\best_20260303_122325_ep30_acc53.87.pth',
    'v9': r'C:\facial recogintion\trained model\v9_temp\training_output_v9\best_20260304_185537_ep1_acc82.07.pth',
    'v10': r'C:\facial recogintion\trained model\v10_temp\training_output_v10\best_20260305_040536_ep8_acc83.54.pth'
}

for name, path in paths.items():
    if not os.path.exists(path):
        print(f'{name}: Missing')
        continue
    try:
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        sd = ckpt.get('model_state_dict', ckpt)
        # Look for classifier weight
        weights = [k for k in sd.keys() if 'classifier' in k and 'weight' in k]
        if weights:
            # Get the last weight (usually the output layer)
            last_w_key = sorted(weights)[-1]
            print(f'{name}: {last_w_key} shape={sd[last_w_key].shape}')
        else:
            print(f'{name}: No classifier weight found')
    except Exception as e:
        print(f'{name}: Error {e}')
