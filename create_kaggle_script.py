"""Helper script to create Kaggle-adapted training script from the local one."""
import re

with open(r"C:\facial recogintion\sota_train_rafdb.py", "r", encoding="utf-8") as f:
    content = f.read()

# ---- Path replacements for Kaggle Linux ----
content = content.replace(
    r'r"C:\facial recogintion\download\RAF-DB (Dev-ShuvoAlok)\DATASET"',
    '"/kaggle/working/dataset"'
)
content = content.replace(
    r'r"C:\facial recogintion\ensemble_seed123_acc_88.53_epoch_28.pth"',
    '"/kaggle/working/ensemble_seed123_acc_88.53_epoch_28.pth"'
)
content = content.replace(
    r'r"C:\facial recogintion\training_output"',
    '"/kaggle/working/training_output"'
)
content = content.replace(
    r'r"C:\facial recogintion\logs"',
    '"/kaggle/working/logs"'
)
content = content.replace(
    r'r"C:\facial recogintion\rafdb_fiqa_manifest.csv"',
    '"/kaggle/working/rafdb_fiqa_manifest.csv"'
)
content = content.replace(
    r'r"C:\facial recogintion\download\9 Facial Expressions YOLO\9 Facial Expressions you need\train\images"',
    '"/kaggle/working/yolo_images"'
)
content = content.replace(
    r'r"C:\facial recogintion"',
    '"/kaggle/working"'
)

# ---- Kaggle-optimized defaults ----
content = content.replace(
    '"batch_size": 8,           # Reduced for 6GB VRAM with deep unfreezing',
    '"batch_size": 32,          # Kaggle T4 has 16GB VRAM'
)
content = content.replace(
    '"num_workers": 4,          # Optimal for SSD',
    '"num_workers": 2,          # Kaggle typically has 2 CPUs'
)

# ---- Add per-epoch checkpoint saving ----
# Find the "Save best model" section and add per-epoch saving after it
old_save = '''        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0

            best_path = output_dir / f"sota_rafdb_best_{timestamp}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,'''

new_save = '''        # Save per-epoch checkpoint (Kaggle cloud safety)
        epoch_ckpt_path = output_dir / f"sota_rafdb_epoch{epoch+1:02d}_{timestamp}.pth"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "train_acc": train_acc,
            "phase": current_phase,
        }, epoch_ckpt_path)
        logger.info(f"  Saved epoch checkpoint: {epoch_ckpt_path.name}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0

            best_path = output_dir / f"sota_rafdb_best_{timestamp}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,'''

content = content.replace(old_save, new_save)

with open(r"C:\facial recogintion\sota_train_kaggle.py", "w", encoding="utf-8") as f:
    f.write(content)

print(f"SUCCESS: sota_train_kaggle.py created ({len(content)} bytes)")
