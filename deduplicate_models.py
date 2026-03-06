import os
import hashlib
import shutil

def get_file_hash(file_path):
    hash_sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()

def deduplicate_models(model_dir):
    duplicates_dir = os.path.join(model_dir, "duplicates")
    if not os.path.exists(duplicates_dir):
        os.makedirs(duplicates_dir)
        
    hashes = {}
    total_files = 0
    duplicate_count = 0
    
    print(f"Scanning {model_dir} for duplicates...")
    
    # Get all .pth files recursively in the root trained model folder
    # but skip the duplicates folder itself
    for root, dirs, files in os.walk(model_dir):
        if "duplicates" in root:
            continue
            
        for file in files:
            if file.endswith(".pth"):
                total_files += 1
                file_path = os.path.join(root, file)
                file_hash = get_file_hash(file_path)
                
                if file_hash in hashes:
                    duplicate_count += 1
                    original = hashes[file_hash]
                    print(f"Duplicate found: {file} is identical to {original}")
                    
                    # Move duplicate to duplicates folder
                    dest_path = os.path.join(duplicates_dir, file)
                    # If filename conflict in duplicates folder, rename it
                    if os.path.exists(dest_path):
                        base, ext = os.path.splitext(file)
                        dest_path = os.path.join(duplicates_dir, f"{base}_hash_{file_hash[:8]}{ext}")
                    
                    try:
                        shutil.move(file_path, dest_path)
                    except Exception as e:
                        print(f"Error moving {file}: {str(e)}")
                else:
                    hashes[file_hash] = file
                    
    print("-" * 50)
    print(f"Total files scanned: {total_files}")
    print(f"Unique files found: {total_files - duplicate_count}")
    print(f"Duplicates moved to '{duplicates_dir}': {duplicate_count}")

if __name__ == "__main__":
    deduplicate_models(r"C:\facial recogintion\trained model")
