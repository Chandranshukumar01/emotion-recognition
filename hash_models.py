import os
import hashlib
import collections

dir_path = r'C:\facial recogintion\trained model'
hashes = collections.defaultdict(list)

# Get all .pth files
files = []
for dp, dn, filenames in os.walk(dir_path):
    for f in filenames:
        if f.endswith('.pth'):
            files.append(os.path.join(dp, f))

print(f"Total files to hash: {len(files)}")
print("-" * 50)

# Hash each file
for i, f in enumerate(files, 1):
    size_mb = os.path.getsize(f) / (1024 * 1024)
    print(f"[{i}/{len(files)}] Hashing {os.path.basename(f)} ({size_mb:.1f} MB)... ", end="", flush=True)
    
    # Calculate SHA-256
    sha256_hash = hashlib.sha256()
    with open(f, "rb") as file:
        # Read in 4MB chunks
        for chunk in iter(lambda: file.read(4096 * 1024), b""):
            sha256_hash.update(chunk)
            
    file_hash = sha256_hash.hexdigest()
    hashes[file_hash].append(f)
    print(f"Done: {file_hash[:8]}")

print("\n" + "=" * 50)
print("DUPLICATE GROUPS FOUND:")
print("=" * 50)
found_dupes = False
for h, paths in hashes.items():
    if len(paths) > 1:
        found_dupes = True
        print(f"\nHash {h[:8]}... matches:")
        for p in paths:
            print(f"  - {os.path.basename(p)}")
            
if not found_dupes:
    print("No duplicates found!")
