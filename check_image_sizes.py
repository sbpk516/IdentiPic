"""Check image sizes at different stages"""
from PIL import Image
from pathlib import Path
import random

print("=" * 70)
print("📏 Image Sizes at Each Stage")
print("=" * 70)
print()

# Check raw images
raw_dir = Path('data/raw')
if raw_dir.exists():
    print("📁 STAGE 1: Raw Images (Original)")
    for person_dir in sorted(raw_dir.iterdir()):
        if person_dir.is_dir():
            images = list(person_dir.glob('*.jpg'))[:3]  # Check first 3
            if images:
                print(f"\n  {person_dir.name}:")
                for img_path in images:
                    img = Image.open(img_path)
                    print(f"    {img_path.name}: {img.width}x{img.height} pixels")

print()
print("-" * 70)
print()

# Check processed images
processed_dir = Path('data/processed')
if processed_dir.exists():
    print("📁 STAGE 3: Processed Images (After MTCNN crop + resize)")
    for person_dir in sorted(processed_dir.iterdir()):
        if person_dir.is_dir():
            images = list(person_dir.glob('*.jpg'))[:3]  # Check first 3
            if images:
                print(f"\n  {person_dir.name}:")
                for img_path in images:
                    img = Image.open(img_path)
                    print(f"    {img_path.name}: {img.width}x{img.height} pixels")

print()
print("-" * 70)
print()

# Check augmented images
aug_dir = Path('data/augmented')
if aug_dir.exists():
    print("📁 STAGE 3b: Augmented Images (Same as processed)")
    person_dirs = [d for d in aug_dir.iterdir() if d.is_dir()]
    if person_dirs:
        sample_dir = person_dirs[0]
        images = list(sample_dir.glob('*.jpg'))[:3]
        print(f"\n  {sample_dir.name} (sample):")
        for img_path in images:
            img = Image.open(img_path)
            print(f"    {img_path.name}: {img.width}x{img.height} pixels")

print()
print("=" * 70)
print("🎯 SUMMARY")
print("=" * 70)
print()
print("Stage 1 (Raw):       VARIES (original photo size)")
print("Stage 2 (MTCNN):     Works on original size")
print("Stage 3 (Processed): 224 x 224 pixels (FIXED)")
print("Stage 4 (Model):     224 x 224 pixels (FIXED)")
print()
print("💡 The model ALWAYS sees 224x224 images!")

