"""
Create train/validation/test splits BEFORE augmentation (PROPER METHOD).

This script fixes data leakage by:
1. Splitting PROCESSED (original) data first
2. Augmentation will be applied ONLY to training data later
3. Val/Test remain pure original images

Split ratios:
- Train: 70%
- Validation: 15%
- Test: 15%

Usage:
    python scripts/create_splits_proper.py
"""

import os
import shutil
from pathlib import Path
import random
import json
from tqdm import tqdm


# Configuration
PROCESSED_DATA_DIR = Path('data/processed')
SPLITS_DIR = Path('data/splits_proper')
SEED = 42

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6, "Ratios must sum to 1.0"


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)


def create_splits_for_person(person_dir, output_dir, person_name):
    """
    Create train/val/test splits for one person from ORIGINAL images.
    
    Args:
        person_dir: Path to person's processed (original) images
        output_dir: Path to splits directory
        person_name: Name of person
        
    Returns:
        dict: Split statistics
    """
    # Get all images
    image_files = sorted([
        f for f in person_dir.iterdir() 
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
    ])
    
    if len(image_files) == 0:
        return None
    
    # Shuffle
    random.shuffle(image_files)
    
    # Calculate split sizes
    total = len(image_files)
    train_size = int(total * TRAIN_RATIO)
    val_size = int(total * VAL_RATIO)
    # Test gets the remainder to ensure all images are used
    
    # Split files
    train_files = image_files[:train_size]
    val_files = image_files[train_size:train_size + val_size]
    test_files = image_files[train_size + val_size:]
    
    # Create output directories
    train_dir = output_dir / 'train' / person_name
    val_dir = output_dir / 'val' / person_name
    test_dir = output_dir / 'test' / person_name
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy files (preserve originals)
    for f in train_files:
        shutil.copy2(f, train_dir / f.name)
    
    for f in val_files:
        shutil.copy2(f, val_dir / f.name)
    
    for f in test_files:
        shutil.copy2(f, test_dir / f.name)
    
    return {
        'person': person_name,
        'total': total,
        'train': len(train_files),
        'val': len(val_files),
        'test': len(test_files)
    }


def create_class_mapping(splits_dir):
    """Create class name to index mapping."""
    train_dir = splits_dir / 'train'
    classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}
    
    return {
        'class_to_idx': class_to_idx,
        'idx_to_class': idx_to_class,
        'num_classes': len(classes)
    }


def main():
    set_seed(SEED)
    
    print("=" * 70)
    print("📂 IdentiPic Train/Val/Test Splits (PROPER METHOD - NO DATA LEAKAGE)")
    print("=" * 70)
    print()
    print("📋 Configuration:")
    print(f"   Input: {PROCESSED_DATA_DIR} (ORIGINAL images)")
    print(f"   Output: {SPLITS_DIR}")
    print(f"   Train: {TRAIN_RATIO*100:.0f}% | Val: {VAL_RATIO*100:.0f}% | Test: {TEST_RATIO*100:.0f}%")
    print(f"   Random seed: {SEED}")
    print()
    print("⚠️  IMPORTANT: Val/Test will NOT be augmented (proper ML practice)")
    print()
    
    # Create output directory
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get all person directories
    person_dirs = sorted([
        d for d in PROCESSED_DATA_DIR.iterdir() 
        if d.is_dir()
    ])
    
    if len(person_dirs) == 0:
        print(f"❌ No person directories found in {PROCESSED_DATA_DIR}")
        return
    
    print("🔄 Creating splits...\n")
    
    all_stats = []
    
    # Process each person
    for person_dir in tqdm(person_dirs, desc="Processing", ncols=80):
        person_name = person_dir.name
        stats = create_splits_for_person(person_dir, SPLITS_DIR, person_name)
        
        if stats:
            all_stats.append(stats)
    
    # Save metadata
    metadata = {
        'split_ratios': {
            'train': TRAIN_RATIO,
            'val': VAL_RATIO,
            'test': TEST_RATIO
        },
        'seed': SEED,
        'class_mapping': create_class_mapping(SPLITS_DIR),
        'note': 'Original images only - augmentation applied separately to training data'
    }
    
    metadata_file = SPLITS_DIR / 'metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n💾 Metadata saved to: {metadata_file}")
    
    # Print summary
    print()
    print("=" * 70)
    print("📊 SPLIT SUMMARY")
    print("=" * 70)
    print()
    
    # Per-person breakdown
    print("📋 Per-Person Breakdown:")
    print(f"   {'Person':<20} {'Total':<8} {'Train':<8} {'Val':<8} {'Test':<8}")
    print("   " + "-" * 52)
    
    total_images = 0
    total_train = 0
    total_val = 0
    total_test = 0
    
    for stats in all_stats:
        print(f"   {stats['person']:<20} {stats['total']:<8} "
              f"{stats['train']:<8} {stats['val']:<8} {stats['test']:<8}")
        total_images += stats['total']
        total_train += stats['train']
        total_val += stats['val']
        total_test += stats['test']
    
    print("   " + "-" * 52)
    print(f"   {'TOTAL':<20} {total_images:<8} {total_train:<8} {total_val:<8} {total_test:<8}")
    print()
    
    # Actual percentages
    train_pct = (total_train / total_images * 100) if total_images > 0 else 0
    val_pct = (total_val / total_images * 100) if total_images > 0 else 0
    test_pct = (total_test / total_images * 100) if total_images > 0 else 0
    
    print(f"📊 Actual Split Percentages:")
    print(f"   Train: {train_pct:.1f}% | Val: {val_pct:.1f}% | Test: {test_pct:.1f}%")
    print()
    
    # Class mapping
    class_mapping = metadata['class_mapping']
    print("🏷️  Class Mapping:")
    for idx, name in sorted(class_mapping['idx_to_class'].items(), key=lambda x: int(x[0])):
        print(f"   {idx}: {name}")
    print()
    
    print("=" * 70)
    print("✅ Splits created successfully!")
    print()
    
    # Directory structure
    print("📁 Directory structure:")
    print(f"   train/")
    for stats in all_stats:
        print(f"      ├── {stats['person']}/: {stats['train']} images (will be augmented)")
    print(f"   val/")
    for stats in all_stats:
        print(f"      ├── {stats['person']}/: {stats['val']} images (NO augmentation)")
    print(f"   test/")
    for stats in all_stats:
        print(f"      ├── {stats['person']}/: {stats['test']} images (NO augmentation)")
    print()
    
    print("🎯 Next steps:")
    print("   1. Augment ONLY training data: python scripts/augment_training_only.py")
    print("   2. Train model: python train.py --data-dir data/splits_proper")
    print()


if __name__ == '__main__':
    main()

