"""
Create train/validation/test splits for IdentiPic dataset.

This script:
1. Splits augmented data into train/val/test sets
2. Maintains class balance across splits
3. Creates organized directory structure
4. Generates metadata files

Split ratios:
- Train: 70%
- Validation: 15%
- Test: 15%

Usage:
    python scripts/create_splits.py
"""

import os
import shutil
from pathlib import Path
import random
import json
from tqdm import tqdm


# Configuration
AUGMENTED_DATA_DIR = Path('data/augmented')
SPLITS_DIR = Path('data/splits')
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
    Create train/val/test splits for one person.
    
    Args:
        person_dir: Path to person's augmented images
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
    
    total_count = len(image_files)
    
    if total_count == 0:
        print(f"   ⚠️  No images found for {person_name}")
        return None
    
    # Shuffle images
    random.shuffle(image_files)
    
    # Calculate split sizes
    train_size = int(total_count * TRAIN_RATIO)
    val_size = int(total_count * VAL_RATIO)
    # Test gets the remainder to ensure we use all images
    test_size = total_count - train_size - val_size
    
    # Split images
    train_files = image_files[:train_size]
    val_files = image_files[train_size:train_size + val_size]
    test_files = image_files[train_size + val_size:]
    
    # Create directories
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    for split_name, files in splits.items():
        split_dir = output_dir / split_name / person_name
        split_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy files
        for img_file in files:
            dest_file = split_dir / img_file.name
            if not dest_file.exists():
                shutil.copy2(img_file, dest_file)
    
    return {
        'person': person_name,
        'total': total_count,
        'train': len(train_files),
        'val': len(val_files),
        'test': len(test_files)
    }


def create_class_mapping(splits_dir):
    """
    Create class-to-index mapping file.
    
    Args:
        splits_dir: Path to splits directory
        
    Returns:
        dict: Class mapping
    """
    train_dir = splits_dir / 'train'
    
    # Get all person directories (classes)
    person_dirs = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    
    # Create mapping
    class_to_idx = {name: idx for idx, name in enumerate(person_dirs)}
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    
    mapping = {
        'class_to_idx': class_to_idx,
        'idx_to_class': idx_to_class,
        'num_classes': len(class_to_idx)
    }
    
    return mapping


def save_metadata(splits_dir, stats_list, class_mapping):
    """
    Save dataset metadata to JSON file.
    
    Args:
        splits_dir: Path to splits directory
        stats_list: List of split statistics per person
        class_mapping: Class-to-index mapping
    """
    metadata = {
        'class_mapping': class_mapping,
        'split_ratios': {
            'train': TRAIN_RATIO,
            'val': VAL_RATIO,
            'test': TEST_RATIO
        },
        'statistics': {
            'per_person': stats_list,
            'totals': {
                'train': sum(s['train'] for s in stats_list),
                'val': sum(s['val'] for s in stats_list),
                'test': sum(s['test'] for s in stats_list),
                'total': sum(s['total'] for s in stats_list)
            }
        },
        'random_seed': SEED
    }
    
    # Save to JSON
    metadata_file = splits_dir / 'metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n💾 Metadata saved to: {metadata_file}")
    
    return metadata


def main():
    """Main split creation pipeline."""
    print("=" * 70)
    print("📂 IdentiPic Train/Val/Test Splits")
    print("=" * 70)
    print()
    print("📋 Configuration:")
    print(f"   Input: {AUGMENTED_DATA_DIR}")
    print(f"   Output: {SPLITS_DIR}")
    print(f"   Train: {TRAIN_RATIO*100:.0f}% | Val: {VAL_RATIO*100:.0f}% | Test: {TEST_RATIO*100:.0f}%")
    print(f"   Random seed: {SEED}")
    print()
    
    # Set random seed
    set_seed(SEED)
    
    # Check input directory exists
    if not AUGMENTED_DATA_DIR.exists():
        print(f"❌ Error: {AUGMENTED_DATA_DIR} not found!")
        print("   Run augmentation first: python scripts/augment_data.py")
        return
    
    # Create output directory
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get person directories
    person_dirs = sorted([d for d in AUGMENTED_DATA_DIR.iterdir() if d.is_dir()])
    
    if not person_dirs:
        print(f"❌ No person directories found in {AUGMENTED_DATA_DIR}")
        return
    
    # Process each person
    print("🔄 Creating splits...")
    print()
    
    stats_list = []
    
    for person_dir in tqdm(person_dirs, desc="Processing", ncols=80):
        person_name = person_dir.name
        stats = create_splits_for_person(person_dir, SPLITS_DIR, person_name)
        
        if stats:
            stats_list.append(stats)
    
    # Create class mapping
    class_mapping = create_class_mapping(SPLITS_DIR)
    
    # Save metadata
    metadata = save_metadata(SPLITS_DIR, stats_list, class_mapping)
    
    # Summary
    print()
    print("=" * 70)
    print("📊 SPLIT SUMMARY")
    print("=" * 70)
    print()
    
    # Per-person breakdown
    print("📋 Per-Person Breakdown:")
    print(f"   {'Person':<12} {'Total':>8} {'Train':>8} {'Val':>8} {'Test':>8}")
    print("   " + "-" * 50)
    
    for stats in stats_list:
        print(f"   {stats['person']:<12} "
              f"{stats['total']:>8} "
              f"{stats['train']:>8} "
              f"{stats['val']:>8} "
              f"{stats['test']:>8}")
    
    print("   " + "-" * 50)
    
    # Totals
    totals = metadata['statistics']['totals']
    print(f"   {'TOTAL':<12} "
          f"{totals['total']:>8} "
          f"{totals['train']:>8} "
          f"{totals['val']:>8} "
          f"{totals['test']:>8}")
    
    print()
    
    # Percentages
    train_pct = (totals['train'] / totals['total']) * 100
    val_pct = (totals['val'] / totals['total']) * 100
    test_pct = (totals['test'] / totals['total']) * 100
    
    print("📊 Actual Split Percentages:")
    print(f"   Train: {train_pct:.1f}% | Val: {val_pct:.1f}% | Test: {test_pct:.1f}%")
    print()
    
    # Class mapping
    print("🏷️  Class Mapping:")
    for name, idx in sorted(class_mapping['class_to_idx'].items(), key=lambda x: x[1]):
        print(f"   {idx}: {name}")
    
    print()
    print("=" * 70)
    print("✅ Splits created successfully!")
    print()
    
    # Directory structure
    print("📁 Directory structure:")
    for split in ['train', 'val', 'test']:
        split_dir = SPLITS_DIR / split
        total_images = sum(len(list(d.glob('*.jpg'))) for d in split_dir.iterdir() if d.is_dir())
        print(f"   {split}/")
        for person_dir in sorted(split_dir.iterdir()):
            if person_dir.is_dir():
                count = len(list(person_dir.glob('*.jpg')))
                print(f"      ├── {person_dir.name}/: {count} images")
    
    print()
    print("🎯 Next steps:")
    print("   1. Verify splits: ls data/splits/*/")
    print("   2. Create PyTorch DataLoaders")
    print("   3. Start model training!")
    print()


if __name__ == '__main__':
    main()


