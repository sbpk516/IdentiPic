"""
Augment ONLY training data (PROPER METHOD - NO DATA LEAKAGE).

This script:
1. Takes training split from data/splits_proper/train/
2. Augments only training images
3. Saves augmented training data
4. Val/Test remain unchanged (no augmentation)

Usage:
    python scripts/augment_training_only.py
"""

import os
from pathlib import Path
from PIL import Image, ImageEnhance
import random
from tqdm import tqdm


# Configuration
SPLITS_DIR = Path('data/splits_proper')
TRAIN_DIR = SPLITS_DIR / 'train'
TARGET_IMAGES_PER_PERSON = 150  # Target number of training images per person after augmentation
SEED = 42

# Augmentation settings
ROTATION_RANGE = (-15, 15)  # degrees
BRIGHTNESS_RANGE = (0.8, 1.2)  # multiplier
CROP_RANGE = (0.9, 1.0)  # keep 90-100% of image


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)


def horizontal_flip(image):
    """Flip image horizontally."""
    return image.transpose(Image.FLIP_LEFT_RIGHT)


def rotate_image(image, angle):
    """Rotate image by angle (degrees)."""
    return image.rotate(angle, resample=Image.BICUBIC, expand=False)


def adjust_brightness(image, factor):
    """Adjust image brightness."""
    enhancer = ImageEnhance.Brightness(image)
    return enhancer.enhance(factor)


def random_crop(image, crop_factor):
    """Randomly crop image."""
    width, height = image.size
    new_width = int(width * crop_factor)
    new_height = int(height * crop_factor)
    
    left = random.randint(0, width - new_width)
    top = random.randint(0, height - new_height)
    right = left + new_width
    bottom = top + new_height
    
    return image.crop((left, top, right, bottom)).resize((width, height), Image.BICUBIC)


def augment_image(image):
    """Apply random augmentation to image."""
    # Random horizontal flip (50% chance)
    if random.random() > 0.5:
        image = horizontal_flip(image)
    
    # Random rotation
    angle = random.uniform(*ROTATION_RANGE)
    image = rotate_image(image, angle)
    
    # Random brightness
    brightness = random.uniform(*BRIGHTNESS_RANGE)
    image = adjust_brightness(image, brightness)
    
    # Random crop
    crop_factor = random.uniform(*CROP_RANGE)
    image = random_crop(image, crop_factor)
    
    return image


def augment_person_training_data(person_train_dir, person_name):
    """
    Augment training data for one person.
    
    Args:
        person_train_dir: Path to person's training images
        person_name: Name of person
    """
    # Get all original training images
    image_files = sorted([
        f for f in person_train_dir.iterdir()
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
    ])
    
    num_original = len(image_files)
    
    if num_original == 0:
        return
    
    print(f"\n📁 Processing: {person_name}")
    print(f"   Original training images: {num_original}")
    
    # First, ensure directory has original images
    # (they're already there from split, so we just track them)
    
    # Calculate how many augmented images we need
    num_to_augment = max(0, TARGET_IMAGES_PER_PERSON - num_original)
    
    if num_to_augment == 0:
        print(f"   ✅ Already at target: {num_original} images")
        return
    
    print(f"   🎨 Generating {num_to_augment} augmented images")
    
    # Generate augmented images
    for i in tqdm(range(num_to_augment), desc=f"   Augmenting", ncols=80):
        # Pick a random original image to augment
        source_image_path = random.choice(image_files)
        source_image = Image.open(source_image_path).convert('RGB')
        
        # Apply augmentation
        augmented_image = augment_image(source_image)
        
        # Save with new filename (append _aug_N)
        base_name = source_image_path.stem
        new_filename = f"{base_name}_aug_{i:04d}.jpg"
        output_path = person_train_dir / new_filename
        
        augmented_image.save(output_path, 'JPEG', quality=95)
    
    # Count final images
    final_count = len(list(person_train_dir.glob('*.jpg')))
    print(f"   ✅ Total: {final_count} images ({num_original} original + {num_to_augment} augmented)")


def main():
    set_seed(SEED)
    
    print("=" * 70)
    print("🎨 IdentiPic Training Data Augmentation (PROPER METHOD)")
    print("=" * 70)
    print()
    print("📋 Configuration:")
    print(f"   Input: {TRAIN_DIR}")
    print(f"   Target per person: {TARGET_IMAGES_PER_PERSON} images")
    print(f"   Random seed: {SEED}")
    print()
    print("✅ Val/Test data will NOT be augmented (proper ML practice)")
    print()
    
    if not TRAIN_DIR.exists():
        print(f"❌ Training directory not found: {TRAIN_DIR}")
        print(f"   Run: python scripts/create_splits_proper.py first")
        return
    
    # Get all person directories in training set
    person_dirs = sorted([d for d in TRAIN_DIR.iterdir() if d.is_dir()])
    
    if len(person_dirs) == 0:
        print(f"❌ No person directories found in {TRAIN_DIR}")
        return
    
    # Augment each person's training data
    for person_dir in person_dirs:
        augment_person_training_data(person_dir, person_dir.name)
    
    # Summary
    print()
    print("=" * 70)
    print("📊 AUGMENTATION SUMMARY")
    print("=" * 70)
    
    total_original = 0
    total_final = 0
    
    for person_dir in person_dirs:
        person_name = person_dir.name
        images = list(person_dir.glob('*.jpg'))
        original_images = [f for f in images if '_aug_' not in f.name]
        augmented_images = [f for f in images if '_aug_' in f.name]
        
        total_original += len(original_images)
        total_final += len(images)
        
        print(f"\n   {person_name}/: {len(images)} images")
        print(f"      Original: {len(original_images)}")
        print(f"      Augmented: {len(augmented_images)}")
    
    print()
    print(f"   Total original training images: {total_original}")
    print(f"   Total augmented images: {total_final - total_original}")
    print(f"   Total training images: {total_final}")
    print()
    
    # Val/Test info
    val_dir = SPLITS_DIR / 'val'
    test_dir = SPLITS_DIR / 'test'
    
    val_count = sum(1 for _ in val_dir.rglob('*.jpg'))
    test_count = sum(1 for _ in test_dir.rglob('*.jpg'))
    
    print("📊 Complete Dataset:")
    print(f"   Training: {total_final} images (augmented)")
    print(f"   Validation: {val_count} images (original only)")
    print(f"   Test: {test_count} images (original only)")
    print(f"   Total: {total_final + val_count + test_count} images")
    print()
    
    print("=" * 70)
    print("✅ Augmentation complete!")
    print()
    print("🎯 Next steps:")
    print("   1. Train model: python train.py --data-dir data/splits_proper")
    print()


if __name__ == '__main__':
    main()

