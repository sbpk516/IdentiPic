"""
Data augmentation for IdentiPic training dataset.

This script:
1. Applies various transformations to processed images
2. Generates augmented copies to increase dataset size
3. Saves augmented images to data/augmented/

Augmentation techniques:
- Horizontal flip
- Slight rotations (-15° to +15°)
- Brightness adjustments
- Slight crops/zooms

Usage:
    python scripts/augment_data.py
"""

import os
from pathlib import Path
from PIL import Image, ImageEnhance
import random
from tqdm import tqdm


# Configuration
PROCESSED_DATA_DIR = Path('data/processed')
AUGMENTED_DATA_DIR = Path('data/augmented')
TARGET_IMAGES_PER_PERSON = 150  # Target number of images per person after augmentation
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


def random_crop_zoom(image, crop_factor):
    """Randomly crop and zoom back to original size."""
    width, height = image.size
    
    # Calculate crop size
    crop_width = int(width * crop_factor)
    crop_height = int(height * crop_factor)
    
    # Random crop position
    left = random.randint(0, width - crop_width)
    top = random.randint(0, height - crop_height)
    right = left + crop_width
    bottom = top + crop_height
    
    # Crop and resize back
    cropped = image.crop((left, top, right, bottom))
    return cropped.resize((width, height), Image.LANCZOS)


def augment_image(image, augmentation_type):
    """
    Apply augmentation to image.
    
    Args:
        image: PIL Image
        augmentation_type: str, one of ['flip', 'rotate', 'brightness', 'crop', 'combo']
        
    Returns:
        PIL Image
    """
    if augmentation_type == 'flip':
        return horizontal_flip(image)
    
    elif augmentation_type == 'rotate':
        angle = random.uniform(*ROTATION_RANGE)
        return rotate_image(image, angle)
    
    elif augmentation_type == 'brightness':
        factor = random.uniform(*BRIGHTNESS_RANGE)
        return adjust_brightness(image, factor)
    
    elif augmentation_type == 'crop':
        factor = random.uniform(*CROP_RANGE)
        return random_crop_zoom(image, factor)
    
    elif augmentation_type == 'combo':
        # Apply multiple augmentations
        img = image
        
        # Randomly apply flip (50% chance)
        if random.random() > 0.5:
            img = horizontal_flip(img)
        
        # Random rotation
        angle = random.uniform(*ROTATION_RANGE)
        img = rotate_image(img, angle)
        
        # Random brightness
        factor = random.uniform(*BRIGHTNESS_RANGE)
        img = adjust_brightness(img, factor)
        
        return img
    
    else:
        return image


def augment_person_directory(person_dir, output_dir, target_count):
    """
    Augment images for one person.
    
    Args:
        person_dir: Path to person's processed images
        output_dir: Path to save augmented images
        target_count: Target total number of images (original + augmented)
        
    Returns:
        tuple: (original_count, augmented_count, total_count)
    """
    person_name = person_dir.name
    output_person_dir = output_dir / person_name
    output_person_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all processed images
    image_files = sorted([
        f for f in person_dir.iterdir() 
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
    ])
    
    original_count = len(image_files)
    
    if original_count == 0:
        print(f"   ⚠️  No images found for {person_name}")
        return 0, 0, 0
    
    print(f"\n📁 Processing: {person_name}")
    print(f"   Original images: {original_count}")
    
    # Copy original images first
    for img_file in tqdm(image_files, desc=f"   Copying originals", ncols=80):
        output_file = output_person_dir / img_file.name
        if not output_file.exists():
            image = Image.open(img_file)
            image.save(output_file, 'JPEG', quality=95)
    
    # Calculate how many augmented images we need
    augmented_needed = max(0, target_count - original_count)
    
    if augmented_needed == 0:
        print(f"   ✅ Already have {original_count} images (target: {target_count})")
        return original_count, 0, original_count
    
    print(f"   🎨 Generating {augmented_needed} augmented images")
    
    # Augmentation strategies
    augmentation_types = ['flip', 'rotate', 'brightness', 'crop', 'combo']
    
    augmented_count = 0
    
    # Generate augmented images
    with tqdm(total=augmented_needed, desc=f"   Augmenting", ncols=80) as pbar:
        while augmented_count < augmented_needed:
            # Randomly select an original image
            source_img_file = random.choice(image_files)
            
            # Load image
            image = Image.open(source_img_file).convert('RGB')
            
            # Randomly select augmentation type
            aug_type = random.choice(augmentation_types)
            
            # Apply augmentation
            augmented = augment_image(image, aug_type)
            
            # Generate unique filename
            base_name = source_img_file.stem
            aug_filename = f"{base_name}_aug_{augmented_count:03d}.jpg"
            output_file = output_person_dir / aug_filename
            
            # Save
            augmented.save(output_file, 'JPEG', quality=95)
            
            augmented_count += 1
            pbar.update(1)
    
    total_count = original_count + augmented_count
    print(f"   ✅ Total: {total_count} images ({original_count} original + {augmented_count} augmented)")
    
    return original_count, augmented_count, total_count


def main():
    """Main augmentation pipeline."""
    print("=" * 70)
    print("🎨 IdentiPic Data Augmentation")
    print("=" * 70)
    print()
    print("📋 Configuration:")
    print(f"   Input: {PROCESSED_DATA_DIR}")
    print(f"   Output: {AUGMENTED_DATA_DIR}")
    print(f"   Target per person: {TARGET_IMAGES_PER_PERSON} images")
    print(f"   Random seed: {SEED}")
    print()
    
    # Set random seed
    set_seed(SEED)
    
    # Check input directory exists
    if not PROCESSED_DATA_DIR.exists():
        print(f"❌ Error: {PROCESSED_DATA_DIR} not found!")
        print("   Run preprocessing first: python scripts/preprocess_data.py")
        return
    
    # Create output directory
    AUGMENTED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get person directories
    person_dirs = sorted([d for d in PROCESSED_DATA_DIR.iterdir() if d.is_dir()])
    
    if not person_dirs:
        print(f"❌ No person directories found in {PROCESSED_DATA_DIR}")
        return
    
    # Process each person
    total_original = 0
    total_augmented = 0
    total_final = 0
    
    for person_dir in person_dirs:
        orig, aug, final = augment_person_directory(
            person_dir, AUGMENTED_DATA_DIR, TARGET_IMAGES_PER_PERSON
        )
        total_original += orig
        total_augmented += aug
        total_final += final
    
    # Summary
    print()
    print("=" * 70)
    print("📊 AUGMENTATION SUMMARY")
    print("=" * 70)
    print(f"   Original images: {total_original}")
    print(f"   Augmented images: {total_augmented}")
    print(f"   Total images: {total_final}")
    print()
    
    if total_augmented > 0:
        increase_pct = (total_augmented / total_original) * 100
        print(f"   Dataset increased by: {increase_pct:.1f}%")
        print()
    
    # Next steps
    print("✅ Augmentation complete!")
    print()
    print("🎯 Next steps:")
    print("   1. Check augmented images: ls data/augmented/*/")
    print("   2. Create train/val/test splits: python scripts/create_splits.py")
    print()
    
    # Show directory contents
    print("📁 Augmented data structure:")
    for person_dir in sorted(AUGMENTED_DATA_DIR.iterdir()):
        if person_dir.is_dir():
            count = len(list(person_dir.glob('*.jpg')))
            print(f"   {person_dir.name}/: {count} images")


if __name__ == '__main__':
    main()


