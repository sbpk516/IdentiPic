"""
Preprocess raw photos for IdentiPic training.

This script:
1. Detects faces using MTCNN
2. Crops to face region (with padding)
3. Resizes to 224x224
4. Saves to data/processed/

Usage:
    python scripts/preprocess_data.py
"""

import os
from pathlib import Path
from PIL import Image
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm


# Configuration
RAW_DATA_DIR = Path('data/raw')
PROCESSED_DATA_DIR = Path('data/processed')
TARGET_SIZE = (224, 224)
FACE_PADDING = 20  # pixels to add around detected face


def setup_mtcnn():
    """Initialize MTCNN face detector."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Initializing MTCNN on device: {device}")
    
    # keep_all=True to detect multiple faces, we'll select largest
    mtcnn = MTCNN(
        keep_all=True,
        device=device,
        post_process=False  # We'll do our own processing
    )
    
    return mtcnn


def detect_and_crop_face(image, mtcnn, padding=FACE_PADDING):
    """
    Detect largest face and crop to face region.
    
    Args:
        image: PIL Image
        mtcnn: MTCNN detector instance
        padding: pixels to add around face
        
    Returns:
        PIL Image of cropped face, or None if no face detected
    """
    # Detect faces
    boxes, probs = mtcnn.detect(image)
    
    if boxes is None or len(boxes) == 0:
        return None
    
    # Select largest face (by area)
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in boxes]
    largest_idx = areas.index(max(areas))
    box = boxes[largest_idx]
    prob = probs[largest_idx]
    
    # Low confidence detection
    if prob < 0.9:
        print(f"      ⚠️  Low confidence: {prob:.2f}")
    
    # Extract box coordinates
    x1, y1, x2, y2 = [int(b) for b in box]
    
    # Add padding
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(image.width, x2 + padding)
    y2 = min(image.height, y2 + padding)
    
    # Crop to face
    face = image.crop((x1, y1, x2, y2))
    
    return face


def process_person_directory(person_dir, mtcnn, output_dir):
    """
    Process all images for one person.
    
    Args:
        person_dir: Path to person's raw images
        mtcnn: MTCNN detector
        output_dir: Path to save processed images
        
    Returns:
        tuple: (successful, failed, skipped) counts
    """
    person_name = person_dir.name
    output_person_dir = output_dir / person_name
    output_person_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_files = sorted([
        f for f in person_dir.iterdir() 
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
    ])
    
    if not image_files:
        print(f"   ⚠️  No images found in {person_dir}")
        return 0, 0, 0
    
    print(f"\n📁 Processing: {person_name} ({len(image_files)} images)")
    
    successful = 0
    failed = 0
    skipped = 0
    
    # Process each image with progress bar
    for idx, img_file in enumerate(tqdm(image_files, desc=f"   {person_name}", ncols=80), 1):
        # Create standardized filename: personname_001.jpg, personname_002.jpg, etc.
        standardized_name = f"{person_name.lower()}_{idx:03d}.jpg"
        output_file = output_person_dir / standardized_name
        
        # Skip if already processed
        if output_file.exists():
            skipped += 1
            continue
        
        try:
            # Load image
            image = Image.open(img_file).convert('RGB')
            
            # Detect and crop face
            face = detect_and_crop_face(image, mtcnn)
            
            if face is None:
                print(f"      ❌ No face detected: {img_file.name}")
                failed += 1
                continue
            
            # Resize to target size
            face_resized = face.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            
            # Save processed image
            face_resized.save(output_file, 'JPEG', quality=95)
            successful += 1
            
        except Exception as e:
            print(f"      ❌ Error processing {img_file.name}: {e}")
            failed += 1
    
    return successful, failed, skipped


def main():
    """Main preprocessing pipeline."""
    print("=" * 70)
    print("🎨 IdentiPic Data Preprocessing")
    print("=" * 70)
    print()
    print("📋 Configuration:")
    print(f"   Raw data: {RAW_DATA_DIR}")
    print(f"   Output: {PROCESSED_DATA_DIR}")
    print(f"   Target size: {TARGET_SIZE}")
    print(f"   Face padding: {FACE_PADDING}px")
    print()
    
    # Check raw data directory exists
    if not RAW_DATA_DIR.exists():
        print(f"❌ Error: {RAW_DATA_DIR} not found!")
        return
    
    # Create output directory
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Initialize MTCNN
    mtcnn = setup_mtcnn()
    print()
    
    # Get person directories
    person_dirs = [d for d in RAW_DATA_DIR.iterdir() if d.is_dir()]
    
    if not person_dirs:
        print(f"❌ No person directories found in {RAW_DATA_DIR}")
        return
    
    # Process each person
    total_successful = 0
    total_failed = 0
    total_skipped = 0
    
    for person_dir in person_dirs:
        successful, failed, skipped = process_person_directory(
            person_dir, mtcnn, PROCESSED_DATA_DIR
        )
        total_successful += successful
        total_failed += failed
        total_skipped += skipped
    
    # Summary
    print()
    print("=" * 70)
    print("📊 PREPROCESSING SUMMARY")
    print("=" * 70)
    print(f"   ✅ Successfully processed: {total_successful} images")
    if total_skipped > 0:
        print(f"   ⏭️  Skipped (already exist): {total_skipped} images")
    if total_failed > 0:
        print(f"   ❌ Failed (no face/error): {total_failed} images")
    print()
    
    total_attempted = total_successful + total_failed
    if total_attempted > 0:
        success_rate = (total_successful / total_attempted) * 100
        print(f"   Success rate: {success_rate:.1f}%")
    print()
    
    if total_failed > 0:
        print("💡 Tips for failed images:")
        print("   - Check if face is clearly visible")
        print("   - Ensure good lighting")
        print("   - Face should be at least 20x20 pixels")
        print("   - Remove extremely blurry images")
        print()
    
    # Next steps
    if total_successful > 0:
        print("✅ Preprocessing complete!")
        print()
        print("🎯 Next steps:")
        print("   1. Check processed images: ls data/processed/*/")
        print("   2. Run augmentation: python scripts/augment_data.py")
        print("   3. Create splits: python scripts/create_splits.py")
        print()
    
    # Show directory contents
    print("📁 Processed data structure:")
    for person_dir in sorted(PROCESSED_DATA_DIR.iterdir()):
        if person_dir.is_dir():
            count = len(list(person_dir.glob('*.jpg')))
            print(f"   {person_dir.name}/: {count} images")


if __name__ == '__main__':
    main()


