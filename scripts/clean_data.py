"""
Clean dataset by removing images without proper faces.

This script:
1. Scans processed images
2. Detects faces in each image
3. Removes images without faces or with low-quality faces
4. Reports statistics

Usage:
    python scripts/clean_data.py --dry-run  # Preview what will be removed
    python scripts/clean_data.py            # Actually remove bad images
"""

import argparse
from pathlib import Path
from PIL import Image
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm
import shutil


def check_image_quality(image_path, mtcnn, min_size=20, min_confidence=0.85):
    """
    Check if image has a good quality face.
    
    Args:
        image_path: Path to image
        mtcnn: MTCNN detector
        min_size: Minimum face size in pixels
        min_confidence: Minimum detection confidence
        
    Returns:
        tuple: (has_good_face: bool, reason: str)
    """
    try:
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Check if image is too small
        if image.width < 50 or image.height < 50:
            return False, "Image too small"
        
        # Detect faces
        boxes, probs = mtcnn.detect(image)
        
        if boxes is None or len(boxes) == 0:
            return False, "No face detected"
        
        # Check confidence
        max_prob = max(probs)
        if max_prob < min_confidence:
            return False, f"Low confidence ({max_prob:.2f})"
        
        # Check face size
        largest_box = boxes[0]
        face_width = largest_box[2] - largest_box[0]
        face_height = largest_box[3] - largest_box[1]
        
        if face_width < min_size or face_height < min_size:
            return False, f"Face too small ({face_width:.0f}x{face_height:.0f})"
        
        return True, "OK"
        
    except Exception as e:
        return False, f"Error: {str(e)}"


def clean_processed_data(data_dir='data/processed', dry_run=True, min_confidence=0.85):
    """
    Clean processed data directory.
    
    Args:
        data_dir: Directory containing processed images
        dry_run: If True, only report what would be removed
        min_confidence: Minimum face detection confidence
    """
    data_dir = Path(data_dir)
    
    print("=" * 70)
    print("🧹 Cleaning Processed Data")
    print("=" * 70)
    print(f"   Directory: {data_dir}")
    print(f"   Mode: {'DRY RUN (preview only)' if dry_run else 'REMOVE FILES'}")
    print(f"   Min confidence: {min_confidence}")
    print()
    
    # Initialize MTCNN
    print("🔧 Initializing face detector...")
    mtcnn = MTCNN(keep_all=True, device='cpu')
    print("✅ Ready\n")
    
    # Get all person directories
    person_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    total_images = 0
    total_bad = 0
    bad_by_person = {}
    
    for person_dir in person_dirs:
        person_name = person_dir.name
        print(f"📁 Checking {person_name}...")
        
        # Get all images
        image_files = sorted(list(person_dir.glob('*.jpg')))
        total_images += len(image_files)
        
        bad_images = []
        
        for img_file in tqdm(image_files, desc=f"   {person_name}", ncols=80):
            has_good_face, reason = check_image_quality(img_file, mtcnn, min_confidence=min_confidence)
            
            if not has_good_face:
                bad_images.append((img_file, reason))
        
        bad_by_person[person_name] = bad_images
        total_bad += len(bad_images)
        
        if bad_images:
            print(f"   ⚠️  Found {len(bad_images)} bad image(s)")
            for img, reason in bad_images[:3]:  # Show first 3
                print(f"      - {img.name}: {reason}")
            if len(bad_images) > 3:
                print(f"      ... and {len(bad_images) - 3} more")
        else:
            print(f"   ✅ All images OK")
        print()
    
    # Summary
    print("=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    print(f"   Total images scanned: {total_images}")
    print(f"   Bad images found: {total_bad}")
    print(f"   Good images: {total_images - total_bad}")
    print()
    
    if total_bad > 0:
        print("📋 Breakdown by person:")
        for person, bad_images in bad_by_person.items():
            if bad_images:
                print(f"   {person}: {len(bad_images)} bad image(s)")
        print()
        
        # Remove files if not dry run
        if not dry_run:
            print("🗑️  Removing bad images...")
            for person, bad_images in bad_by_person.items():
                for img_file, reason in bad_images:
                    img_file.unlink()
                    print(f"   ❌ Removed: {img_file.name} ({reason})")
            print()
            print(f"✅ Removed {total_bad} bad images")
            print(f"✅ Remaining: {total_images - total_bad} good images")
        else:
            print("ℹ️  DRY RUN: No files were removed")
            print(f"   Run without --dry-run to actually remove {total_bad} files")
    else:
        print("✅ All images are good quality! No cleaning needed.")
    
    print()


def clean_raw_failed_images(raw_dir='data/raw', processed_dir='data/processed'):
    """
    Remove raw images that failed preprocessing.
    
    Args:
        raw_dir: Directory containing raw images
        processed_dir: Directory containing processed images
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    
    print("=" * 70)
    print("🧹 Cleaning Raw Data (Failed Images)")
    print("=" * 70)
    print()
    
    # Get all person directories
    person_dirs = [d for d in raw_dir.iterdir() if d.is_dir()]
    
    total_removed = 0
    
    for person_dir in person_dirs:
        person_name = person_dir.name
        processed_person_dir = processed_dir / person_name
        
        if not processed_person_dir.exists():
            print(f"⚠️  Skipping {person_name}: No processed directory")
            continue
        
        # Get raw and processed image names
        raw_images = {f.stem for f in person_dir.glob('*.jpg')}
        processed_images = {f.stem for f in processed_person_dir.glob('*.jpg')}
        
        # Find failed images (in raw but not in processed)
        failed_images = raw_images - processed_images
        
        if failed_images:
            print(f"📁 {person_name}:")
            print(f"   Raw images: {len(raw_images)}")
            print(f"   Processed images: {len(processed_images)}")
            print(f"   Failed images: {len(failed_images)}")
            print(f"   Examples: {list(failed_images)[:3]}")
            total_removed += len(failed_images)
        else:
            print(f"✅ {person_name}: All raw images were processed successfully")
        print()
    
    print("=" * 70)
    print(f"📊 Total failed images to clean: {total_removed}")
    print("=" * 70)
    print()
    
    if total_removed > 0:
        print("ℹ️  Note: Failed images are already excluded from processed data.")
        print("   You can manually review data/raw/ if you want to remove them.")
    

def main():
    parser = argparse.ArgumentParser(description='Clean dataset by removing bad quality images')
    parser.add_argument('--dry-run', action='store_true', help='Preview what will be removed without actually removing')
    parser.add_argument('--processed-dir', default='data/processed', help='Path to processed data directory')
    parser.add_argument('--raw-dir', default='data/raw', help='Path to raw data directory')
    parser.add_argument('--min-confidence', type=float, default=0.85, help='Minimum face detection confidence (0-1)')
    parser.add_argument('--clean-raw', action='store_true', help='Also check raw data for failed images')
    
    args = parser.parse_args()
    
    # Clean processed data
    clean_processed_data(
        data_dir=args.processed_dir,
        dry_run=args.dry_run,
        min_confidence=args.min_confidence
    )
    
    # Optionally check raw data
    if args.clean_raw:
        print()
        clean_raw_failed_images(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir
        )


if __name__ == '__main__':
    main()

