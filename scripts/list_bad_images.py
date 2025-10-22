"""
List all bad quality images for manual review.

This script generates a detailed report of problematic images
without removing anything.

Usage:
    python scripts/list_bad_images.py
"""

from pathlib import Path
from PIL import Image
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm


def check_image_quality(image_path, mtcnn, min_size=20, min_confidence=0.85):
    """Check if image has a good quality face."""
    try:
        image = Image.open(image_path).convert('RGB')
        
        if image.width < 50 or image.height < 50:
            return False, "Image too small", 0.0
        
        boxes, probs = mtcnn.detect(image)
        
        if boxes is None or len(boxes) == 0:
            return False, "No face detected", 0.0
        
        max_prob = max(probs)
        if max_prob < min_confidence:
            return False, f"Low confidence", max_prob
        
        largest_box = boxes[0]
        face_width = largest_box[2] - largest_box[0]
        face_height = largest_box[3] - largest_box[1]
        
        if face_width < min_size or face_height < min_size:
            return False, f"Face too small", max_prob
        
        return True, "OK", max_prob
        
    except Exception as e:
        return False, f"Error", 0.0


def main():
    data_dir = Path('data/processed')
    
    print("=" * 80)
    print("📋 BAD IMAGES REPORT - For Manual Review")
    print("=" * 80)
    print()
    
    # Initialize MTCNN
    print("🔧 Initializing face detector...")
    mtcnn = MTCNN(keep_all=True, device='cpu')
    print("✅ Ready\n")
    
    person_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    
    all_bad_images = []
    
    for person_dir in person_dirs:
        person_name = person_dir.name
        print(f"📁 Scanning {person_name}...")
        
        image_files = sorted(list(person_dir.glob('*.jpg')))
        bad_images = []
        
        for img_file in tqdm(image_files, desc=f"   {person_name}", ncols=80):
            has_good_face, reason, confidence = check_image_quality(img_file, mtcnn)
            
            if not has_good_face:
                bad_images.append({
                    'person': person_name,
                    'filename': img_file.name,
                    'path': str(img_file),
                    'reason': reason,
                    'confidence': confidence
                })
        
        all_bad_images.extend(bad_images)
        print()
    
    # Print detailed report
    print("=" * 80)
    print(f"📊 FOUND {len(all_bad_images)} BAD IMAGES")
    print("=" * 80)
    print()
    
    if all_bad_images:
        # Group by person
        by_person = {}
        for img in all_bad_images:
            person = img['person']
            if person not in by_person:
                by_person[person] = []
            by_person[person].append(img)
        
        # Print by person
        for person in sorted(by_person.keys()):
            images = by_person[person]
            print(f"\n{'='*80}")
            print(f"👤 {person}: {len(images)} bad image(s)")
            print(f"{'='*80}")
            
            for i, img in enumerate(images, 1):
                conf_str = f" ({img['confidence']:.2f})" if img['confidence'] > 0 else ""
                print(f"{i:2d}. {img['filename']:<30} → {img['reason']}{conf_str}")
                print(f"    Path: {img['path']}")
        
        # Summary by reason
        print(f"\n{'='*80}")
        print("📊 SUMMARY BY ISSUE TYPE")
        print(f"{'='*80}")
        
        reasons = {}
        for img in all_bad_images:
            reason = img['reason']
            if reason not in reasons:
                reasons[reason] = []
            reasons[reason].append(img)
        
        for reason, imgs in sorted(reasons.items(), key=lambda x: -len(x[1])):
            print(f"\n{reason}: {len(imgs)} images")
            for img in imgs[:5]:  # Show first 5
                print(f"   - {img['person']}/{img['filename']}")
            if len(imgs) > 5:
                print(f"   ... and {len(imgs) - 5} more")
        
        # Instructions
        print(f"\n{'='*80}")
        print("💡 NEXT STEPS")
        print(f"{'='*80}")
        print("""
1. REVIEW IMAGES MANUALLY:
   Open each file path above and visually inspect the image
   
2. DECIDE FOR EACH IMAGE:
   • Keep: If face is visible despite low confidence
   • Delete: If truly bad quality/no face
   
3. MANUAL DELETION:
   Delete unwanted images using Finder or:
   rm "data/processed/PersonName/filename.jpg"
   
4. OR AUTO-CLEAN:
   Run: python scripts/clean_data.py
   (This will remove all images listed above)

5. AFTER CLEANING:
   Re-run augmentation and retraining:
   python scripts/augment_data.py
   python scripts/create_splits.py  
   python train.py --epochs 20 --batch-size 16
""")
    else:
        print("✅ No bad images found! All images are good quality.")
    
    print()


if __name__ == '__main__':
    main()

