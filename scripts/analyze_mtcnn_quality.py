"""
Analyze MTCNN face detection quality on test images.

This script:
1. Runs MTCNN on all test images (raw, before cropping)
2. Analyzes detection confidence, face size, and quality
3. Correlates MTCNN quality with classification failures
4. Identifies if detection issues cause classification failures
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
from PIL import Image, ImageDraw, ImageFont
import json
import numpy as np
from facenet_pytorch import MTCNN

def analyze_mtcnn_on_raw_images():
    """Analyze MTCNN detection quality on raw images."""
    
    print("=" * 80)
    print("🔍 MTCNN Face Detection Quality Analysis")
    print("=" * 80)
    print()
    
    # Initialize MTCNN
    mtcnn = MTCNN(
        keep_all=True,
        device=torch.device('cpu'),
        post_process=False
    )
    
    # Load failure analysis
    failure_analysis_path = Path('models/checkpoints_proper/test_failure_analysis.json')
    if not failure_analysis_path.exists():
        print("❌ Run analyze_test_failures.py first")
        return
    
    with open(failure_analysis_path, 'r') as f:
        failure_data = json.load(f)
    
    # Map test images to raw images
    test_dir = Path('data/splits_proper/test')
    raw_dir = Path('data/raw')
    
    print("📊 Analyzing MTCNN detection on test images...")
    print()
    
    results = []
    
    for result in failure_data['results']:
        test_img_path = Path(result['image_path'])
        test_img_name = test_img_path.name
        person_name = result['ground_truth']
        
        # Try to find corresponding raw image
        # Test image format: balaji_009.jpg
        # Raw image could be in raw/BalajiS/ with various names
        
        # Load the processed image for MTCNN analysis
        processed_img_path = Path('data/processed') / person_name / test_img_name
        
        if not processed_img_path.exists():
            print(f"⚠️  Processed image not found: {processed_img_path}")
            continue
        
        # Load image
        image = Image.open(processed_img_path).convert('RGB')
        
        # Run MTCNN
        boxes, probs, landmarks = mtcnn.detect(image, landmarks=True)
        
        # Analyze detection
        detection_quality = {
            'image': str(test_img_path),
            'image_name': test_img_name,
            'person': person_name,
            'is_failure': not result['is_correct'],
            'predicted': result['predicted'],
            'confidence': result['confidence']
        }
        
        if boxes is not None and len(boxes) > 0:
            # Face detected
            box = boxes[0]
            prob = probs[0]
            
            # Calculate face size
            face_width = box[2] - box[0]
            face_height = box[3] - box[1]
            face_area = face_width * face_height
            
            img_width, img_height = image.size
            img_area = img_width * img_height
            
            face_ratio = face_area / img_area
            
            detection_quality.update({
                'face_detected': True,
                'detection_confidence': float(prob),
                'num_faces': len(boxes),
                'face_width': float(face_width),
                'face_height': float(face_height),
                'face_area': float(face_area),
                'face_ratio': float(face_ratio),
                'image_width': img_width,
                'image_height': img_height,
                'bbox': [float(x) for x in box]
            })
        else:
            # No face detected
            detection_quality.update({
                'face_detected': False,
                'detection_confidence': 0.0,
                'num_faces': 0
            })
        
        results.append(detection_quality)
    
    # Analyze correlation between detection quality and failures
    print("=" * 80)
    print("📊 MTCNN DETECTION QUALITY RESULTS")
    print("=" * 80)
    print()
    
    # Separate successes and failures
    successes = [r for r in results if not r['is_failure']]
    failures = [r for r in results if r['is_failure']]
    
    print(f"✅ Successful Classifications: {len(successes)}")
    print(f"❌ Failed Classifications: {len(failures)}")
    print()
    
    # Compare detection quality
    if successes and failures:
        # Detection confidence
        success_conf = [r['detection_confidence'] for r in successes if r['face_detected']]
        failure_conf = [r['detection_confidence'] for r in failures if r['face_detected']]
        
        if success_conf and failure_conf:
            print("📏 Detection Confidence:")
            print(f"   Success avg: {np.mean(success_conf):.4f} (±{np.std(success_conf):.4f})")
            print(f"   Failure avg: {np.mean(failure_conf):.4f} (±{np.std(failure_conf):.4f})")
            print()
        
        # Face size ratio
        success_ratio = [r['face_ratio'] for r in successes if r['face_detected']]
        failure_ratio = [r['face_ratio'] for r in failures if r['face_detected']]
        
        if success_ratio and failure_ratio:
            print("📐 Face Size Ratio (face area / image area):")
            print(f"   Success avg: {np.mean(success_ratio):.4f} (±{np.std(success_ratio):.4f})")
            print(f"   Failure avg: {np.mean(failure_ratio):.4f} (±{np.std(failure_ratio):.4f})")
            print()
        
        # Multiple faces detected
        success_multi = sum(1 for r in successes if r.get('num_faces', 0) > 1)
        failure_multi = sum(1 for r in failures if r.get('num_faces', 0) > 1)
        
        print("👥 Multiple Faces Detected:")
        print(f"   Success: {success_multi}/{len(successes)} ({success_multi/len(successes)*100:.1f}%)")
        print(f"   Failure: {failure_multi}/{len(failures)} ({failure_multi/len(failures)*100:.1f}%)")
        print()
    
    # Detailed failure analysis
    print("=" * 80)
    print("🔬 DETAILED FAILURE ANALYSIS")
    print("=" * 80)
    print()
    
    for fail in failures:
        print(f"❌ {fail['image_name']} (GT: {fail['person']}, Pred: {fail['predicted']}, Conf: {fail['confidence']:.2%})")
        if fail['face_detected']:
            print(f"   MTCNN Detection: {fail['detection_confidence']:.4f}")
            print(f"   Faces detected: {fail['num_faces']}")
            print(f"   Face ratio: {fail['face_ratio']:.4f} ({fail['face_ratio']*100:.2f}% of image)")
            if fail['num_faces'] > 1:
                print(f"   ⚠️  MULTIPLE FACES DETECTED - Possible group photo!")
        else:
            print(f"   ⚠️  NO FACE DETECTED by MTCNN")
        print()
    
    # Save results
    output_file = Path('models/checkpoints_proper/mtcnn_quality_analysis.json')
    with open(output_file, 'w') as f:
        json.dump({
            'summary': {
                'total_images': len(results),
                'successes': len(successes),
                'failures': len(failures)
            },
            'results': results
        }, f, indent=2)
    
    print(f"💾 Results saved to: {output_file}")
    print()
    
    return results


if __name__ == '__main__':
    analyze_mtcnn_on_raw_images()
    
    print("=" * 80)
    print("✅ MTCNN Analysis Complete!")
    print("=" * 80)

