#!/usr/bin/env python3
"""
Analyze training data quality for each family member
"""

import os
import sys
from pathlib import Path
import torch
from PIL import Image
import numpy as np
from facenet_pytorch import MTCNN
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.mobilenet_classifier import MobileNetV2Classifier

def analyze_person_data(person_name, data_dir):
    """Analyze training data quality for a person"""
    person_dir = data_dir / person_name
    if not person_dir.exists():
        print(f"❌ No data found for {person_name}")
        return
    
    # Get all image files
    image_files = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.jpeg")) + list(person_dir.glob("*.png"))
    
    print(f"\n📊 Analyzing {person_name} training data:")
    print(f"   Total images: {len(image_files)}")
    
    if len(image_files) == 0:
        print(f"   ❌ No training images found!")
        return
    
    # Load model for feature analysis
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    model = MobileNetV2Classifier(num_classes=3)
    model.load_model()
    model.to(device)
    model.eval()
    
    # Initialize MTCNN for face detection
    mtcnn = MTCNN(keep_all=True, device=device)
    
    # Analyze each image
    valid_faces = 0
    face_sizes = []
    face_qualities = []
    
    for img_file in image_files[:10]:  # Analyze first 10 images
        try:
            # Load image
            image = Image.open(img_file).convert('RGB')
            
            # Detect faces
            boxes, probs = mtcnn.detect(image)
            
            if boxes is not None and len(boxes) > 0:
                # Get the largest face
                face_areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in boxes]
                largest_face_idx = np.argmax(face_areas)
                box = boxes[largest_face_idx]
                prob = probs[largest_face_idx]
                
                if prob > 0.9:  # High confidence face
                    valid_faces += 1
                    
                    # Calculate face size
                    face_width = box[2] - box[0]
                    face_height = box[3] - box[1]
                    face_size = min(face_width, face_height)
                    face_sizes.append(face_size)
                    
                    # Crop and resize face
                    x1, y1, x2, y2 = box
                    face = image.crop((x1, y1, x2, y2))
                    face_resized = face.resize((224, 224), Image.Resampling.LANCZOS)
                    
                    # Get feature quality
                    with torch.no_grad():
                        features = model.get_features(face_resized)
                        raw_score = torch.norm(features).item()
                        face_qualities.append(raw_score)
                    
                    print(f"   📸 {img_file.name}: face_size={face_size:.1f}px, quality={raw_score:.3f}")
            
        except Exception as e:
            print(f"   ❌ Error processing {img_file.name}: {e}")
    
    # Summary statistics
    if face_sizes:
        avg_size = np.mean(face_sizes)
        min_size = np.min(face_sizes)
        max_size = np.max(face_sizes)
        
        print(f"\n   📈 Face Size Analysis:")
        print(f"      Average: {avg_size:.1f}px")
        print(f"      Range: {min_size:.1f}px - {max_size:.1f}px")
        
        if avg_size < 100:
            print(f"      ⚠️  WARNING: Small face sizes may cause poor recognition")
    
    if face_qualities:
        avg_quality = np.mean(face_qualities)
        min_quality = np.min(face_qualities)
        max_quality = np.max(face_qualities)
        
        print(f"\n   📈 Feature Quality Analysis:")
        print(f"      Average raw score: {avg_quality:.3f}")
        print(f"      Range: {min_quality:.3f} - {max_quality:.3f}")
        print(f"      Current threshold: 2.3")
        
        if avg_quality < 2.0:
            print(f"      ⚠️  WARNING: Low feature quality - may need better training photos")
        elif avg_quality < 2.3:
            print(f"      ⚠️  CAUTION: Feature quality near threshold - some photos may be marked as Unknown")

def main():
    """Main analysis function"""
    print("🔍 Training Data Quality Analysis")
    print("=" * 50)
    
    data_dir = Path("data/processed")
    
    # Analyze each family member
    for person in ["BalajiS", "RaghavB", "SudhaJ"]:
        analyze_person_data(person, data_dir)
    
    print(f"\n💡 Recommendations:")
    print(f"   1. Ensure training photos have clear, well-lit faces")
    print(f"   2. Face size should be at least 100px")
    print(f"   3. Include diverse angles, expressions, and lighting")
    print(f"   4. Remove blurry or low-quality photos")
    print(f"   5. Consider lowering RAW_SCORE_THRESHOLD if family members are marked as Unknown")

if __name__ == "__main__":
    main()
