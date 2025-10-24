#!/usr/bin/env python3
"""
Analyze raw photos to identify problematic ones for deletion
"""

import os
from pathlib import Path
from PIL import Image
import numpy as np

def analyze_photo_quality(image_path):
    """Analyze a single photo for quality issues"""
    try:
        # Load image
        image = Image.open(image_path)
        width, height = image.size
        
        # Convert to numpy for analysis
        img_array = np.array(image)
        
        # Calculate basic quality metrics
        issues = []
        
        # 1. Size check
        if width < 300 or height < 300:
            issues.append(f"Small size: {width}x{height}")
        
        # 2. Brightness check (too dark or too bright)
        gray = np.mean(img_array, axis=2)
        brightness = np.mean(gray)
        if brightness < 50:
            issues.append(f"Too dark: brightness={brightness:.1f}")
        elif brightness > 200:
            issues.append(f"Too bright: brightness={brightness:.1f}")
        
        # 3. Contrast check (low contrast = blurry)
        contrast = np.std(gray)
        if contrast < 20:
            issues.append(f"Low contrast: {contrast:.1f} (blurry?)")
        
        # 4. File size check (very small files might be corrupted)
        file_size = image_path.stat().st_size
        if file_size < 100000:  # Less than 100KB
            issues.append(f"Very small file: {file_size/1024:.1f}KB")
        
        return {
            'size': f"{width}x{height}",
            'brightness': brightness,
            'contrast': contrast,
            'file_size_kb': file_size/1024,
            'issues': issues,
            'quality_score': len(issues)  # Lower is better
        }
        
    except Exception as e:
        return {
            'error': str(e),
            'quality_score': 999  # Very bad
        }

def analyze_person_raw_data(person_name):
    """Analyze all raw photos for a person"""
    raw_dir = Path(f"data/raw/{person_name}")
    
    if not raw_dir.exists():
        print(f"❌ No raw data found for {person_name}")
        return
    
    print(f"\n🔍 Analyzing {person_name}'s raw photos...")
    print("=" * 60)
    
    # Get all image files
    image_files = list(raw_dir.glob("*.jpg")) + list(raw_dir.glob("*.jpeg")) + list(raw_dir.glob("*.png"))
    
    print(f"📊 Total photos: {len(image_files)}")
    
    # Analyze each photo
    photo_analysis = []
    for img_file in sorted(image_files):
        analysis = analyze_photo_quality(img_file)
        analysis['filename'] = img_file.name
        photo_analysis.append(analysis)
    
    # Sort by quality score (worst first)
    photo_analysis.sort(key=lambda x: x.get('quality_score', 999))
    
    # Show worst photos (candidates for deletion)
    print(f"\n🚨 Photos with quality issues (candidates for deletion):")
    print("-" * 60)
    
    deletion_candidates = []
    for i, analysis in enumerate(photo_analysis[:10]):  # Show worst 10
        if 'error' in analysis:
            print(f"❌ {analysis['filename']}: ERROR - {analysis['error']}")
            deletion_candidates.append(analysis['filename'])
        elif analysis.get('quality_score', 0) > 0:
            print(f"⚠️  {analysis['filename']}: {', '.join(analysis['issues'])}")
            deletion_candidates.append(analysis['filename'])
        else:
            break
    
    # Show good photos
    good_photos = [p for p in photo_analysis if p.get('quality_score', 999) == 0]
    print(f"\n✅ Good quality photos: {len(good_photos)}")
    
    # Summary
    print(f"\n📈 Summary:")
    print(f"   Total photos: {len(photo_analysis)}")
    print(f"   Good quality: {len(good_photos)}")
    print(f"   With issues: {len(deletion_candidates)}")
    
    return deletion_candidates

def main():
    """Main analysis function"""
    print("🔍 Raw Photo Quality Analysis")
    print("=" * 50)
    
    # Analyze Sudha's photos
    sudha_candidates = analyze_person_raw_data("SudhaJ")
    
    if sudha_candidates:
        print(f"\n💡 Suggested deletions for Sudha:")
        for filename in sudha_candidates:
            print(f"   rm data/raw/SudhaJ/{filename}")
    
    print(f"\n⚠️  IMPORTANT:")
    print(f"   - Review each photo before deleting")
    print(f"   - Keep photos that are just 'different' but good quality")
    print(f"   - Only delete truly problematic photos (blurry, dark, corrupted)")

if __name__ == "__main__":
    main()
