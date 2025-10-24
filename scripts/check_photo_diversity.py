#!/usr/bin/env python3
"""
Check photo diversity to identify redundant or similar photos
"""

import os
from pathlib import Path
from PIL import Image
import numpy as np
from collections import defaultdict

def analyze_photo_diversity(person_name):
    """Analyze photo diversity for a person"""
    raw_dir = Path(f"data/raw/{person_name}")
    
    if not raw_dir.exists():
        print(f"❌ No raw data found for {person_name}")
        return
    
    print(f"\n🔍 Analyzing {person_name}'s photo diversity...")
    print("=" * 60)
    
    # Get all image files
    image_files = list(raw_dir.glob("*.jpg")) + list(raw_dir.glob("*.jpeg")) + list(raw_dir.glob("*.png"))
    
    print(f"📊 Total photos: {len(image_files)}")
    
    # Group photos by characteristics
    photo_groups = defaultdict(list)
    
    for img_file in sorted(image_files):
        try:
            # Load image
            image = Image.open(img_file)
            width, height = image.size
            
            # Basic characteristics
            aspect_ratio = width / height
            file_size = img_file.stat().st_size / 1024  # KB
            
            # Categorize by size
            if width < 500:
                size_category = "small"
            elif width < 1000:
                size_category = "medium"
            else:
                size_category = "large"
            
            # Categorize by aspect ratio
            if aspect_ratio > 1.3:
                aspect_category = "landscape"
            elif aspect_ratio < 0.8:
                aspect_category = "portrait"
            else:
                aspect_category = "square"
            
            # Categorize by file size
            if file_size < 200:
                size_file_category = "small_file"
            elif file_size < 1000:
                size_file_category = "medium_file"
            else:
                size_file_category = "large_file"
            
            # Create a group key
            group_key = f"{size_category}_{aspect_category}_{size_file_category}"
            
            photo_groups[group_key].append({
                'filename': img_file.name,
                'size': f"{width}x{height}",
                'file_size_kb': file_size,
                'aspect_ratio': aspect_ratio
            })
            
        except Exception as e:
            print(f"❌ Error processing {img_file.name}: {e}")
    
    # Show groups
    print(f"\n📸 Photo groups (similar characteristics):")
    print("-" * 60)
    
    deletion_suggestions = []
    
    for group_key, photos in photo_groups.items():
        print(f"\n🔹 Group: {group_key} ({len(photos)} photos)")
        
        if len(photos) > 3:  # More than 3 similar photos
            print(f"   ⚠️  WARNING: Too many similar photos in this group!")
            print(f"   Consider keeping only the best 2-3 from this group:")
            
            # Sort by file size (larger usually means better quality)
            photos.sort(key=lambda x: x['file_size_kb'], reverse=True)
            
            for i, photo in enumerate(photos):
                if i < 2:  # Keep first 2 (largest files)
                    print(f"   ✅ KEEP: {photo['filename']} ({photo['file_size_kb']:.1f}KB)")
                else:  # Suggest deletion for the rest
                    print(f"   🗑️  DELETE: {photo['filename']} ({photo['file_size_kb']:.1f}KB)")
                    deletion_suggestions.append(photo['filename'])
        else:
            print(f"   ✅ Good diversity in this group")
            for photo in photos:
                print(f"      {photo['filename']} ({photo['file_size_kb']:.1f}KB)")
    
    # Summary
    total_groups = len(photo_groups)
    redundant_groups = len([g for g in photo_groups.values() if len(g) > 3])
    
    print(f"\n📈 Diversity Summary:")
    print(f"   Total groups: {total_groups}")
    print(f"   Groups with too many similar photos: {redundant_groups}")
    print(f"   Suggested deletions: {len(deletion_suggestions)}")
    
    if deletion_suggestions:
        print(f"\n💡 Suggested deletions:")
        for filename in deletion_suggestions:
            print(f"   rm data/raw/{person_name}/{filename}")
    
    return deletion_suggestions

def main():
    """Main analysis function"""
    print("🔍 Photo Diversity Analysis")
    print("=" * 50)
    
    # Analyze Raghav's photos
    raghav_suggestions = analyze_photo_diversity("RaghavB")
    
    print(f"\n💡 Next Steps:")
    print(f"   1. Review the suggested deletions above")
    print(f"   2. Delete redundant photos to improve diversity")
    print(f"   3. Add new photos with different angles/lighting/expressions")
    print(f"   4. Then recreate augmented data")

if __name__ == "__main__":
    main()
