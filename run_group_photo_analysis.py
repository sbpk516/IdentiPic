#!/usr/bin/env python3
"""
Quick script to analyze group photos with your IdentiPic model.

This script will:
1. Test your model on group photos
2. Generate detailed results
3. Create a prompt for LLM analysis
4. Provide insights on model performance

Usage:
    python run_group_photo_analysis.py
"""

import os
import sys
from pathlib import Path

def main():
    print("🧪 IdentiPic Group Photo Analysis")
    print("=" * 50)
    
    # Check if group photos directory exists
    group_photos_dir = Path("group_photos")
    if not group_photos_dir.exists():
        print(f"📁 Creating {group_photos_dir} directory...")
        group_photos_dir.mkdir()
        print(f"✅ Please add your group photos to: {group_photos_dir}")
        print("   Supported formats: .jpg, .jpeg, .png, .bmp, .tiff")
        return
    
    # Check for images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_files = [
        f for f in group_photos_dir.iterdir() 
        if f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"❌ No image files found in {group_photos_dir}")
        print("   Please add your group photos to this directory")
        return
    
    print(f"📸 Found {len(image_files)} group photos to analyze")
    print()
    
    # Run the analysis
    print("🚀 Starting analysis...")
    os.system(f"python scripts/test_group_photos.py --photos-dir {group_photos_dir}")
    
    print("\n🎯 Analysis complete!")
    print("📁 Check the 'analysis_output' directory for results")
    print("🤖 Use the generated prompt file with an LLM for detailed insights")

if __name__ == '__main__':
    main()
