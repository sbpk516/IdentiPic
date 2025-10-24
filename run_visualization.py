#!/usr/bin/env python3
"""
Quick script to visualize IdentiPic predictions with labeled boxes and analysis.

This script will:
1. Process all test photos
2. Create labeled visualizations with bounding boxes
3. Generate detailed analysis report
4. Provide insights and recommendations

Usage:
    python run_visualization.py
"""

import os
import sys
from pathlib import Path

def main():
    print("🎨 IdentiPic Prediction Visualization")
    print("=" * 50)
    
    # Check if test photos directory exists
    test_photos_dir = Path("data/test_photos")
    if not test_photos_dir.exists():
        print(f"❌ Test photos directory not found: {test_photos_dir}")
        print("   Please add your named test photos to this directory")
        return
    
    # Check for images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_files = [
        f for f in test_photos_dir.iterdir() 
        if f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"❌ No image files found in {test_photos_dir}")
        print("   Please add your named test photos to this directory")
        return
    
    print(f"📸 Found {len(image_files)} test photos")
    print()
    
    # Show examples of found files
    print("📋 Found photos:")
    for img in image_files[:5]:  # Show first 5
        print(f"   {img.name}")
    if len(image_files) > 5:
        print(f"   ... and {len(image_files) - 5} more")
    print()
    
    # Run the visualization
    print("🚀 Starting visualization and analysis...")
    os.system(f"python scripts/visualize_predictions.py --photos-dir {test_photos_dir}")
    
    print("\n🎯 Visualization complete!")
    print("📁 Check the 'analysis_output' directory for:")
    print("   • Labeled photos with bounding boxes")
    print("   • Consolidated analysis report")
    print("   • Detailed insights and recommendations")

if __name__ == '__main__':
    main()
