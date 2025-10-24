#!/usr/bin/env python3
"""
Quick script to test IdentiPic on named photos with systematic evaluation.

This script will:
1. Test your model on photos with systematic naming (R=RaghavB, S=SudhaJ, B=BalajiS, U=Unknown)
2. Compare expected vs predicted results
3. Generate detailed accuracy analysis
4. Provide insights on model performance

Usage:
    python run_named_photo_test.py
"""

import os
import sys
from pathlib import Path

def main():
    print("🧪 IdentiPic Named Photo Testing")
    print("=" * 50)
    
    # Check if test photos directory exists
    test_photos_dir = Path("data/test_photos")
    if not test_photos_dir.exists():
        print(f"📁 Creating {test_photos_dir} directory...")
        test_photos_dir.mkdir(parents=True)
        print(f"✅ Please add your named test photos to: {test_photos_dir}")
        print()
        print("📋 Naming Convention:")
        print("   R = RaghavB")
        print("   S = SudhaJ") 
        print("   B = BalajiS")
        print("   U = Unknown")
        print()
        print("📝 Examples:")
        print("   RSB_001.jpg = Raghav, Sudha, Balaji (left to right)")
        print("   RUS_002.jpg = Raghav, Unknown, Sudha")
        print("   BUB_003.jpg = Balaji, Unknown, Balaji")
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
        print()
        print("📋 Naming Convention:")
        print("   R = RaghavB, S = SudhaJ, B = BalajiS, U = Unknown")
        print("   Example: RSB_001.jpg = Raghav, Sudha, Balaji")
        return
    
    print(f"📸 Found {len(image_files)} named test photos")
    print()
    
    # Show examples of found files
    print("📋 Found photos:")
    for img in image_files[:5]:  # Show first 5
        print(f"   {img.name}")
    if len(image_files) > 5:
        print(f"   ... and {len(image_files) - 5} more")
    print()
    
    # Run the analysis
    print("🚀 Starting systematic testing...")
    os.system(f"python scripts/test_named_photos.py --photos-dir {test_photos_dir}")
    
    print("\n🎯 Testing complete!")
    print("📁 Check the 'analysis_output' directory for detailed results")
    print("📊 Results include:")
    print("   • Detailed accuracy metrics")
    print("   • Person-specific performance")
    print("   • Error analysis")
    print("   • Recommendations for improvement")

if __name__ == '__main__':
    main()
