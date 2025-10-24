"""
Standardize naming convention in processed data.

Converts:
- balajis_001.jpg → balaji_001.jpg
- raghavb_001.jpg → raghav_001.jpg  
- sudhaj_001.jpg → sudha_001.jpg

Usage:
    python scripts/standardize_naming.py
"""

import os
from pathlib import Path
import shutil


# Mapping of current names to standardized names
NAME_MAPPING = {
    'BalajiS': 'BalajiS',  # Keep directory name same
    'RaghavB': 'RaghavB',  # Keep directory name same
    'SudhaJ': 'SudhaJ'     # Keep directory name same
}

# File prefix mapping
FILE_PREFIX_MAPPING = {
    'balajis': 'balaji',
    'raghavb': 'raghav', 
    'sudhaj': 'sudha'
}


def standardize_processed_data():
    """Standardize naming in processed data directory."""
    processed_dir = Path('data/processed')
    
    if not processed_dir.exists():
        print(f"❌ Error: {processed_dir} not found!")
        return
    
    print("=" * 70)
    print("🔄 STANDARDIZING NAMING CONVENTION")
    print("=" * 70)
    print()
    
    total_renamed = 0
    
    # Process each person directory
    for person_dir in processed_dir.iterdir():
        if not person_dir.is_dir():
            continue
            
        person_name = person_dir.name
        print(f"📁 Processing: {person_name}/")
        
        # Get all image files
        image_files = list(person_dir.glob('*.jpg'))
        
        if not image_files:
            print(f"   ⚠️  No images found")
            continue
            
        renamed_count = 0
        
        for img_file in image_files:
            old_name = img_file.name
            
            # Extract prefix and number
            parts = old_name.split('_')
            if len(parts) != 2:
                print(f"   ⚠️  Skipping {old_name} - unexpected format")
                continue
                
            prefix, number_part = parts
            number = number_part.replace('.jpg', '')
            
            # Map to standardized prefix
            if prefix in FILE_PREFIX_MAPPING:
                new_prefix = FILE_PREFIX_MAPPING[prefix]
                new_name = f"{new_prefix}_{number}.jpg"
                
                if new_name != old_name:
                    old_path = img_file
                    new_path = person_dir / new_name
                    
                    # Check for conflicts
                    if new_path.exists():
                        print(f"   ⚠️  Conflict: {new_name} already exists!")
                        continue
                    
                    # Rename the file
                    try:
                        old_path.rename(new_path)
                        print(f"   {old_name:25s} → {new_name}")
                        renamed_count += 1
                    except Exception as e:
                        print(f"   ❌ Error renaming {old_name}: {e}")
                else:
                    print(f"   ✓ Already standardized: {old_name}")
            else:
                print(f"   ⚠️  Unknown prefix: {prefix}")
        
        print(f"   ✅ Renamed: {renamed_count} files")
        print()
        total_renamed += renamed_count
    
    print("=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    print(f"   ✅ Total files renamed: {total_renamed}")
    print()
    
    if total_renamed > 0:
        print("✅ Naming standardization complete!")
        print()
        print("🎯 Next steps:")
        print("   1. Run augmentation: python scripts/augment_data.py")
        print("   2. Create new splits: python scripts/create_splits_proper.py")
    else:
        print("ℹ️  No files needed renaming - already standardized!")


if __name__ == '__main__':
    standardize_processed_data()
