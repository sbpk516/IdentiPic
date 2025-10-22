"""
Rename photos in data/raw/ directories to consistent format.

Renames:
- data/raw/BalajiS/*.* → balaji_001.jpg, balaji_002.jpg, ...
- data/raw/SudhaJ/*.* → sudha_001.jpg, sudha_002.jpg, ...
- data/raw/RaghavB/*.* → raghav_001.jpg, raghav_002.jpg, ...

Usage:
    # Dry run (preview changes without renaming)
    python scripts/rename_photos.py --dry-run
    
    # Actually rename files
    python scripts/rename_photos.py
"""

import os
from pathlib import Path
import argparse
from PIL import Image


# Mapping of directory names to prefix
PERSON_MAPPING = {
    'BalajiS': 'balaji',
    'SudhaJ': 'sudha',
    'RaghavB': 'raghav'
}

# Supported image extensions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}


def get_image_files(directory):
    """Get all image files in directory, sorted by name."""
    path = Path(directory)
    if not path.exists():
        return []
    
    # Get all files with image extensions (case-insensitive)
    image_files = []
    for file in path.iterdir():
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:
            image_files.append(file)
    
    # Sort by modification time (oldest first) to preserve chronological order
    image_files.sort(key=lambda x: x.stat().st_mtime)
    
    return image_files


def verify_image(file_path):
    """Verify that file is a valid image."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception as e:
        print(f"⚠️  Warning: {file_path.name} is not a valid image: {e}")
        return False


def rename_photos(dry_run=True):
    """
    Rename all photos in data/raw/ subdirectories.
    
    Args:
        dry_run (bool): If True, only show what would be renamed without actually renaming
    """
    base_dir = Path('data/raw')
    
    if not base_dir.exists():
        print(f"❌ Error: {base_dir} directory not found!")
        print("   Make sure you're running this from the project root directory.")
        return
    
    total_renamed = 0
    total_skipped = 0
    
    print("=" * 70)
    if dry_run:
        print("🔍 DRY RUN MODE - No files will be renamed")
    else:
        print("✏️  RENAMING FILES")
    print("=" * 70)
    print()
    
    # Process each person's directory
    for dir_name, prefix in PERSON_MAPPING.items():
        person_dir = base_dir / dir_name
        
        if not person_dir.exists():
            print(f"⚠️  Skipping {dir_name} - directory doesn't exist yet")
            print(f"   Create it with: mkdir -p {person_dir}")
            print()
            continue
        
        # Get all image files
        image_files = get_image_files(person_dir)
        
        if not image_files:
            print(f"⚠️  Skipping {dir_name} - no image files found")
            print()
            continue
        
        print(f"📁 Processing: {dir_name}/ → {prefix}_xxx.jpg")
        print(f"   Found {len(image_files)} image files")
        print()
        
        renamed_count = 0
        skipped_count = 0
        
        # Rename each file
        for idx, old_path in enumerate(image_files, start=1):
            # Skip if already in correct format
            expected_name = f"{prefix}_{idx:03d}.jpg"
            if old_path.name == expected_name:
                print(f"   ✓ Already renamed: {expected_name}")
                skipped_count += 1
                continue
            
            # Verify it's a valid image
            if not verify_image(old_path):
                skipped_count += 1
                continue
            
            # New filename
            new_name = f"{prefix}_{idx:03d}.jpg"
            new_path = person_dir / new_name
            
            # Check for conflicts
            if new_path.exists() and new_path != old_path:
                print(f"   ⚠️  Conflict: {new_name} already exists!")
                skipped_count += 1
                continue
            
            # Show the change
            print(f"   {old_path.name:30s} → {new_name}")
            
            # Actually rename if not dry run
            if not dry_run:
                try:
                    old_path.rename(new_path)
                    renamed_count += 1
                except Exception as e:
                    print(f"   ❌ Error renaming {old_path.name}: {e}")
                    skipped_count += 1
            else:
                renamed_count += 1
        
        print()
        if dry_run:
            print(f"   Would rename: {renamed_count} files")
        else:
            print(f"   ✅ Renamed: {renamed_count} files")
        
        if skipped_count > 0:
            print(f"   ⚠️  Skipped: {skipped_count} files")
        print()
        
        total_renamed += renamed_count
        total_skipped += skipped_count
    
    # Summary
    print("=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    if dry_run:
        print(f"   Would rename: {total_renamed} files")
    else:
        print(f"   ✅ Successfully renamed: {total_renamed} files")
    
    if total_skipped > 0:
        print(f"   ⚠️  Skipped: {total_skipped} files")
    print()
    
    if dry_run:
        print("💡 To actually rename files, run:")
        print("   python scripts/rename_photos.py")
        print()
        print("⚠️  RECOMMENDATION: Back up your photos first!")
        print("   cp -r data/raw data/raw_backup")
    else:
        print("✅ All files renamed successfully!")


def main():
    parser = argparse.ArgumentParser(
        description='Rename photos in data/raw/ to consistent format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Preview what will be renamed (safe)
  python scripts/rename_photos.py --dry-run
  
  # Actually rename files
  python scripts/rename_photos.py
  
  # Recommendation: Back up first!
  cp -r data/raw data/raw_backup
  python scripts/rename_photos.py
        """
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be renamed without actually renaming'
    )
    
    args = parser.parse_args()
    
    rename_photos(dry_run=args.dry_run)


if __name__ == '__main__':
    main()


