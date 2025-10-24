"""
Debug script to visualize face detection and cropping in group photos.

This script helps understand why cropped faces are being misclassified by:
1. Showing detected face bounding boxes
2. Visualizing the cropped regions
3. Comparing crop quality (aspect ratio, size, padding)
4. Running classification with confidence scores

Usage:
    python scripts/debug_group_photo.py path/to/group_photo.jpg
"""

import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torch
from facenet_pytorch import MTCNN

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference import FaceIdentifier


def visualize_detection(image_path, output_dir='analysis_output/debug'):
    """
    Visualize face detection and cropping for debugging.
    
    Args:
        image_path: Path to image to analyze
        output_dir: Directory to save debug visualizations
    """
    print("=" * 70)
    print("🔍 Group Photo Debugging Tool")
    print("=" * 70)
    print()
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load image
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"❌ Image not found: {image_path}")
        return
    
    print(f"📸 Analyzing: {image_path.name}")
    image = Image.open(image_path).convert('RGB')
    print(f"   Image size: {image.width}x{image.height}")
    print()
    
    # Initialize detector
    print("🔧 Initializing face detector...")
    identifier = FaceIdentifier()
    
    # Detect faces
    print("👤 Detecting faces...")
    boxes, probs = identifier.detect_faces(image)
    
    if boxes is None or len(boxes) == 0:
        print("❌ No faces detected!")
        return
    
    print(f"✅ Found {len(boxes)} face(s)")
    print()
    
    # Analyze each face
    results = []
    for i, (box, prob) in enumerate(zip(boxes, probs), 1):
        x1, y1, x2, y2 = [int(coord) for coord in box]
        
        print(f"📊 Face {i} Analysis:")
        print(f"   Detection confidence: {prob*100:.1f}%")
        print(f"   Raw bounding box: ({x1}, {y1}, {x2}, {y2})")
        
        # Calculate face dimensions
        face_width = x2 - x1
        face_height = y2 - y1
        aspect_ratio = face_width / face_height
        print(f"   Face dimensions: {face_width}x{face_height}")
        print(f"   Aspect ratio: {aspect_ratio:.2f} (1.0 = square)")
        
        # Check edge proximity
        edge_left = x1
        edge_right = image.width - x2
        edge_top = y1
        edge_bottom = image.height - y2
        
        print(f"   Distance to edges:")
        print(f"     Left: {edge_left}px, Right: {edge_right}px")
        print(f"     Top: {edge_top}px, Bottom: {edge_bottom}px")
        
        # Check if at edge
        at_edge = min(edge_left, edge_right, edge_top, edge_bottom) < 20
        if at_edge:
            print(f"   ⚠️  EDGE FACE DETECTED! (< 20px from edge)")
        
        # Apply padding (same as inference)
        padding = 20
        x1_padded = max(0, x1 - padding)
        y1_padded = max(0, y1 - padding)
        x2_padded = min(image.width, x2 + padding)
        y2_padded = min(image.height, y2 + padding)
        
        # Calculate actual padding applied
        actual_pad_left = x1 - x1_padded
        actual_pad_right = x2_padded - x2
        actual_pad_top = y1 - y1_padded
        actual_pad_bottom = y2_padded - y2
        
        print(f"   Actual padding applied:")
        print(f"     Left: {actual_pad_left}px, Right: {actual_pad_right}px")
        print(f"     Top: {actual_pad_top}px, Bottom: {actual_pad_bottom}px")
        
        # Check padding asymmetry
        asymmetric = (
            abs(actual_pad_left - actual_pad_right) > 5 or
            abs(actual_pad_top - actual_pad_bottom) > 5
        )
        if asymmetric:
            print(f"   ⚠️  ASYMMETRIC PADDING! (may cause distortion)")
        
        # Crop face
        face_crop = image.crop((x1_padded, y1_padded, x2_padded, y2_padded))
        crop_width = x2_padded - x1_padded
        crop_height = y2_padded - y1_padded
        crop_aspect_ratio = crop_width / crop_height
        
        print(f"   Cropped region: {crop_width}x{crop_height}")
        print(f"   Crop aspect ratio: {crop_aspect_ratio:.2f}")
        
        if abs(crop_aspect_ratio - 1.0) > 0.2:
            print(f"   ⚠️  NON-SQUARE CROP! Will be distorted when resized to 224x224")
        
        # Classify the face
        classification = identifier.classify_face(face_crop, unknown_threshold=0.80, use_feature_quality=True)
        print(f"   Classification: {classification['class_name']}")
        print(f"   Confidence: {classification['confidence']*100:.1f}%")
        print(f"   Raw score (feature quality): {classification['raw_score']:.3f}")
        print(f"   Feature quality pass: {classification['is_quality_pass']}")
        
        if classification['confidence'] < 0.80:
            print(f"   ⚠️  LOW CONFIDENCE!")
        
        # Save cropped face for visual inspection
        face_filename = output_dir / f"face_{i}_crop.jpg"
        face_crop.save(face_filename, 'JPEG', quality=95)
        
        # Save resized version (what model actually sees)
        face_resized = face_crop.resize((224, 224), Image.Resampling.LANCZOS)
        resized_filename = output_dir / f"face_{i}_resized_224x224.jpg"
        face_resized.save(resized_filename, 'JPEG', quality=95)
        
        print(f"   💾 Saved crops to:")
        print(f"      {face_filename}")
        print(f"      {resized_filename}")
        print()
        
        results.append({
            'index': i,
            'box': (x1, y1, x2, y2),
            'box_padded': (x1_padded, y1_padded, x2_padded, y2_padded),
            'prob': prob,
            'at_edge': at_edge,
            'asymmetric_padding': asymmetric,
            'aspect_ratio': crop_aspect_ratio,
            'classification': classification
        })
    
    # Create visualization
    print("🎨 Creating visualization...")
    vis_image = image.copy()
    draw = ImageDraw.Draw(vis_image)
    
    # Try to load font
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except:
        font = ImageFont.load_default()
    
    # Draw each face
    for result in results:
        i = result['index']
        x1, y1, x2, y2 = result['box']
        x1_pad, y1_pad, x2_pad, y2_pad = result['box_padded']
        
        # Choose color based on issues
        if result['at_edge'] or result['asymmetric_padding']:
            color = '#FF0000'  # Red for problematic
        else:
            color = '#00FF00'  # Green for good
        
        # Draw original bounding box
        draw.rectangle([x1, y1, x2, y2], outline='#FFFF00', width=2)
        
        # Draw padded bounding box
        draw.rectangle([x1_pad, y1_pad, x2_pad, y2_pad], outline=color, width=4)
        
        # Label
        label = f"Face {i}: {result['classification']['class_name']}"
        draw.text((x1_pad, y1_pad - 30), label, fill=color, font=font)
    
    # Save visualization
    vis_filename = output_dir / f"{image_path.stem}_debug_visualization.jpg"
    vis_image.save(vis_filename, 'JPEG', quality=95)
    print(f"💾 Saved visualization: {vis_filename}")
    print()
    
    # Summary
    print("=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    
    edge_faces = sum(1 for r in results if r['at_edge'])
    asymmetric_faces = sum(1 for r in results if r['asymmetric_padding'])
    non_square_faces = sum(1 for r in results if abs(r['aspect_ratio'] - 1.0) > 0.2)
    low_conf_faces = sum(1 for r in results if r['classification']['confidence'] < 0.80)
    
    print(f"Total faces detected: {len(results)}")
    print(f"Faces at edges: {edge_faces} {'⚠️' if edge_faces > 0 else '✅'}")
    print(f"Asymmetric padding: {asymmetric_faces} {'⚠️' if asymmetric_faces > 0 else '✅'}")
    print(f"Non-square crops: {non_square_faces} {'⚠️' if non_square_faces > 0 else '✅'}")
    print(f"Low confidence predictions: {low_conf_faces} {'⚠️' if low_conf_faces > 0 else '✅'}")
    print()
    
    if edge_faces > 0 or asymmetric_faces > 0:
        print("⚠️  ISSUES DETECTED:")
        print("   Edge faces and asymmetric padding can cause misclassification!")
        print("   These faces look different from training data.")
        print()
    
    print("✅ Analysis complete!")
    print(f"📁 Check output directory: {output_dir}")
    print()
    print("💡 Next steps:")
    print("   1. Visually inspect the cropped faces")
    print("   2. Compare resized_224x224.jpg with training data")
    print("   3. If distorted, consider solutions:")
    print("      - Retrain with edge-case augmentation")
    print("      - Use square padding strategy")
    print("      - Increase unknown threshold for edge faces")


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: python scripts/debug_group_photo.py <image_path>")
        print()
        print("Example:")
        print("  python scripts/debug_group_photo.py test_group_photo.jpg")
        return
    
    image_path = sys.argv[1]
    visualize_detection(image_path)


if __name__ == '__main__':
    main()

