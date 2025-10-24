"""
Visualize IdentiPic predictions with labeled boxes and detailed analysis.

This script:
1. Loads the trained model
2. Processes each test photo
3. Draws bounding boxes with predictions
4. Generates detailed analysis and insights
5. Creates a comprehensive report

Usage:
    python scripts/visualize_predictions.py --photos-dir data/test_photos
"""

import os
import json
import argparse
from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from facenet_pytorch import MTCNN
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime
import pandas as pd

# Import your model components
import sys
sys.path.append('.')
from models.mobilenet_classifier import create_model


class PredictionVisualizer:
    def __init__(self, model_path, device='auto'):
        """Initialize the prediction visualizer."""
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        print(f"🖥️  Using device: {self.device}")
        
        # Load model
        self.model = create_model(num_classes=3, pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load class names
        self.class_names = ['BalajiS', 'RaghavB', 'SudhaJ']
        print(f"✅ Loaded {len(self.class_names)} classes: {self.class_names}")
        
        # Initialize MTCNN for face detection
        self.mtcnn = MTCNN(
            keep_all=True,
            device=self.device,
            post_process=False
        )
        print("✅ MTCNN face detector initialized")
        
        # Results storage
        self.results = []
        
    def parse_filename(self, filename):
        """Parse filename to extract expected identities."""
        name = Path(filename).stem
        parts = name.split('_')
        if len(parts) != 2:
            return None, f"Invalid filename format: {filename}"
        
        code, number = parts
        identity_map = {
            'R': 'RaghavB',
            'S': 'SudhaJ', 
            'B': 'BalajiS',
            'U': 'Unknown'
        }
        
        expected_identities = []
        for char in code:
            if char in identity_map:
                expected_identities.append(identity_map[char])
            else:
                return None, f"Unknown character '{char}' in filename: {filename}"
        
        return expected_identities, None
    
    def detect_faces_ordered(self, image_path):
        """Detect faces and return them in left-to-right order only."""
        image = Image.open(image_path).convert('RGB')
        boxes, probs = self.mtcnn.detect(image)
        
        if boxes is None or len(boxes) == 0:
            return [], [], image
        
        # Filter by confidence
        valid_indices = probs > 0.9
        valid_boxes = boxes[valid_indices]
        valid_probs = probs[valid_indices]
        
        if len(valid_boxes) == 0:
            return [], [], image
        
        # Sort by LEFT-TO-RIGHT only (x-coordinate)
        centers_x = []
        for box in valid_boxes:
            x1, y1, x2, y2 = box
            center_x = (x1 + x2) / 2
            centers_x.append(center_x)
        
        sorted_indices = sorted(range(len(valid_boxes)), 
                              key=lambda i: centers_x[i])
        
        ordered_boxes = valid_boxes[sorted_indices]
        ordered_probs = valid_probs[sorted_indices]
        
        return ordered_boxes, ordered_probs, image
    
    def identify_face(self, image, box):
        """Identify a single face in the given bounding box."""
        x1, y1, x2, y2 = [int(b) for b in box]
        padding = 20
        
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image.width, x2 + padding)
        y2 = min(image.height, y2 + padding)
        
        face = image.crop((x1, y1, x2, y2))
        face = face.resize((224, 224), Image.Resampling.LANCZOS)
        
        # Convert to tensor
        face_tensor = torch.from_numpy(np.array(face)).permute(2, 0, 1).float() / 255.0
        face_tensor = face_tensor.unsqueeze(0).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(face_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
        return {
            'predicted_class': self.class_names[predicted.item()],
            'confidence': confidence.item(),
            'all_probabilities': probabilities.cpu().numpy()[0]
        }
    
    def create_visualization(self, image, boxes, identifications, expected_identities, output_path):
        """Create a visualization with labeled bounding boxes."""
        # Create a copy of the image for drawing
        vis_image = image.copy()
        draw = ImageDraw.Draw(vis_image)
        
        # Try to load a font, fallback to default if not available
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        # Colors for different people
        colors = {
            'RaghavB': (0, 255, 0),    # Green
            'SudhaJ': (255, 0, 0),     # Red
            'BalajiS': (0, 0, 255),    # Blue
            'Unknown': (128, 128, 128) # Gray
        }
        
        # Draw bounding boxes and labels
        for i, (box, ident) in enumerate(zip(boxes, identifications)):
            x1, y1, x2, y2 = [int(b) for b in box]
            
            # Get expected and predicted
            expected = expected_identities[i] if i < len(expected_identities) else 'Unknown'
            predicted = ident['predicted']
            confidence = ident['confidence']
            
            # Choose color based on prediction
            color = colors.get(predicted, (128, 128, 128))
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # Create label text
            status = "✅" if predicted == expected else "❌"
            label = f"Face {i+1}: {predicted} {status}\nConf: {confidence:.3f}\nExpected: {expected}"
            
            # Draw label background
            text_bbox = draw.textbbox((x1, y1-60), label, font=font)
            draw.rectangle(text_bbox, fill=(255, 255, 255, 200), outline=color)
            
            # Draw label text
            draw.text((x1, y1-60), label, fill=color, font=font)
        
        # Save the visualization
        vis_image.save(output_path, quality=95)
        return vis_image
    
    def analyze_photo(self, image_path, output_dir):
        """Analyze a single photo and create visualization."""
        filename = Path(image_path).name
        print(f"\n📸 Analyzing: {filename}")
        
        # Parse expected identities
        expected_identities, error = self.parse_filename(filename)
        if error:
            print(f"   ❌ {error}")
            return None
        
        print(f"   📋 Expected: {expected_identities}")
        
        # Detect faces
        boxes, probs, image = self.detect_faces_ordered(image_path)
        
        if len(boxes) == 0:
            print("   ❌ No faces detected")
            return {
                'filename': filename,
                'expected_identities': expected_identities,
                'faces_detected': 0,
                'faces_expected': len(expected_identities),
                'test_passed': False,
                'error': 'No faces detected'
            }
        
        print(f"   👥 Detected {len(boxes)} faces (expected {len(expected_identities)})")
        
        # Check face count
        if len(boxes) != len(expected_identities):
            print(f"   ❌ Face count mismatch: detected {len(boxes)}, expected {len(expected_identities)}")
            return {
                'filename': filename,
                'expected_identities': expected_identities,
                'faces_detected': len(boxes),
                'faces_expected': len(expected_identities),
                'test_passed': False,
                'error': f'Face count mismatch: {len(boxes)} vs {len(expected_identities)}'
            }
        
        # Identify each face
        identifications = []
        correct_predictions = 0
        
        for i, (box, prob) in enumerate(zip(boxes, probs)):
            result = self.identify_face(image, box)
            predicted = result['predicted_class']
            expected = expected_identities[i]
            
            is_correct = (predicted == expected)
            if is_correct:
                correct_predictions += 1
            
            identifications.append({
                'face_id': i + 1,
                'expected': expected,
                'predicted': predicted,
                'confidence': result['confidence'],
                'correct': is_correct,
                'all_scores': {
                    name: score for name, score in zip(self.class_names, result['all_probabilities'])
                }
            })
            
            status = "✅" if is_correct else "❌"
            print(f"   Face {i+1}: {expected} → {predicted} {status} (conf: {result['confidence']:.3f})")
        
        test_passed = (correct_predictions == len(expected_identities))
        print(f"   {'✅ PASSED' if test_passed else '❌ FAILED'}: {correct_predictions}/{len(expected_identities)} correct")
        
        # Create visualization
        vis_output_path = output_dir / f"visualization_{filename}"
        self.create_visualization(image, boxes, identifications, expected_identities, vis_output_path)
        print(f"   🖼️  Visualization saved: {vis_output_path}")
        
        return {
            'filename': filename,
            'expected_identities': expected_identities,
            'faces_detected': len(boxes),
            'faces_expected': len(expected_identities),
            'identifications': identifications,
            'correct_predictions': correct_predictions,
            'total_predictions': len(expected_identities),
            'test_passed': test_passed,
            'accuracy': correct_predictions / len(expected_identities) if len(expected_identities) > 0 else 0,
            'visualization_path': str(vis_output_path)
        }
    
    def generate_consolidated_report(self, results, output_dir):
        """Generate a consolidated text report with analysis and insights."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = output_dir / f"consolidated_analysis_{timestamp}.txt"
        
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("🎯 IDENTIPIC MODEL PREDICTION ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Photos Analyzed: {len(results)}\n\n")
            
            # Overall statistics
            total_photos = len(results)
            passed_tests = sum(1 for r in results if r['test_passed'])
            total_faces_expected = sum(r['faces_expected'] for r in results)
            total_faces_detected = sum(r['faces_detected'] for r in results)
            total_correct = sum(r['correct_predictions'] for r in results)
            
            f.write("📊 OVERALL PERFORMANCE SUMMARY\n")
            f.write("-" * 40 + "\n")
            f.write(f"Test Success Rate: {passed_tests}/{total_photos} ({passed_tests/total_photos*100:.1f}%)\n")
            f.write(f"Face Detection Rate: {total_faces_detected}/{total_faces_expected} ({total_faces_detected/total_faces_expected*100:.1f}%)\n")
            f.write(f"Identification Accuracy: {total_correct}/{total_faces_expected} ({total_correct/total_faces_expected*100:.1f}%)\n\n")
            
            # Person-specific analysis
            person_stats = {'RaghavB': {'correct': 0, 'total': 0}, 
                           'SudhaJ': {'correct': 0, 'total': 0}, 
                           'BalajiS': {'correct': 0, 'total': 0}}
            
            for result in results:
                if 'identifications' in result:
                    for ident in result['identifications']:
                        expected = ident['expected']
                        if expected in person_stats:
                            person_stats[expected]['total'] += 1
                            if ident['correct']:
                                person_stats[expected]['correct'] += 1
            
            f.write("👤 PERSON-SPECIFIC PERFORMANCE\n")
            f.write("-" * 40 + "\n")
            for person, stats in person_stats.items():
                if stats['total'] > 0:
                    accuracy = stats['correct'] / stats['total'] * 100
                    f.write(f"{person}: {stats['correct']}/{stats['total']} ({accuracy:.1f}%)\n")
            f.write("\n")
            
            # Detailed results for each photo
            f.write("📸 DETAILED RESULTS BY PHOTO\n")
            f.write("-" * 40 + "\n")
            for i, result in enumerate(results, 1):
                f.write(f"\n{i}. {result['filename']}\n")
                f.write(f"   Expected: {result['expected_identities']}\n")
                f.write(f"   Faces: {result['faces_detected']}/{result['faces_expected']}\n")
                f.write(f"   Status: {'✅ PASSED' if result['test_passed'] else '❌ FAILED'}\n")
                
                if 'identifications' in result:
                    f.write("   Predictions:\n")
                    for ident in result['identifications']:
                        status = "✅" if ident['correct'] else "❌"
                        f.write(f"     Face {ident['face_id']}: {ident['expected']} → {ident['predicted']} {status} (conf: {ident['confidence']:.3f})\n")
                        f.write(f"       All scores: {ident['all_scores']}\n")
            
            # Error analysis
            f.write("\n🔍 ERROR ANALYSIS\n")
            f.write("-" * 40 + "\n")
            
            # Count error types
            face_count_errors = sum(1 for r in results if r.get('faces_detected', 0) != r.get('faces_expected', 0))
            detection_errors = sum(1 for r in results if r.get('faces_detected', 0) == 0)
            
            f.write(f"Face Count Mismatches: {face_count_errors}\n")
            f.write(f"No Faces Detected: {detection_errors}\n")
            f.write(f"Identification Errors: {total_faces_expected - total_correct}\n\n")
            
            # Model insights
            f.write("🧠 MODEL INSIGHTS & ANALYSIS\n")
            f.write("-" * 40 + "\n")
            
            # Find most common misclassifications
            misclassifications = {}
            for result in results:
                if 'identifications' in result:
                    for ident in result['identifications']:
                        if not ident['correct']:
                            key = f"{ident['expected']} → {ident['predicted']}"
                            misclassifications[key] = misclassifications.get(key, 0) + 1
            
            if misclassifications:
                f.write("Most Common Misclassifications:\n")
                for misclass, count in sorted(misclassifications.items(), key=lambda x: x[1], reverse=True):
                    f.write(f"  {misclass}: {count} times\n")
                f.write("\n")
            
            # Confidence analysis
            all_confidences = []
            correct_confidences = []
            incorrect_confidences = []
            
            for result in results:
                if 'identifications' in result:
                    for ident in result['identifications']:
                        all_confidences.append(ident['confidence'])
                        if ident['correct']:
                            correct_confidences.append(ident['confidence'])
                        else:
                            incorrect_confidences.append(ident['confidence'])
            
            if all_confidences:
                f.write("Confidence Analysis:\n")
                f.write(f"  Average confidence: {np.mean(all_confidences):.3f}\n")
                f.write(f"  Correct predictions confidence: {np.mean(correct_confidences):.3f}\n")
                f.write(f"  Incorrect predictions confidence: {np.mean(incorrect_confidences):.3f}\n\n")
            
            # Recommendations
            f.write("💡 RECOMMENDATIONS\n")
            f.write("-" * 40 + "\n")
            
            if passed_tests / total_photos < 0.5:
                f.write("• Low test success rate - consider improving face detection\n")
            if total_correct / total_faces_expected < 0.8:
                f.write("• Identification accuracy needs improvement - consider more training data\n")
            if face_count_errors > 0:
                f.write("• Face detection count issues - check lighting and photo quality\n")
            
            # Person-specific recommendations
            for person, stats in person_stats.items():
                if stats['total'] > 0 and stats['correct'] / stats['total'] < 0.7:
                    f.write(f"• {person} recognition needs improvement - collect more diverse training data\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("End of Analysis Report\n")
            f.write("=" * 80 + "\n")
        
        print(f"📄 Consolidated report saved: {report_path}")
        return report_path
    
    def visualize_all_photos(self, photos_dir, output_dir="analysis_output"):
        """Process all photos and create visualizations."""
        photos_dir = Path(photos_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print("=" * 70)
        print("🎨 IdentiPic Prediction Visualization")
        print("=" * 70)
        print(f"📁 Photos directory: {photos_dir}")
        print(f"📁 Output directory: {output_dir}")
        print()
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = [
            f for f in photos_dir.iterdir() 
            if f.suffix.lower() in image_extensions
        ]
        
        if not image_files:
            print(f"❌ No image files found in {photos_dir}")
            return
        
        print(f"📸 Found {len(image_files)} images to analyze")
        print()
        
        # Process each photo
        for image_file in image_files:
            result = self.analyze_photo(image_file, output_dir)
            if result:
                self.results.append(result)
        
        # Generate consolidated report
        if self.results:
            self.generate_consolidated_report(self.results, output_dir)
        
        print("\n✅ Visualization complete!")
        print(f"📁 Check {output_dir} for:")
        print("   • Labeled photos with bounding boxes")
        print("   • Consolidated analysis report")
        print("   • Detailed insights and recommendations")


def main():
    parser = argparse.ArgumentParser(description='Visualize IdentiPic predictions')
    parser.add_argument('--photos-dir', default='data/test_photos', help='Directory containing test photos')
    parser.add_argument('--model-path', default='models/checkpoints/best_model.pth', help='Path to trained model')
    parser.add_argument('--output-dir', default='analysis_output', help='Output directory for results')
    parser.add_argument('--device', default='auto', help='Device to use (auto, cpu, mps, cuda)')
    
    args = parser.parse_args()
    
    # Initialize visualizer
    visualizer = PredictionVisualizer(args.model_path, args.device)
    
    # Process all photos
    visualizer.visualize_all_photos(args.photos_dir, args.output_dir)


if __name__ == '__main__':
    main()
