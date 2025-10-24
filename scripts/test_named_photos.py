"""
Test IdentiPic model on named photos with systematic evaluation.

This script:
1. Parses photo filenames to extract expected identities (R=RaghavB, S=SudhaJ, B=BalajiS, U=Unknown)
2. Detects faces in photos (top-to-bottom, left-to-right order)
3. Identifies each face using the trained model
4. Compares expected vs predicted results
5. Generates detailed accuracy analysis

Usage:
    python scripts/test_named_photos.py --photos-dir data/test_photos
"""

import os
import json
import argparse
from pathlib import Path
import torch
from PIL import Image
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


class NamedPhotoTester:
    def __init__(self, model_path, device='auto'):
        """Initialize the named photo tester."""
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
        
        # Load class names (hardcoded for now)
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
        self.summary_stats = {
            'total_photos': 0,
            'total_faces_expected': 0,
            'total_faces_detected': 0,
            'correct_identifications': 0,
            'face_detection_failures': 0,
            'identification_failures': 0
        }
        
    def parse_filename(self, filename):
        """Parse filename to extract expected identities."""
        # Remove extension
        name = Path(filename).stem  # "RUSUB_001"
        
        # Split by underscore
        parts = name.split('_')
        if len(parts) != 2:
            return None, f"Invalid filename format: {filename}"
        
        code, number = parts
        
        # Map characters to identities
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
        
        # Detect faces
        boxes, probs = self.mtcnn.detect(image)
        
        if boxes is None or len(boxes) == 0:
            return [], []
        
        # Filter by confidence
        valid_indices = probs > 0.9
        valid_boxes = boxes[valid_indices]
        valid_probs = probs[valid_indices]
        
        if len(valid_boxes) == 0:
            return [], []
        
        # Sort by LEFT-TO-RIGHT only (x-coordinate)
        # Calculate center x-coordinates for sorting
        centers_x = []
        for box in valid_boxes:
            x1, y1, x2, y2 = box
            center_x = (x1 + x2) / 2
            centers_x.append(center_x)
        
        # Sort by x-coordinate (left to right)
        sorted_indices = sorted(range(len(valid_boxes)), 
                              key=lambda i: centers_x[i])
        
        ordered_boxes = valid_boxes[sorted_indices]
        ordered_probs = valid_probs[sorted_indices]
        
        return ordered_boxes, ordered_probs
    
    def identify_face(self, image, box):
        """Identify a single face in the given bounding box."""
        # Extract face region with padding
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
    
    def analyze_named_photo(self, image_path):
        """Analyze a single named photo."""
        filename = Path(image_path).name
        print(f"\n📸 Analyzing: {filename}")
        
        # Parse expected identities from filename
        expected_identities, error = self.parse_filename(filename)
        if error:
            print(f"   ❌ {error}")
            return {
                'image_path': image_path,
                'filename': filename,
                'expected_identities': None,
                'error': error,
                'test_passed': False
            }
        
        print(f"   📋 Expected: {expected_identities}")
        
        # Detect faces
        image = Image.open(image_path).convert('RGB')
        boxes, probs = self.detect_faces_ordered(image_path)
        
        if len(boxes) == 0:
            print("   ❌ No faces detected")
            return {
                'image_path': image_path,
                'filename': filename,
                'expected_identities': expected_identities,
                'faces_detected': 0,
                'faces_expected': len(expected_identities),
                'test_passed': False,
                'error': 'No faces detected'
            }
        
        print(f"   👥 Detected {len(boxes)} faces (expected {len(expected_identities)})")
        
        # Debug: Print face positions for verification
        print(f"   📍 Face positions (left-to-right):")
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            center_x = (x1 + x2) / 2
            print(f"      Face {i+1}: x={center_x:.1f} (expected: {expected_identities[i] if i < len(expected_identities) else 'N/A'})")
        
        # Check if face count matches
        if len(boxes) != len(expected_identities):
            print(f"   ❌ Face count mismatch: detected {len(boxes)}, expected {len(expected_identities)}")
            return {
                'image_path': image_path,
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
            
            # Handle Unknown cases
            is_correct = False
            if expected == 'Unknown':
                # For unknown people, check if confidence is low or if it's not one of our trained classes
                if result['confidence'] < 0.7 or predicted not in ['RaghavB', 'SudhaJ', 'BalajiS']:
                    is_correct = True
                    predicted = 'Unknown'  # Override for consistency
            else:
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
        
        return {
            'image_path': image_path,
            'filename': filename,
            'expected_identities': expected_identities,
            'faces_detected': len(boxes),
            'faces_expected': len(expected_identities),
            'identifications': identifications,
            'correct_predictions': correct_predictions,
            'total_predictions': len(expected_identities),
            'test_passed': test_passed,
            'accuracy': correct_predictions / len(expected_identities) if len(expected_identities) > 0 else 0
        }
    
    def generate_detailed_analysis(self, results):
        """Generate detailed analysis of results."""
        analysis = {
            'summary': {},
            'by_photo': [],
            'by_person': {},
            'error_analysis': {},
            'recommendations': []
        }
        
        # Calculate summary statistics
        total_photos = len(results)
        passed_tests = sum(1 for r in results if r['test_passed'])
        total_faces_expected = sum(r['faces_expected'] for r in results if r['faces_expected'] is not None)
        total_faces_detected = sum(r['faces_detected'] for r in results if r['faces_detected'] is not None)
        total_correct = sum(r['correct_predictions'] for r in results if r['correct_predictions'] is not None)
        
        analysis['summary'] = {
            'total_photos': total_photos,
            'passed_tests': passed_tests,
            'test_success_rate': passed_tests / total_photos if total_photos > 0 else 0,
            'total_faces_expected': total_faces_expected,
            'total_faces_detected': total_faces_detected,
            'face_detection_rate': total_faces_detected / total_faces_expected if total_faces_expected > 0 else 0,
            'total_correct_identifications': total_correct,
            'identification_accuracy': total_correct / total_faces_expected if total_faces_expected > 0 else 0
        }
        
        # Analyze by person
        person_stats = {'RaghavB': {'correct': 0, 'total': 0}, 
                       'SudhaJ': {'correct': 0, 'total': 0}, 
                       'BalajiS': {'correct': 0, 'total': 0}, 
                       'Unknown': {'correct': 0, 'total': 0}}
        
        for result in results:
            if 'identifications' in result:
                for ident in result['identifications']:
                    expected = ident['expected']
                    if expected in person_stats:
                        person_stats[expected]['total'] += 1
                        if ident['correct']:
                            person_stats[expected]['correct'] += 1
        
        for person, stats in person_stats.items():
            if stats['total'] > 0:
                analysis['by_person'][person] = {
                    'correct': stats['correct'],
                    'total': stats['total'],
                    'accuracy': stats['correct'] / stats['total']
                }
        
        # Error analysis
        face_count_errors = sum(1 for r in results if r.get('faces_detected', 0) != r.get('faces_expected', 0))
        detection_errors = sum(1 for r in results if r.get('faces_detected', 0) == 0)
        
        analysis['error_analysis'] = {
            'face_count_mismatches': face_count_errors,
            'no_faces_detected': detection_errors,
            'identification_errors': total_faces_expected - total_correct
        }
        
        # Generate recommendations
        if analysis['summary']['test_success_rate'] < 0.8:
            analysis['recommendations'].append("Low test success rate - consider improving face detection")
        if analysis['summary']['identification_accuracy'] < 0.9:
            analysis['recommendations'].append("Identification accuracy could be improved - consider more training data")
        if face_count_errors > 0:
            analysis['recommendations'].append("Face detection count issues - check lighting and photo quality")
        
        return analysis
    
    def test_named_photos(self, photos_dir, output_dir="analysis_output"):
        """Test the model on all named photos in the directory."""
        photos_dir = Path(photos_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print("=" * 70)
        print("🧪 IdentiPic Named Photo Testing")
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
        
        # Analyze each photo
        for image_file in image_files:
            result = self.analyze_named_photo(image_file)
            self.results.append(result)
        
        # Generate detailed analysis
        analysis = self.generate_detailed_analysis(self.results)
        
        # Print summary
        print("\n" + "=" * 70)
        print("📊 NAMED PHOTO TESTING SUMMARY")
        print("=" * 70)
        print(f"   📸 Total photos: {analysis['summary']['total_photos']}")
        print(f"   ✅ Passed tests: {analysis['summary']['passed_tests']}")
        print(f"   📈 Test success rate: {analysis['summary']['test_success_rate']:.1%}")
        print(f"   👥 Total faces expected: {analysis['summary']['total_faces_expected']}")
        print(f"   🔍 Total faces detected: {analysis['summary']['total_faces_detected']}")
        print(f"   🎯 Face detection rate: {analysis['summary']['face_detection_rate']:.1%}")
        print(f"   ✅ Correct identifications: {analysis['summary']['total_correct_identifications']}")
        print(f"   📊 Identification accuracy: {analysis['summary']['identification_accuracy']:.1%}")
        print()
        
        # Print person-specific results
        print("👤 Results by Person:")
        for person, stats in analysis['by_person'].items():
            print(f"   {person}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.1%})")
        print()
        
        # Print error analysis
        print("❌ Error Analysis:")
        print(f"   Face count mismatches: {analysis['error_analysis']['face_count_mismatches']}")
        print(f"   No faces detected: {analysis['error_analysis']['no_faces_detected']}")
        print(f"   Identification errors: {analysis['error_analysis']['identification_errors']}")
        print()
        
        # Print recommendations
        if analysis['recommendations']:
            print("💡 Recommendations:")
            for rec in analysis['recommendations']:
                print(f"   • {rec}")
            print()
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Convert non-serializable objects for JSON
        def convert_for_json(obj):
            if isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_for_json(item) for item in obj]
            else:
                return obj
        
        # Save detailed results
        results_file = output_dir / f"named_photo_results_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump({
                'results': convert_for_json(self.results),
                'analysis': convert_for_json(analysis),
                'timestamp': timestamp
            }, f, indent=2)
        print(f"💾 Detailed results saved to: {results_file}")
        
        # Save summary CSV
        csv_file = output_dir / f"named_photo_summary_{timestamp}.csv"
        summary_data = []
        for result in self.results:
            summary_data.append({
                'filename': result['filename'],
                'expected_identities': str(result['expected_identities']),
                'faces_expected': result.get('faces_expected', 0),
                'faces_detected': result.get('faces_detected', 0),
                'correct_predictions': result.get('correct_predictions', 0),
                'total_predictions': result.get('total_predictions', 0),
                'accuracy': result.get('accuracy', 0),
                'test_passed': result.get('test_passed', False),
                'error': result.get('error', '')
            })
        
        df = pd.DataFrame(summary_data)
        df.to_csv(csv_file, index=False)
        print(f"📊 Summary CSV saved to: {csv_file}")
        
        print("✅ Named photo testing complete!")
        return self.results, analysis


def main():
    parser = argparse.ArgumentParser(description='Test IdentiPic on named photos')
    parser.add_argument('--photos-dir', default='data/test_photos', help='Directory containing named photos')
    parser.add_argument('--model-path', default='models/checkpoints/best_model.pth', help='Path to trained model')
    parser.add_argument('--output-dir', default='analysis_output', help='Output directory for results')
    parser.add_argument('--device', default='auto', help='Device to use (auto, cpu, mps, cuda)')
    
    args = parser.parse_args()
    
    # Initialize tester
    tester = NamedPhotoTester(args.model_path, args.device)
    
    # Run testing
    results, analysis = tester.test_named_photos(args.photos_dir, args.output_dir)
    
    print("\n🎯 Testing complete! Check the analysis_output directory for detailed results.")


if __name__ == '__main__':
    main()
