"""
Test IdentiPic model on group photos with LLM-assisted analysis.

This script:
1. Loads your trained model
2. Processes group photos to detect and identify faces
3. Uses LLM to analyze results and provide feedback
4. Generates a detailed accuracy report

Usage:
    python scripts/test_group_photos.py --photos-dir path/to/group/photos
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

# Import your model components
import sys
sys.path.append('.')
from models.mobilenet_classifier import create_model
from utils.dataloader import get_class_names


class GroupPhotoTester:
    def __init__(self, model_path, device='auto'):
        """Initialize the group photo tester."""
        self.device = torch.device('mps' if torch.backend.mps.is_available() else 'cpu') if device == 'auto' else torch.device(device)
        print(f"🖥️  Using device: {self.device}")
        
        # Load model
        self.model = create_model(num_classes=3, pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load class names
        self.class_names = get_class_names()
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
        
    def detect_faces_in_image(self, image_path):
        """Detect all faces in an image and return bounding boxes."""
        image = Image.open(image_path).convert('RGB')
        
        # Detect faces
        boxes, probs = self.mtcnn.detect(image)
        
        if boxes is None or len(boxes) == 0:
            return [], []
        
        # Filter by confidence
        valid_indices = probs > 0.9
        valid_boxes = boxes[valid_indices]
        valid_probs = probs[valid_indices]
        
        return valid_boxes, valid_probs
    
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
    
    def analyze_group_photo(self, image_path):
        """Analyze a single group photo."""
        print(f"\n📸 Analyzing: {Path(image_path).name}")
        
        image = Image.open(image_path).convert('RGB')
        boxes, probs = self.detect_faces_in_image(image_path)
        
        if len(boxes) == 0:
            print("   ❌ No faces detected")
            return {
                'image_path': image_path,
                'faces_detected': 0,
                'identifications': [],
                'analysis': "No faces detected in image"
            }
        
        print(f"   👥 Found {len(boxes)} faces")
        
        identifications = []
        for i, (box, prob) in enumerate(zip(boxes, probs)):
            result = self.identify_face(image, box)
            identifications.append({
                'face_id': i + 1,
                'confidence': prob,
                'prediction': result['predicted_class'],
                'confidence_score': result['confidence'],
                'all_scores': {
                    name: score for name, score in zip(self.class_names, result['all_probabilities'])
                }
            })
            
            print(f"   Face {i+1}: {result['predicted_class']} (confidence: {result['confidence']:.3f})")
        
        return {
            'image_path': image_path,
            'faces_detected': len(boxes),
            'identifications': identifications,
            'analysis': f"Detected {len(boxes)} faces with identifications"
        }
    
    def generate_llm_analysis_prompt(self, results):
        """Generate a prompt for LLM analysis of the results."""
        prompt = f"""
# IdentiPic Group Photo Analysis Report

## Model Performance Summary
- Total group photos analyzed: {len(results)}
- Total faces detected: {sum(r['faces_detected'] for r in results)}
- Average faces per photo: {sum(r['faces_detected'] for r in results) / len(results):.1f}

## Detailed Results:
"""
        
        for i, result in enumerate(results, 1):
            prompt += f"""
### Photo {i}: {Path(result['image_path']).name}
- Faces detected: {result['faces_detected']}
- Identifications:
"""
            for face in result['identifications']:
                prompt += f"  - Face {face['face_id']}: {face['prediction']} (confidence: {face['confidence_score']:.3f})\n"
                prompt += f"    All scores: {face['all_scores']}\n"
        
        prompt += """
## Analysis Questions:
1. How accurate are the face detections? Are there any missed faces?
2. How confident are the identifications? Are there any uncertain predictions?
3. Are there any misidentifications or false positives?
4. How well does the model handle group photos vs individual photos?
5. What are the strengths and weaknesses of the model on group photos?
6. Any recommendations for improvement?

Please provide a detailed analysis of the model's performance on these group photos.
"""
        
        return prompt
    
    def create_visualization(self, image_path, result, output_path):
        """Create a visualization of the group photo with face detections and labels."""
        image = Image.open(image_path).convert('RGB')
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(image)
        
        for face in result['identifications']:
            # Get the bounding box (we'll need to store this in the result)
            # For now, we'll create a placeholder
            pass
        
        ax.set_title(f"Group Photo Analysis: {Path(image_path).name}")
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def test_group_photos(self, photos_dir, output_dir="analysis_output"):
        """Test the model on all group photos in the directory."""
        photos_dir = Path(photos_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print("=" * 70)
        print("🧪 IdentiPic Group Photo Testing")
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
            result = self.analyze_group_photo(image_file)
            self.results.append(result)
        
        # Generate summary
        total_faces = sum(r['faces_detected'] for r in self.results)
        avg_confidence = np.mean([
            face['confidence_score'] 
            for r in self.results 
            for face in r['identifications']
        ]) if total_faces > 0 else 0
        
        print("\n" + "=" * 70)
        print("📊 GROUP PHOTO TESTING SUMMARY")
        print("=" * 70)
        print(f"   📸 Photos analyzed: {len(self.results)}")
        print(f"   👥 Total faces detected: {total_faces}")
        print(f"   📈 Average faces per photo: {total_faces / len(self.results):.1f}")
        print(f"   🎯 Average confidence: {avg_confidence:.3f}")
        print()
        
        # Save results
        results_file = output_dir / f"group_photo_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"💾 Results saved to: {results_file}")
        
        # Generate LLM analysis prompt
        prompt_file = output_dir / f"llm_analysis_prompt_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(prompt_file, 'w') as f:
            f.write(self.generate_llm_analysis_prompt(self.results))
        print(f"🤖 LLM analysis prompt saved to: {prompt_file}")
        
        print("\n🎯 Next steps:")
        print("   1. Copy the content from the prompt file")
        print("   2. Paste it into ChatGPT/Claude/Gemini")
        print("   3. Get detailed analysis of your model's performance")
        print("   4. Use insights to improve your model if needed")
        
        return self.results


def main():
    parser = argparse.ArgumentParser(description='Test IdentiPic on group photos')
    parser.add_argument('--photos-dir', required=True, help='Directory containing group photos')
    parser.add_argument('--model-path', default='models/checkpoints/best_model.pth', help='Path to trained model')
    parser.add_argument('--output-dir', default='analysis_output', help='Output directory for results')
    parser.add_argument('--device', default='auto', help='Device to use (auto, cpu, mps, cuda)')
    
    args = parser.parse_args()
    
    # Initialize tester
    tester = GroupPhotoTester(args.model_path, args.device)
    
    # Run testing
    results = tester.test_group_photos(args.photos_dir, args.output_dir)
    
    print("\n✅ Group photo testing complete!")


if __name__ == '__main__':
    main()
