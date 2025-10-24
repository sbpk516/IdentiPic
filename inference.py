"""
Inference utilities for IdentiPic.

This module provides functions for:
- Loading the trained model
- Detecting faces using MTCNN
- Classifying faces
- Drawing bounding boxes with labels
"""

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pathlib import Path
import json

from facenet_pytorch import MTCNN
from models.mobilenet_classifier import MobileNetV2Classifier
from utils.dataloader import get_transforms


class FaceIdentifier:
    """Face identification system using trained MobileNetV2 model."""
    
    def __init__(
        self,
        model_path='models/checkpoints_proper/best_model.pth',
        metadata_path='data/splits_proper/metadata.json',
        device=None
    ):
        """
        Initialize the face identifier.
        
        Args:
            model_path: Path to trained model checkpoint
            metadata_path: Path to class mapping metadata
            device: torch device (cuda/cpu/mps)
        """
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        
        # Set device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = device
        
        print(f"🖥️  Using device: {self.device}")
        
        # Load class mapping
        self.load_metadata()
        
        # Initialize MTCNN for face detection
        # Note: MTCNN works best on CPU for compatibility
        mtcnn_device = torch.device('cpu')
        self.mtcnn = MTCNN(
            keep_all=True,
            device=mtcnn_device,
            post_process=False
        )
        print(f"✅ MTCNN face detector initialized (using CPU for compatibility)")
        
        # Load model
        self.model = self.load_model()
        print("✅ Model loaded successfully")
        
        # Get transform for preprocessing
        self.transform = get_transforms(augment=False)
    
    def load_metadata(self):
        """Load class mapping from metadata file."""
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {self.metadata_path}")
        
        with open(self.metadata_path, 'r') as f:
            metadata = json.load(f)
        
        self.class_mapping = metadata['class_mapping']
        self.idx_to_class = {int(k): v for k, v in self.class_mapping['idx_to_class'].items()}
        self.num_classes = self.class_mapping['num_classes']
        
        print(f"✅ Loaded {self.num_classes} classes: {list(self.idx_to_class.values())}")
    
    def load_model(self):
        """Load trained model from checkpoint."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Create model
        model = MobileNetV2Classifier(
            num_classes=self.num_classes,
            pretrained=False,
            freeze_features=True
        )
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def detect_faces(self, image):
        """
        Detect faces in image using MTCNN.
        
        Args:
            image: PIL Image
            
        Returns:
            tuple: (boxes, probabilities) or (None, None) if no faces
        """
        # Convert PIL to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Detect faces
        boxes, probs = self.mtcnn.detect(image)
        
        return boxes, probs
    
    def classify_face(self, face_image, unknown_threshold=0.80, use_feature_quality=True):
        """
        Classify a single face image.
        
        Args:
            face_image: PIL Image of face
            unknown_threshold: Minimum confidence to classify as known person (0-1)
                              If confidence < threshold, returns "Unknown"
            use_feature_quality: If True, also check if input is similar to training data
            
        Returns:
            dict: {'class_idx': int, 'class_name': str, 'confidence': float, 
                   'raw_score': float, 'is_quality_pass': bool}
        """
        # Preprocess
        face_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            output = self.model(face_tensor)
            probs = F.softmax(output, dim=1)
            confidence, pred_class = probs.max(1)
        
        pred_class = pred_class.item()
        confidence = confidence.item()
        
        # Get raw score (before softmax) - this indicates feature match quality
        raw_score = output.max(1)[0].item()
        
        # Feature quality check: If raw score is too low, input is likely garbage
        # Real family faces typically have raw scores > 2.3
        # Strangers/garbage typically have raw scores < 2.0
        # This is a balance: too high (2.6) rejects real family, too low (2.0) accepts strangers
        RAW_SCORE_THRESHOLD = 2.3
        is_quality_pass = raw_score >= RAW_SCORE_THRESHOLD
        
        # Determine class name
        if use_feature_quality and not is_quality_pass:
            # Raw score too low - likely not a real face or not similar to training data
            class_name = "Unknown"
        elif confidence < unknown_threshold:
            # Softmax confidence too low
            class_name = "Unknown"
        else:
            class_name = self.idx_to_class[pred_class]
        
        return {
            'class_idx': pred_class,
            'class_name': class_name,
            'confidence': confidence,
            'raw_score': raw_score,
            'is_quality_pass': is_quality_pass
        }
    
    def identify_faces(self, image, min_confidence=0.9, unknown_threshold=0.80):
        """
        Identify all faces in an image.
        
        Args:
            image: PIL Image or path to image
            min_confidence: Minimum MTCNN detection confidence (0-1)
            unknown_threshold: Minimum confidence to classify as known person (0-1)
                              If confidence < threshold, returns "Unknown"
            
        Returns:
            list: List of dicts with face info (sorted left-to-right):
                  {'bbox': [x1, y1, x2, y2],
                   'detection_confidence': float,
                   'class_name': str,
                   'classification_confidence': float,
                   'class_idx': int,
                   'color': str,
                   'color_name': str}
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        
        # Detect faces
        boxes, detection_probs = self.detect_faces(image)
        
        if boxes is None or len(boxes) == 0:
            return []
        
        results = []
        
        # Process each detected face
        for i, (box, det_prob) in enumerate(zip(boxes, detection_probs)):
            # Skip low-confidence detections
            if det_prob < min_confidence:
                continue
            
            # Extract coordinates
            x1, y1, x2, y2 = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Add padding
            padding = 20
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(image.width, x2 + padding)
            y2 = min(image.height, y2 + padding)
            
            # Crop face
            face = image.crop((x1, y1, x2, y2))
            
            # Classify face with unknown threshold
            classification = self.classify_face(face, unknown_threshold=unknown_threshold)
            
            # Combine results
            result = {
                'bbox': [x1, y1, x2, y2],
                'detection_confidence': float(det_prob),
                'class_name': classification['class_name'],
                'classification_confidence': classification['confidence'],
                'class_idx': classification['class_idx'],
                'raw_score': classification.get('raw_score', 0.0),
                'is_quality_pass': classification.get('is_quality_pass', False)
            }
            
            results.append(result)
        
        # Sort results left-to-right by x1 coordinate
        results.sort(key=lambda r: r['bbox'][0])
        
        # Assign colors and color names
        color_map = {
            0: ('#FF6B6B', 'Red'),
            1: ('#4ECDC4', 'Teal'),
            2: ('#FFE66D', 'Yellow'),
        }
        
        for i, result in enumerate(results):
            class_idx = result['class_idx']
            if result['class_name'] == "Unknown":
                result['color'] = '#999999'
                result['color_name'] = 'Gray'
            else:
                color, color_name = color_map.get(class_idx, ('#95E1D3', 'Green'))
                result['color'] = color
                result['color_name'] = color_name
        
        return results
    
    def draw_results(self, image, results, show_confidence=True):
        """
        Draw bounding boxes and labels on image with HIGHLY VISIBLE labels.
        
        Args:
            image: PIL Image
            results: List of identification results
            show_confidence: Whether to show confidence scores
            
        Returns:
            PIL Image with annotations
        """
        # Create a copy
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        
        # Try to load a large, bold font for maximum visibility
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 36)  # Bigger font
            small_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
        except:
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 36)
                small_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 28)
            except:
                font = ImageFont.load_default()
                small_font = ImageFont.load_default()
        
        for result in results:
            x1, y1, x2, y2 = result['bbox']
            class_name = result['class_name']
            confidence = result['classification_confidence']
            color = result['color']
            
            # Draw bounding box (thicker for better visibility)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=5)
            
            # Prepare label
            if show_confidence:
                label = f"{class_name} ({confidence*100:.0f}%)"
            else:
                label = class_name
            
            # Calculate label position (above the box, or below if at top of image)
            label_y = y1 - 50 if y1 > 50 else y2 + 10
            
            # Get text bounding box
            bbox = draw.textbbox((x1, label_y), label, font=font)
            padding = 8
            label_bbox = [bbox[0] - padding, bbox[1] - padding, 
                         bbox[2] + padding, bbox[3] + padding]
            
            # Draw label background (semi-transparent black rectangle)
            draw.rectangle(label_bbox, fill='black')
            
            # Draw white text with black outline for maximum visibility
            # Draw outline (black)
            for offset_x in [-2, -1, 0, 1, 2]:
                for offset_y in [-2, -1, 0, 1, 2]:
                    if offset_x != 0 or offset_y != 0:
                        draw.text((x1 + offset_x, label_y + offset_y), label, 
                                fill='black', font=font)
            
            # Draw main text (white)
            draw.text((x1, label_y), label, fill='white', font=font)
        
        return annotated


def test_identifier():
    """Test the face identifier."""
    print("=" * 70)
    print("Testing Face Identifier")
    print("=" * 70)
    
    # Initialize
    identifier = FaceIdentifier()
    
    # Test with a sample image from test set
    test_image_path = Path('data/splits/test/BalajiS')
    
    if test_image_path.exists():
        test_images = list(test_image_path.glob('*.jpg'))
        if test_images:
            print(f"\n📸 Testing with: {test_images[0].name}")
            
            # Identify faces
            results = identifier.identify_faces(test_images[0])
            
            print(f"\n✅ Found {len(results)} face(s):")
            for i, result in enumerate(results, 1):
                print(f"   Face {i}: {result['class_name']} "
                      f"({result['classification_confidence']*100:.1f}% confidence)")
            
            # Draw results
            image = Image.open(test_images[0])
            annotated = identifier.draw_results(image, results)
            
            # Save result
            output_path = Path('test_identification.jpg')
            annotated.save(output_path)
            print(f"\n💾 Saved annotated image to: {output_path}")
        else:
            print("❌ No test images found")
    else:
        print(f"❌ Test directory not found: {test_image_path}")


if __name__ == '__main__':
    test_identifier()

