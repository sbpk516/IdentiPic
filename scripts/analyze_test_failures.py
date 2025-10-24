"""
Analyze test set failures to understand where the model is struggling.

This script:
1. Runs inference on all test images
2. Identifies which images failed
3. Visualizes failures with predictions vs ground truth
4. Analyzes patterns in failures
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
from PIL import Image, ImageDraw, ImageFont
import json
from tqdm import tqdm

from inference import FaceIdentifier
from models.mobilenet_classifier import MobileNetV2Classifier


def analyze_test_set():
    """Analyze all test images and identify failures."""
    
    print("=" * 80)
    print("🔍 Test Set Failure Analysis")
    print("=" * 80)
    print()
    
    # Load model and metadata
    model_path = Path('models/checkpoints_proper/best_model.pth')
    metadata_path = Path('data/splits_proper/metadata.json')
    test_dir = Path('data/splits_proper/test')
    
    if not test_dir.exists():
        print(f"❌ Test directory not found: {test_dir}")
        return
    
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    class_mapping = metadata['class_mapping']
    idx_to_class = {int(k): v for k, v in class_mapping['idx_to_class'].items()}
    class_to_idx = class_mapping['class_to_idx']
    
    print(f"📂 Test directory: {test_dir}")
    print(f"🏷️  Classes: {list(class_to_idx.keys())}")
    print()
    
    # Load model
    device = torch.device('cpu')
    checkpoint = torch.load(model_path, map_location=device)
    
    model = MobileNetV2Classifier(
        num_classes=len(class_to_idx),
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Transform for inference
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Analyze each person's test images
    results = []
    total_correct = 0
    total_images = 0
    
    for person_dir in sorted(test_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        
        person_name = person_dir.name
        ground_truth_idx = class_to_idx[person_name]
        
        print(f"📁 Testing {person_name}...")
        
        for img_path in sorted(person_dir.glob('*.jpg')):
            # Load and transform image
            image = Image.open(img_path).convert('RGB')
            input_tensor = transform(image).unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                output = model(input_tensor)
                probs = torch.nn.functional.softmax(output, dim=1)
                confidence, predicted_idx = torch.max(probs, 1)
                
                predicted_idx = predicted_idx.item()
                confidence = confidence.item()
                predicted_name = idx_to_class[predicted_idx]
            
            is_correct = (predicted_idx == ground_truth_idx)
            total_correct += int(is_correct)
            total_images += 1
            
            results.append({
                'image_path': str(img_path),
                'image_name': img_path.name,
                'ground_truth': person_name,
                'ground_truth_idx': ground_truth_idx,
                'predicted': predicted_name,
                'predicted_idx': predicted_idx,
                'confidence': confidence,
                'is_correct': is_correct
            })
            
            if not is_correct:
                print(f"   ❌ {img_path.name}: Predicted {predicted_name} ({confidence:.2%}) | GT: {person_name}")
    
    # Calculate accuracy
    accuracy = (total_correct / total_images * 100) if total_images > 0 else 0
    
    print()
    print("=" * 80)
    print("📊 RESULTS SUMMARY")
    print("=" * 80)
    print()
    print(f"✅ Correct: {total_correct}/{total_images} ({accuracy:.2f}%)")
    print(f"❌ Failed: {total_images - total_correct}/{total_images}")
    print()
    
    # Analyze failures by person
    print("📋 Failures by Person:")
    print()
    
    failures_by_person = {}
    for result in results:
        if not result['is_correct']:
            gt = result['ground_truth']
            if gt not in failures_by_person:
                failures_by_person[gt] = []
            failures_by_person[gt].append(result)
    
    for person, failures in sorted(failures_by_person.items()):
        print(f"   {person}: {len(failures)} failures")
        for failure in failures:
            print(f"      - {failure['image_name']}: predicted as {failure['predicted']} ({failure['confidence']:.2%})")
        print()
    
    # Confusion matrix
    print("🔀 Confusion Matrix:")
    print()
    confusion = {}
    for result in results:
        gt = result['ground_truth']
        pred = result['predicted']
        
        if gt not in confusion:
            confusion[gt] = {}
        if pred not in confusion[gt]:
            confusion[gt][pred] = 0
        confusion[gt][pred] += 1
    
    # Print confusion matrix
    all_classes = sorted(class_to_idx.keys())
    header = "GT \\ Pred"
    print(f"   {header:<15}", end="")
    for cls in all_classes:
        print(f"{cls:<15}", end="")
    print()
    print("   " + "-" * (15 * (len(all_classes) + 1)))
    
    for gt_cls in all_classes:
        print(f"   {gt_cls:<15}", end="")
        for pred_cls in all_classes:
            count = confusion.get(gt_cls, {}).get(pred_cls, 0)
            print(f"{count:<15}", end="")
        print()
    
    print()
    
    # Save results
    output_file = Path('models/checkpoints_proper/test_failure_analysis.json')
    with open(output_file, 'w') as f:
        json.dump({
            'summary': {
                'total_images': total_images,
                'correct': total_correct,
                'failed': total_images - total_correct,
                'accuracy': accuracy
            },
            'results': results,
            'confusion_matrix': confusion
        }, f, indent=2)
    
    print(f"💾 Detailed results saved to: {output_file}")
    print()
    
    return results, failures_by_person


def visualize_failures(results, failures_by_person, output_dir='analysis_output'):
    """Create visualizations of failed images."""
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print("📸 Creating failure visualizations...")
    print()
    
    for person, failures in failures_by_person.items():
        person_output_dir = output_path / person
        person_output_dir.mkdir(exist_ok=True)
        
        for failure in failures:
            # Load image
            img_path = Path(failure['image_path'])
            image = Image.open(img_path).convert('RGB')
            
            # Create visualization
            draw = ImageDraw.Draw(image)
            
            # Add text
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
            except:
                font = ImageFont.load_default()
            
            text = f"GT: {failure['ground_truth']}\nPred: {failure['predicted']} ({failure['confidence']:.1%})"
            
            # Draw background for text
            bbox = draw.textbbox((10, 10), text, font=font)
            draw.rectangle([bbox[0]-5, bbox[1]-5, bbox[2]+5, bbox[3]+5], fill='black')
            draw.text((10, 10), text, fill='red', font=font)
            
            # Save
            output_file = person_output_dir / f"FAIL_{img_path.name}"
            image.save(output_file)
    
    print(f"✅ Failure visualizations saved to: {output_path}/")
    print()


if __name__ == '__main__':
    results, failures_by_person = analyze_test_set()
    
    if failures_by_person:
        print("🎨 Creating visualizations...")
        visualize_failures(results, failures_by_person)
    else:
        print("🎉 No failures to visualize!")
    
    print()
    print("=" * 80)
    print("✅ Analysis Complete!")
    print("=" * 80)

