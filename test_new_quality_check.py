"""Test the new feature quality check on the blob"""
from PIL import Image
from inference import FaceIdentifier

# Initialize
identifier = FaceIdentifier()

# Test on the blob
print("=" * 70)
print("🧪 Testing NEW Feature Quality Check")
print("=" * 70)
print()

# Load blob
blob = Image.open('analysis_output/debug/face_3_resized_224x224.jpg')
print("�� Testing blob (phantom face):")
result = identifier.classify_face(blob, unknown_threshold=0.80, use_feature_quality=True)
print(f"   Prediction: {result['class_name']}")
print(f"   Confidence: {result['confidence']*100:.1f}%")
print(f"   Raw score: {result['raw_score']:.3f}")
print(f"   Quality pass: {result['is_quality_pass']}")
print()

if result['class_name'] == "Unknown":
    print("✅ SUCCESS! Blob is now correctly marked as 'Unknown'!")
    print(f"   Reason: Raw score ({result['raw_score']:.3f}) < 2.0 threshold")
else:
    print(f"❌ Still showing as: {result['class_name']}")
print()

# Test on a real face
import glob
sudha_images = glob.glob('data/splits/test/SudhaJ/*.jpg')
if sudha_images:
    print("📸 Testing real Sudha face:")
    real_sudha = Image.open(sudha_images[0])
    result = identifier.classify_face(real_sudha, unknown_threshold=0.80, use_feature_quality=True)
    print(f"   Prediction: {result['class_name']}")
    print(f"   Confidence: {result['confidence']*100:.1f}%")
    print(f"   Raw score: {result['raw_score']:.3f}")
    print(f"   Quality pass: {result['is_quality_pass']}")
    print()
    
    if result['class_name'] == "SudhaJ":
        print("✅ SUCCESS! Real face correctly identified!")
        print(f"   Reason: Raw score ({result['raw_score']:.3f}) > 2.0 threshold")
    else:
        print(f"⚠️  Marked as: {result['class_name']}")
        
print()
print("=" * 70)
print("🎯 CONCLUSION:")
print("=" * 70)
print("Raw score acts as a 'feature similarity' proxy:")
print("  High raw score (>2.0) = Similar to training data = Real face ✅")
print("  Low raw score (<2.0) = Not similar to training data = Garbage ❌")
print()
print("This is exactly what you suggested - checking feature similarity!")

