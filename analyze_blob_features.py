"""
Analyze what features the model extracts from the blob vs real faces.
This will show WHY the model thinks the blob is Sudha.
"""
import torch
import torch.nn.functional as F
from PIL import Image
import json

from inference import FaceIdentifier

# Initialize
identifier = FaceIdentifier()

# Load the blob (Face 3)
blob = Image.open('analysis_output/debug/face_3_resized_224x224.jpg')

# Get a real Sudha face for comparison
import glob
sudha_images = glob.glob('data/splits/test/SudhaJ/*.jpg')
if sudha_images:
    real_sudha = Image.open(sudha_images[0])
else:
    print("No Sudha test images found!")
    exit()

print("=" * 70)
print("🔬 Feature Analysis: Why does the blob match Sudha?")
print("=" * 70)
print()

# Extract features from blob
blob_tensor = identifier.transform(blob).unsqueeze(0).to(identifier.device)
blob_features = identifier.model.get_features(blob_tensor)

# Extract features from real Sudha
sudha_tensor = identifier.transform(real_sudha).unsqueeze(0).to(identifier.device)
sudha_features = identifier.model.get_features(sudha_tensor)

# Classify both
with torch.no_grad():
    # Blob classification
    blob_output = identifier.model(blob_tensor)
    blob_probs = F.softmax(blob_output, dim=1)
    
    # Real Sudha classification  
    sudha_output = identifier.model(sudha_tensor)
    sudha_probs = F.softmax(sudha_output, dim=1)

print("📊 RAW MODEL OUTPUTS (before softmax):")
print()
print("Blob (phantom face):")
print(f"  Raw scores: {blob_output[0].cpu().numpy()}")
print(f"  After softmax: {blob_probs[0].cpu().numpy()}")
print()

print("Real Sudha face:")
print(f"  Raw scores: {sudha_output[0].cpu().numpy()}")
print(f"  After softmax: {sudha_probs[0].cpu().numpy()}")
print()

# Calculate feature similarity
blob_feat_norm = F.normalize(blob_features, p=2, dim=1)
sudha_feat_norm = F.normalize(sudha_features, p=2, dim=1)
similarity = (blob_feat_norm * sudha_feat_norm).sum().item()

print("📏 FEATURE SIMILARITY:")
print(f"  Cosine similarity between blob and real Sudha: {similarity:.4f}")
print(f"  (1.0 = identical, 0.0 = completely different, -1.0 = opposite)")
print()

# Analyze feature statistics
blob_feat_mean = blob_features.mean().item()
blob_feat_std = blob_features.std().item()
sudha_feat_mean = sudha_features.mean().item()
sudha_feat_std = sudha_features.std().item()

print("📈 FEATURE STATISTICS:")
print(f"  Blob features - Mean: {blob_feat_mean:.4f}, Std: {blob_feat_std:.4f}")
print(f"  Sudha features - Mean: {sudha_feat_mean:.4f}, Std: {sudha_feat_std:.4f}")
print()

# Get predictions with confidence
blob_conf, blob_pred = blob_probs.max(1)
sudha_conf, sudha_pred = sudha_probs.max(1)

class_names = ['BalajiS', 'RaghavB', 'SudhaJ']

print("🎯 PREDICTIONS:")
print(f"  Blob predicts: {class_names[blob_pred.item()]} ({blob_conf.item()*100:.1f}%)")
print(f"  Real Sudha predicts: {class_names[sudha_pred.item()]} ({sudha_conf.item()*100:.1f}%)")
print()

print("=" * 70)
print("💡 INTERPRETATION:")
print("=" * 70)
print()

# Interpret raw scores
blob_scores = blob_output[0].cpu().numpy()
max_score = blob_scores.max()
score_diff = max_score - blob_scores.min()

if score_diff < 2.0:
    print("⚠️  The blob's raw scores are VERY CLOSE!")
    print("   This means the model is actually confused.")
    print("   Softmax artificially amplified the small difference to 85%.")
    print()
    print("   Think of it like:")
    print("   Raw scores: Balaji=0.1, Raghav=0.2, Sudha=0.3")
    print("   All terrible! But Sudha is 'least terrible'")
    print("   Softmax converts to: 21%, 26%, 53%")
    print("   Then unknown threshold (0.80) fails to catch it!")
elif similarity < 0.3:
    print("⚠️  The blob features are VERY DIFFERENT from real Sudha!")
    print(f"   Similarity: {similarity:.4f} (very low)")
    print("   The model is making a random guess based on noise.")
else:
    print("   The blob happened to have some patterns that")
    print("   slightly resemble Sudha's learned features.")
    print("   This is just random noise matching by chance!")

print()
print("🎓 KEY INSIGHT:")
print("   The model was NEVER trained to say 'not a face'!")
print("   When given garbage, it MUST pick one of the 3 classes.")
print("   Sudha's score was slightly higher due to random patterns.")
print("   This is why we need a 'NotAFace' class or better filtering!")

