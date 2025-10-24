"""Test MTCNN detection only (no classification)"""
from PIL import Image
import torch
from facenet_pytorch import MTCNN

# Initialize MTCNN
mtcnn = MTCNN(keep_all=True, device=torch.device('cpu'), post_process=False)

# Load image
image = Image.open('data/test_photo.jpg').convert('RGB')
print(f"Image size: {image.size}")
print()

# Detect faces (NO CLASSIFICATION!)
boxes, probs = mtcnn.detect(image)

print(f"MTCNN detected {len(boxes)} faces:")
print()

for i, (box, prob) in enumerate(zip(boxes, probs), 1):
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    print(f"Face {i}:")
    print(f"  Location: ({int(x1)}, {int(y1)}, {int(x2)}, {int(y2)})")
    print(f"  Size: {int(width)}x{int(height)} pixels")
    print(f"  MTCNN Confidence: {prob*100:.1f}%")
    print()

print("Note: This is PURE MTCNN detection - no classifier involved!")
print("MTCNN found these faces BEFORE any classification happened.")
