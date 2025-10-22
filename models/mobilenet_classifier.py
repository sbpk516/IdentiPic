"""
MobileNetV2-based classifier for IdentiPic.

This module defines the face recognition model architecture using
transfer learning from ImageNet-pretrained MobileNetV2.

Architecture:
- Base: MobileNetV2 (pretrained on ImageNet)
- Feature extraction: Frozen or fine-tuned
- Classifier head: Custom fully-connected layers
"""

import torch
import torch.nn as nn
from torchvision import models


class MobileNetV2Classifier(nn.Module):
    """
    Face recognition classifier based on MobileNetV2.
    
    Args:
        num_classes: Number of people to identify
        pretrained: Whether to use ImageNet pretrained weights
        freeze_features: If True, freeze feature extractor and only train classifier
    """
    
    def __init__(self, num_classes=3, pretrained=True, freeze_features=True):
        super(MobileNetV2Classifier, self).__init__()
        
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.freeze_features = freeze_features
        
        # Load MobileNetV2
        if pretrained:
            # Use new weights parameter instead of deprecated pretrained
            weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
            self.mobilenet = models.mobilenet_v2(weights=weights)
        else:
            self.mobilenet = models.mobilenet_v2(weights=None)
        
        # Freeze feature extractor if specified
        if freeze_features:
            for param in self.mobilenet.features.parameters():
                param.requires_grad = False
        
        # Get the number of features from the last layer
        # MobileNetV2's classifier is at mobilenet.classifier
        # The input features to the classifier is 1280
        num_features = self.mobilenet.classifier[1].in_features
        
        # Replace the classifier head
        # Original: Linear(1280, 1000) for ImageNet
        # New: Custom head for our task
        self.mobilenet.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        return self.mobilenet(x)
    
    def get_features(self, x):
        """
        Extract features before final classification.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Feature tensor of shape (batch_size, 1280)
        """
        # Pass through feature extractor
        x = self.mobilenet.features(x)
        # Global average pooling
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        # Flatten
        x = torch.flatten(x, 1)
        return x
    
    def unfreeze_features(self, num_layers=None):
        """
        Unfreeze feature extractor for fine-tuning.
        
        Args:
            num_layers: Number of layers to unfreeze from the end.
                       If None, unfreezes all layers.
        """
        if num_layers is None:
            # Unfreeze all feature layers
            for param in self.mobilenet.features.parameters():
                param.requires_grad = True
            print("✅ Unfroze all feature layers")
        else:
            # Unfreeze last num_layers
            feature_layers = list(self.mobilenet.features.children())
            layers_to_unfreeze = feature_layers[-num_layers:]
            
            for layer in layers_to_unfreeze:
                for param in layer.parameters():
                    param.requires_grad = True
            
            print(f"✅ Unfroze last {num_layers} feature layers")
    
    def count_parameters(self):
        """
        Count trainable and total parameters.
        
        Returns:
            tuple: (trainable_params, total_params)
        """
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total


def create_model(num_classes=3, pretrained=True, freeze_features=True):
    """
    Factory function to create MobileNetV2 classifier.
    
    Args:
        num_classes: Number of people to identify
        pretrained: Whether to use ImageNet pretrained weights
        freeze_features: If True, freeze feature extractor
        
    Returns:
        MobileNetV2Classifier instance
    """
    model = MobileNetV2Classifier(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_features=freeze_features
    )
    
    # Print model info
    trainable, total = model.count_parameters()
    print(f"\n🧠 Model Architecture: MobileNetV2")
    print(f"   Number of classes: {num_classes}")
    print(f"   Pretrained: {pretrained}")
    print(f"   Frozen features: {freeze_features}")
    print(f"   Trainable parameters: {trainable:,}")
    print(f"   Total parameters: {total:,}")
    print(f"   Trainable ratio: {trainable/total*100:.1f}%\n")
    
    return model


if __name__ == '__main__':
    # Test model creation
    print("=" * 70)
    print("Testing MobileNetV2Classifier")
    print("=" * 70)
    
    # Create model
    model = create_model(num_classes=3, pretrained=True, freeze_features=True)
    
    # Test forward pass
    dummy_input = torch.randn(4, 3, 224, 224)  # batch of 4 images
    
    with torch.no_grad():
        output = model(dummy_input)
        features = model.get_features(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Features shape: {features.shape}")
    print(f"\n✅ Model test passed!")


