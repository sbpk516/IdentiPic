"""
Data loading utilities for IdentiPic.

This module provides PyTorch DataLoaders for train/val/test splits
with appropriate transformations.
"""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
import json


# ImageNet normalization values (used by pretrained MobileNetV2)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(augment=True):
    """
    Get image transformations for training and validation.
    
    Args:
        augment: If True, apply data augmentation (for training)
        
    Returns:
        torchvision.transforms.Compose object
    """
    if augment:
        # Training transformations with augmentation
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        # Validation/test transformations without augmentation
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    
    return transform


def load_class_mapping(splits_dir):
    """
    Load class mapping from metadata file.
    
    Args:
        splits_dir: Path to splits directory
        
    Returns:
        dict: Class mapping information
    """
    metadata_file = Path(splits_dir) / 'metadata.json'
    
    if not metadata_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
    
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)
    
    return metadata['class_mapping']


def create_dataloaders(
    splits_dir='data/splits',
    batch_size=32,
    num_workers=4,
    pin_memory=True
):
    """
    Create PyTorch DataLoaders for train/val/test splits.
    
    Args:
        splits_dir: Path to splits directory
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory (faster GPU transfer)
        
    Returns:
        tuple: (train_loader, val_loader, test_loader, class_mapping)
    """
    splits_dir = Path(splits_dir)
    
    # Check splits exist
    for split in ['train', 'val', 'test']:
        split_path = splits_dir / split
        if not split_path.exists():
            raise FileNotFoundError(f"Split directory not found: {split_path}")
    
    # Load class mapping
    class_mapping = load_class_mapping(splits_dir)
    
    # Get transformations
    train_transform = get_transforms(augment=True)
    val_test_transform = get_transforms(augment=False)
    
    # Create datasets
    train_dataset = datasets.ImageFolder(
        root=splits_dir / 'train',
        transform=train_transform
    )
    
    val_dataset = datasets.ImageFolder(
        root=splits_dir / 'val',
        transform=val_test_transform
    )
    
    test_dataset = datasets.ImageFolder(
        root=splits_dir / 'test',
        transform=val_test_transform
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    # Print dataset info
    print("\n📊 Dataset Information:")
    print(f"   Train: {len(train_dataset)} images ({len(train_loader)} batches)")
    print(f"   Val:   {len(val_dataset)} images ({len(val_loader)} batches)")
    print(f"   Test:  {len(test_dataset)} images ({len(test_loader)} batches)")
    print(f"   Batch size: {batch_size}")
    print(f"   Num workers: {num_workers}")
    print()
    print("🏷️  Classes:")
    for idx, name in class_mapping['idx_to_class'].items():
        print(f"   {idx}: {name}")
    print()
    
    return train_loader, val_loader, test_loader, class_mapping


if __name__ == '__main__':
    # Test dataloader creation
    print("=" * 70)
    print("Testing DataLoader Creation")
    print("=" * 70)
    
    try:
        train_loader, val_loader, test_loader, class_mapping = create_dataloaders(
            splits_dir='data/splits',
            batch_size=16,
            num_workers=0  # Use 0 for testing
        )
        
        # Get a batch
        images, labels = next(iter(train_loader))
        
        print(f"Sample batch:")
        print(f"   Images shape: {images.shape}")
        print(f"   Labels shape: {labels.shape}")
        print(f"   Labels: {labels.tolist()}")
        print(f"\n✅ DataLoader test passed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")


