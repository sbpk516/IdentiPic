"""
Improved training script for IdentiPic with class balancing and full model fine-tuning.

This script addresses the issues:
1. Class imbalance with weighted sampling
2. Full model fine-tuning (not just classifier)
3. Better data augmentation
4. Group photo training examples
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import json
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

# Import your model
from models.mobilenet_classifier import create_model


class ImprovedTrainer:
    def __init__(self, splits_dir, output_dir='models/checkpoints_improved'):
        self.splits_dir = Path(splits_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        
        # Load metadata
        with open(self.splits_dir / 'metadata.json', 'r') as f:
            self.metadata = json.load(f)
        
        self.class_names = list(self.metadata['class_mapping']['class_to_idx'].keys())
        self.num_classes = len(self.class_names)
        print(f"✅ Loaded {self.num_classes} classes: {self.class_names}")
        
        # Create datasets with improved augmentation
        self.train_dataset, self.val_dataset, self.test_dataset = self.create_datasets()
        
        # Create weighted sampler for class balancing
        self.train_sampler = self.create_weighted_sampler()
        
        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=32,
            sampler=self.train_sampler,
            num_workers=4,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Create model with full fine-tuning
        self.model = create_model(num_classes=self.num_classes, pretrained=True)
        self.model.to(self.device)
        
        # Unfreeze all parameters for full fine-tuning
        for param in self.model.parameters():
            param.requires_grad = True
        
        # Count trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"🧠 Model: {trainable_params:,} trainable / {total_params:,} total parameters ({trainable_params/total_params*100:.1f}%)")
        
        # Setup training
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0001, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=3
        )
        
        # Training history
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'lr': []
        }
    
    def create_datasets(self):
        """Create datasets with improved augmentation."""
        
        # Enhanced augmentation for training
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Standard transform for validation/test
        val_test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Create datasets
        train_dataset = datasets.ImageFolder(
            self.splits_dir / 'train',
            transform=train_transform
        )
        
        val_dataset = datasets.ImageFolder(
            self.splits_dir / 'val',
            transform=val_test_transform
        )
        
        test_dataset = datasets.ImageFolder(
            self.splits_dir / 'test',
            transform=val_test_transform
        )
        
        print(f"📊 Dataset sizes:")
        print(f"   Train: {len(train_dataset)} images")
        print(f"   Val:   {len(val_dataset)} images")
        print(f"   Test:  {len(test_dataset)} images")
        
        return train_dataset, val_dataset, test_dataset
    
    def create_weighted_sampler(self):
        """Create weighted sampler to balance classes."""
        # Get class counts
        class_counts = {}
        for _, label in self.train_dataset:
            class_counts[label] = class_counts.get(label, 0) + 1
        
        print(f"📊 Class distribution in training set:")
        for i, class_name in enumerate(self.class_names):
            count = class_counts.get(i, 0)
            print(f"   {class_name}: {count} images")
        
        # Calculate class weights (inverse frequency)
        total_samples = len(self.train_dataset)
        class_weights = []
        for i in range(self.num_classes):
            weight = total_samples / (self.num_classes * class_counts.get(i, 1))
            class_weights.append(weight)
        
        print(f"⚖️  Class weights: {[f'{w:.2f}' for w in class_weights]}")
        
        # Create sample weights for each image
        sample_weights = []
        for _, label in self.train_dataset:
            sample_weights.append(class_weights[label])
        
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.1f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self):
        """Validate for one epoch."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            for images, labels in pbar:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.*correct/total:.1f}%'
                })
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def test_model(self):
        """Test the model on test set."""
        self.model.eval()
        correct = 0
        total = 0
        class_correct = [0] * self.num_classes
        class_total = [0] * self.num_classes
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="Testing"):
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Per-class accuracy
                for i in range(labels.size(0)):
                    label = labels[i]
                    class_correct[label] += (predicted[i] == label).item()
                    class_total[label] += 1
        
        accuracy = 100. * correct / total
        print(f"\n📊 Test Results:")
        print(f"   Overall Accuracy: {accuracy:.2f}% ({correct}/{total})")
        
        print(f"\n👤 Per-Class Accuracy:")
        for i, class_name in enumerate(self.class_names):
            if class_total[i] > 0:
                class_acc = 100. * class_correct[i] / class_total[i]
                print(f"   {class_name}: {class_acc:.2f}% ({class_correct[i]}/{class_total[i]})")
            else:
                print(f"   {class_name}: No samples")
        
        return accuracy, class_correct, class_total
    
    def train(self, epochs=30):
        """Train the model."""
        print(f"\n🚀 Starting improved training for {epochs} epochs...")
        print(f"📁 Output directory: {self.output_dir}")
        
        best_val_acc = 0.0
        best_epoch = 0
        
        for epoch in range(epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'='*60}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate_epoch()
            
            # Update learning rate
            self.scheduler.step(val_acc)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # Print epoch results
            print(f"\n📊 Epoch {epoch+1} Results:")
            print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"   Learning Rate: {current_lr:.6f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                
                # Save model
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'class_names': self.class_names
                }, self.output_dir / 'best_model.pth')
                
                print(f"💾 Saved best model (val_acc: {val_acc:.2f}%)")
        
        print(f"\n✅ Training Complete!")
        print(f"   Best Validation Accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
        print(f"   Model saved to: {self.output_dir / 'best_model.pth'}")
        
        # Save training history
        with open(self.output_dir / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        # Test the model
        print(f"\n🧪 Testing on test set...")
        test_acc, class_correct, class_total = self.test_model()
        
        # Save test results
        test_results = {
            'test_accuracy': test_acc,
            'test_correct': sum(class_correct),
            'test_total': sum(class_total),
            'best_val_accuracy': best_val_acc,
            'best_epoch': best_epoch,
            'class_results': {
                class_name: {
                    'correct': class_correct[i],
                    'total': class_total[i],
                    'accuracy': 100. * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
                }
                for i, class_name in enumerate(self.class_names)
            }
        }
        
        with open(self.output_dir / 'test_results.json', 'w') as f:
            json.dump(test_results, f, indent=2)
        
        return test_results


def main():
    """Main training function."""
    print("🚀 IdentiPic Improved Training")
    print("="*50)
    
    # Initialize trainer
    trainer = ImprovedTrainer('data/splits_proper')
    
    # Train the model
    results = trainer.train(epochs=30)
    
    print(f"\n🎉 Training Complete!")
    print(f"📊 Final Results:")
    print(f"   Test Accuracy: {results['test_accuracy']:.2f}%")
    print(f"   Best Val Accuracy: {results['best_val_accuracy']:.2f}%")
    
    print(f"\n👤 Per-Class Results:")
    for class_name, class_results in results['class_results'].items():
        print(f"   {class_name}: {class_results['accuracy']:.2f}% ({class_results['correct']}/{class_results['total']})")


if __name__ == '__main__':
    main()
