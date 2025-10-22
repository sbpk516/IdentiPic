"""
Training script for IdentiPic face recognition model.

This script trains a MobileNetV2-based classifier to identify family members
from photos.

Usage:
    python train.py [--epochs 20] [--batch-size 32] [--lr 0.001]
"""

import os
import sys
import argparse
import json
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from models.mobilenet_classifier import create_model
from utils.dataloader import create_dataloaders


class Trainer:
    """Training manager for IdentiPic model."""
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        output_dir='models/checkpoints',
        scheduler=None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.output_dir = Path(output_dir)
        self.scheduler = scheduler
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_epoch = 0
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]", ncols=100)
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{100. * correct / total:.2f}%"
            })
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, epoch):
        """Validate model."""
        self.model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]  ", ncols=100)
        
        with torch.no_grad():
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Statistics
                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'acc': f"{100. * correct / total:.2f}%"
                })
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }
        
        # Save latest checkpoint
        latest_path = self.output_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, latest_path)
        
        # Save best model
        if is_best:
            best_path = self.output_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"   💾 Saved best model (acc: {self.best_val_acc:.2f}%)")
    
    def train(self, num_epochs):
        """Main training loop."""
        print("=" * 80)
        print("🚀 Starting Training")
        print("=" * 80)
        print(f"   Device: {self.device}")
        print(f"   Epochs: {num_epochs}")
        print(f"   Output: {self.output_dir}")
        print()
        
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate(epoch)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['lr'].append(current_lr)
            
            # Step scheduler
            if self.scheduler is not None:
                self.scheduler.step(val_loss)
            
            # Print epoch summary
            print(f"\n   Epoch {epoch}/{num_epochs}")
            print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"   LR: {current_lr:.6f}")
            
            # Save best model
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
            
            self.save_checkpoint(epoch, is_best=is_best)
            print()
        
        # Training complete
        elapsed_time = time.time() - start_time
        
        print("=" * 80)
        print("✅ Training Complete!")
        print("=" * 80)
        print(f"   Total time: {elapsed_time/60:.2f} minutes")
        print(f"   Best validation accuracy: {self.best_val_acc:.2f}% (epoch {self.best_epoch})")
        print(f"   Model saved to: {self.output_dir / 'best_model.pth'}")
        print()
        
        # Save training history
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"   Training history saved to: {history_path}")
        print()


def main():
    """Main training function."""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Train IdentiPic face recognition model')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--splits-dir', type=str, default='data/splits', help='Path to splits directory')
    parser.add_argument('--output-dir', type=str, default='models/checkpoints', help='Output directory')
    parser.add_argument('--unfreeze', action='store_true', help='Unfreeze feature extractor for fine-tuning')
    
    args = parser.parse_args()
    
    print()
    print("=" * 80)
    print("🎯 IdentiPic Training")
    print("=" * 80)
    print()
    print("📋 Configuration:")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Learning rate: {args.lr}")
    print(f"   Num workers: {args.num_workers}")
    print(f"   Splits directory: {args.splits_dir}")
    print(f"   Output directory: {args.output_dir}")
    print(f"   Fine-tune features: {args.unfreeze}")
    print()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # Create dataloaders
    print("📂 Loading Data...")
    train_loader, val_loader, test_loader, class_mapping = create_dataloaders(
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    num_classes = class_mapping['num_classes']
    
    # Create model
    print("🧠 Creating Model...")
    model = create_model(
        num_classes=num_classes,
        pretrained=True,
        freeze_features=(not args.unfreeze)
    )
    
    model = model.to(device)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Learning rate scheduler (reduce on plateau)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=3
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        output_dir=args.output_dir,
        scheduler=scheduler
    )
    
    # Train
    trainer.train(num_epochs=args.epochs)
    
    # Test final model
    print("🧪 Testing on Test Set...")
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing", ncols=100):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    test_acc = 100. * correct / total
    
    print(f"\n📊 Test Set Results:")
    print(f"   Accuracy: {test_acc:.2f}%")
    print(f"   Correct: {correct}/{total}")
    print()
    
    # Save test results
    results = {
        'test_accuracy': test_acc,
        'test_correct': correct,
        'test_total': total,
        'best_val_accuracy': trainer.best_val_acc,
        'best_epoch': trainer.best_epoch,
        'config': vars(args)
    }
    
    results_path = Path(args.output_dir) / 'test_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"💾 Results saved to: {results_path}")
    print()
    print("=" * 80)
    print("🎉 All Done!")
    print("=" * 80)
    print()


if __name__ == '__main__':
    main()

