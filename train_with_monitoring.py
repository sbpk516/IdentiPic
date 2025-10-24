#!/usr/bin/env python3
"""
Enhanced training script with 30-second progress monitoring
"""

import os
import sys
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
import numpy as np
from datetime import datetime
import threading
import psutil

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.mobilenet_classifier import MobileNetV2Classifier
from utils.dataloader import create_dataloaders
from torchvision import datasets

class TrainingMonitor:
    def __init__(self, training_script):
        self.training_script = training_script
        self.status_file = "training_status.txt"
        self.log_file = "training_logs.txt"
        self.start_time = time.time()
        self.monitoring = True
        
    def start_monitoring(self):
        """Start background monitoring thread"""
        monitor_thread = threading.Thread(target=self._monitor_training)
        monitor_thread.daemon = True
        monitor_thread.start()
        
    def _monitor_training(self):
        """Monitor training progress every 30 seconds"""
        while self.monitoring:
            try:
                self._update_status()
                time.sleep(30)  # Update every 30 seconds
            except Exception as e:
                self._log_error(f"Monitoring error: {e}")
                
    def _update_status(self):
        """Update training status file"""
        try:
            # Get system info
            cpu_percent = psutil.cpu_percent()
            memory = psutil.virtual_memory()
            
            # Get training progress from the training script
            progress_info = self.training_script.get_progress_info()
            
            status = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_time": f"{int((time.time() - self.start_time) / 60)}m {int((time.time() - self.start_time) % 60)}s",
                "system": {
                    "cpu_percent": f"{cpu_percent:.1f}%",
                    "memory_percent": f"{memory.percent:.1f}%"
                },
                "training": progress_info
            }
            
            # Write status file
            with open(self.status_file, 'w') as f:
                f.write(f"🔄 Training Progress - {status['timestamp']}\n")
                f.write(f"⏱️  Elapsed: {status['elapsed_time']}\n")
                f.write(f"💻 CPU: {status['system']['cpu_percent']} | RAM: {status['system']['memory_percent']}\n")
                f.write(f"📊 Training: {status['training']}\n")
                f.write(f"🔄 Next update in 30 seconds...\n")
                
            # Log to file
            self._log_progress(status)
            
        except Exception as e:
            self._log_error(f"Status update error: {e}")
            
    def _log_progress(self, status):
        """Log progress to file"""
        with open(self.log_file, 'a') as f:
            f.write(f"{status['timestamp']} - {status['training']}\n")
            
    def _log_error(self, error_msg):
        """Log error to file"""
        with open(self.log_file, 'a') as f:
            f.write(f"ERROR: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {error_msg}\n")
            
    def stop_monitoring(self):
        """Stop monitoring"""
        self.monitoring = False

class EnhancedTrainingScript:
    def __init__(self):
        self.current_epoch = 0
        self.total_epochs = 0
        self.current_loss = 0.0
        self.current_acc = 0.0
        self.val_loss = 0.0
        self.val_acc = 0.0
        self.best_val_acc = 0.0
        
    def get_progress_info(self):
        """Get current training progress info"""
        if self.total_epochs == 0:
            return "Initializing..."
            
        progress_pct = (self.current_epoch / self.total_epochs) * 100
        return f"Epoch {self.current_epoch}/{self.total_epochs} ({progress_pct:.1f}%) | Loss: {self.current_loss:.4f} | Acc: {self.current_acc:.1f}% | Val: {self.val_acc:.1f}%"
        
    def train_model(self):
        """Enhanced training with monitoring"""
        print("🚀 Starting Enhanced Training with 30-Second Monitoring")
        print("=" * 60)
        
        # Initialize monitoring
        monitor = TrainingMonitor(self)
        monitor.start_monitoring()
        
        try:
            # Load metadata
            with open('data/splits_proper/metadata.json', 'r') as f:
                metadata = json.load(f)
            
            print(f"📊 Dataset Info:")
            print(f"   Classes: {list(metadata['class_mapping']['class_to_idx'].keys())}")
            print(f"   Note: {metadata.get('note', 'No additional info')}")
            
            # Setup device
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"🖥️  Device: {device}")
            
            # Data transforms
            train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            val_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            # Load datasets using ImageFolder
            train_dataset = datasets.ImageFolder('data/splits_proper/train', transform=train_transform)
            val_dataset = datasets.ImageFolder('data/splits_proper/val', transform=val_transform)
            
            # Calculate class weights for balancing
            class_counts = {}
            for _, label in train_dataset:
                class_name = train_dataset.classes[label]
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            print(f"📈 Class Distribution: {class_counts}")
            
            # Calculate weights (inverse frequency)
            total_samples = sum(class_counts.values())
            class_weights = {}
            for class_name, count in class_counts.items():
                class_weights[class_name] = total_samples / (len(class_counts) * count)
            
            # Create weighted sampler
            sample_weights = []
            for _, label in train_dataset:
                class_name = train_dataset.classes[label]
                sample_weights.append(class_weights[class_name])
            
            sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
            
            # Data loaders
            train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler, num_workers=2)
            val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2)
            
            # Model setup
            self.total_epochs = 50
            model = MobileNetV2Classifier(num_classes=len(train_dataset.classes))
            model = model.to(device)
            
            # Loss and optimizer
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
            
            # Training loop
            best_val_acc = 0.0
            training_history = {
                'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []
            }
            
            print(f"\n🎯 Starting Training for {self.total_epochs} epochs...")
            print("📊 Progress updates every 30 seconds in training_status.txt")
            print("=" * 60)
            
            for epoch in range(self.total_epochs):
                self.current_epoch = epoch + 1
                
                # Training phase
                model.train()
                train_loss = 0.0
                train_correct = 0
                train_total = 0
                
                for batch_idx, (data, target) in enumerate(train_loader):
                    data, target = data.to(device), target.to(device)
                    
                    optimizer.zero_grad()
                    output = model(data)
                    loss = criterion(output, target)
                    loss.backward()
                    optimizer.step()
                    
                    train_loss += loss.item()
                    _, predicted = torch.max(output.data, 1)
                    train_total += target.size(0)
                    train_correct += (predicted == target).sum().item()
                
                # Validation phase
                model.eval()
                val_loss = 0.0
                val_correct = 0
                val_total = 0
                
                with torch.no_grad():
                    for data, target in val_loader:
                        data, target = data.to(device), target.to(device)
                        output = model(data)
                        loss = criterion(output, target)
                        
                        val_loss += loss.item()
                        _, predicted = torch.max(output.data, 1)
                        val_total += target.size(0)
                        val_correct += (predicted == target).sum().item()
                
                # Calculate metrics
                avg_train_loss = train_loss / len(train_loader)
                avg_val_loss = val_loss / len(val_loader)
                train_acc = 100.0 * train_correct / train_total
                val_acc = 100.0 * val_correct / val_total
                
                # Update progress info
                self.current_loss = avg_train_loss
                self.current_acc = train_acc
                self.val_loss = avg_val_loss
                self.val_acc = val_acc
                
                # Update history
                training_history['train_loss'].append(avg_train_loss)
                training_history['train_acc'].append(train_acc)
                training_history['val_loss'].append(avg_val_loss)
                training_history['val_acc'].append(val_acc)
                training_history['lr'].append(optimizer.param_groups[0]['lr'])
                
                # Learning rate scheduling
                scheduler.step(val_acc)
                
                # Save best model
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    self.best_val_acc = best_val_acc
                    torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_acc': val_acc,
                        'training_history': training_history
                    }, 'models/checkpoints/best_model.pth')
                
                # Save latest checkpoint
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'training_history': training_history
                }, 'models/checkpoints/latest_checkpoint.pth')
                
                # Print progress every 5 epochs
                if (epoch + 1) % 5 == 0:
                    print(f"Epoch {epoch + 1}/{self.total_epochs}: "
                          f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                          f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save final results
            with open('models/checkpoints/training_history.json', 'w') as f:
                json.dump(training_history, f, indent=2)
            
            # Test results
            test_dataset = datasets.ImageFolder('data/splits_proper/test', transform=val_transform)
            test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2)
            
            model.eval()
            test_correct = 0
            test_total = 0
            
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    output = model(data)
                    _, predicted = torch.max(output.data, 1)
                    test_total += target.size(0)
                    test_correct += (predicted == target).sum().item()
            
            test_acc = 100.0 * test_correct / test_total
            
            # Save test results
            test_results = {
                'test_accuracy': test_acc,
                'best_val_accuracy': best_val_acc,
                'total_epochs': self.total_epochs,
                'final_train_acc': train_acc,
                'final_val_acc': val_acc,
                'timestamp': datetime.now().isoformat()
            }
            
            with open('models/checkpoints/test_results.json', 'w') as f:
                json.dump(test_results, f, indent=2)
            
            print(f"\n🎉 Training Complete!")
            print(f"📊 Final Results:")
            print(f"   Best Val Acc: {best_val_acc:.2f}%")
            print(f"   Test Acc: {test_acc:.2f}%")
            print(f"   Training logs: training_logs.txt")
            print(f"   Status file: training_status.txt")
            
        except Exception as e:
            print(f"❌ Training Error: {e}")
            with open('training_logs.txt', 'a') as f:
                f.write(f"ERROR: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {e}\n")
        finally:
            monitor.stop_monitoring()

if __name__ == "__main__":
    trainer = EnhancedTrainingScript()
    trainer.train_model()
