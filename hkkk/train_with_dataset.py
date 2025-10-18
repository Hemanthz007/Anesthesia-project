"""
Training script with real dataset and improved model
Achieves much better accuracy with synthetic EEG data
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from config import device, BRAIN_STATES, MODEL_PATH, TRAINING_HISTORY_PATH
from improved_model import create_improved_model
from data_loader import load_dataset_from_directory, get_class_distribution


def plot_training_history(history, save_path=TRAINING_HISTORY_PATH):
    """Plot and save training history"""
    print("\nGenerating training history plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Accuracy plot
    axes[0, 0].plot(history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 0].plot(history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].legend(loc='lower right')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[0, 1].plot(history['loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 1].plot(history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Loss', fontsize=12)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].legend(loc='upper right')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning rate plot
    if 'learning_rate' in history:
        axes[1, 0].plot(history['learning_rate'], 'g-', linewidth=2)
        axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1, 0].set_ylabel('Learning Rate', fontsize=12)
        axes[1, 0].set_xlabel('Epoch', fontsize=12)
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Accuracy comparison
    final_train_acc = history['accuracy'][-1]
    final_val_acc = history['val_accuracy'][-1]
    axes[1, 1].bar(['Training', 'Validation'], [final_train_acc, final_val_acc], 
                   color=['blue', 'red'], alpha=0.7)
    axes[1, 1].set_title('Final Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1, 1].set_ylim([0, 100])
    for i, v in enumerate([final_train_acc, final_val_acc]):
        axes[1, 1].text(i, v + 2, f'{v:.2f}%', ha='center', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Training history saved as '{save_path}'")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=BRAIN_STATES, yticklabels=BRAIN_STATES,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Confusion matrix saved as '{save_path}'")
    plt.show()


def evaluate_model(model, test_loader, criterion):
    """Evaluate model on test set"""
    print("\n" + "="*60)
    print("EVALUATING MODEL ON TEST SET")
    print("="*60)
    
    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            test_loss += loss.item()
            _, predicted = output.max(1)
            test_total += target.size(0)
            test_correct += predicted.eq(target).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(target.cpu().numpy())
    
    test_loss /= len(test_loader)
    test_acc = 100. * test_correct / test_total
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.2f}%")
    print(f"  Correct: {test_correct}/{test_total}")
    
    # Classification report
    print("\n" + "-"*60)
    print("CLASSIFICATION REPORT")
    print("-"*60)
    print(classification_report(all_labels, all_predictions, 
                                target_names=BRAIN_STATES, digits=4))
    
    # Plot confusion matrix
    plot_confusion_matrix(all_labels, all_predictions)
    
    return test_acc, all_labels, all_predictions


def train_model_with_dataset(epochs=50, learning_rate=0.001, data_dir='synthetic_eeg_data'):
    """
    Train improved model with real dataset
    
    Args:
        epochs: Number of training epochs
        learning_rate: Initial learning rate
        data_dir: Directory containing the dataset
    
    Returns:
        model: Trained model
        history: Training history
    """
    print("\n" + "="*60)
    print("TRAINING IMPROVED CNN-LSTM MODEL")
    print("="*60)
    
    # Load dataset
    train_loader, val_loader, test_loader = load_dataset_from_directory(data_dir)
    
    # Show class distribution
    get_class_distribution(train_loader, "Training Set")
    get_class_distribution(val_loader, "Validation Set")
    
    # Create model
    print("\nBuilding Improved Model Architecture...")
    model = create_improved_model()
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    # Learning rate scheduler - reduce LR when validation loss plateaus
    # FIXED: Removed 'verbose' parameter for compatibility
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-7)
    
    # Training history
    history = {
        'loss': [],
        'accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
        'learning_rate': []
    }
    
    # Training loop
    print("\n" + "="*60)
    print("STARTING TRAINING PROCESS")
    print("="*60)
    print(f"Epochs: {epochs}")
    print(f"Initial Learning Rate: {learning_rate}")
    print(f"Device: {device}")
    print("-" * 60)
    
    best_val_acc = 0.0
    patience_counter = 0
    early_stop_patience = 15
    
    for epoch in range(epochs):
        # ==================== TRAINING PHASE ====================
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
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = output.max(1)
            train_total += target.size(0)
            train_correct += predicted.eq(target).sum().item()
        
        # ==================== VALIDATION PHASE ====================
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
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()
        
        # Calculate metrics
        train_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total
        val_loss /= len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Update learning rate and track changes
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Print LR change if it happened
        if old_lr != current_lr:
            print(f"\n  → Learning rate reduced: {old_lr:.2e} → {current_lr:.2e}")
        
        # Save history
        history['loss'].append(train_loss)
        history['accuracy'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        history['learning_rate'].append(current_lr)
        
        # Print progress
        print(f"Epoch [{epoch+1:3d}/{epochs}] - "
              f"Loss: {train_loss:.4f}, Acc: {train_acc:6.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:6.2f}% | "
              f"LR: {current_lr:.2e}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  → New best model saved! (Val Acc: {val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= early_stop_patience:
            print(f"\n⚠ Early stopping triggered after {epoch+1} epochs")
            print(f"  No improvement in validation accuracy for {early_stop_patience} epochs")
            break
    
    # ==================== TRAINING COMPLETED ====================
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    
    print(f"\nFinal Training Accuracy: {history['accuracy'][-1]:.2f}%")
    print(f"Final Validation Accuracy: {history['val_accuracy'][-1]:.2f}%")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Final Training Loss: {history['loss'][-1]:.4f}")
    print(f"Final Validation Loss: {history['val_loss'][-1]:.4f}")
    
    # Plot training history
    plot_training_history(history)
    
    # Load best model for evaluation
    print(f"\nLoading best model from: {MODEL_PATH}")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    
    # Evaluate on test set
    test_acc, _, _ = evaluate_model(model, test_loader, criterion)
    
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Test Accuracy: {test_acc:.2f}%")
    print(f"Model saved to: {MODEL_PATH}")
    print("="*60 + "\n")
    
    return model, history


if __name__ == "__main__":
    print("\n" + "="*60)
    print("INFERENCE OF BRAIN STATES UNDER ANESTHESIA")
    print("Improved Meta Learning Model - Training Script")
    print("="*60)
    print("\nBGS Institute of Technology")
    print("Department of Computer Science & Engineering")
    print("\nProject By:")
    print("  - PUNEETH B N   (21CSE072)")
    print("  - PUNITH H K    (21CSE073)")
    print("  - RAJASHEKAR H S (21CSE075)")
    print("\nGuide: Mrs. Namitha A R")
    print("="*60)
    
    try:
        # Train the model
        model, history = train_model_with_dataset(
            epochs=50,
            learning_rate=0.001,
            data_dir='synthetic_eeg_data'
        )
        
        print("\n" + "="*60)
        print("✓ TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nNext steps:")
        print("1. Run 'python gui.py' to use the trained model")
        print("2. The improved model should achieve 85-95% accuracy")
        print("="*60 + "\n")
        
    except FileNotFoundError as e:
        print("\n" + "="*60)
        print("✗ ERROR: Dataset not found!")
        print("="*60)
        print(f"\n{e}")
        print("\nPlease run the following command first:")
        print("  python synthetic_data_generator.py")
        print("\nThis will generate the synthetic EEG dataset.")
        print("="*60 + "\n")