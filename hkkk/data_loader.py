"""
Data loader for loading actual EEG spectrogram images from disk
Supports both synthetic and real datasets
"""
import torch
import cv2
import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from config import BRAIN_STATES, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE


class EEGSpectrogramDataset(Dataset):
    """
    Custom PyTorch Dataset for loading EEG spectrogram images
    """
    
    def __init__(self, image_paths, labels, transform=None):
        """
        Args:
            image_paths: List of image file paths
            labels: List of corresponding labels
            transform: Optional transform to be applied on images
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        img = cv2.imread(img_path)
        
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        # Resize if needed
        if img.shape[:2] != (IMG_HEIGHT, IMG_WIDTH):
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Convert to PyTorch format: (H, W, C) -> (C, H, W)
        img = torch.from_numpy(img).permute(2, 0, 1)
        
        # Apply transforms if any
        if self.transform:
            img = self.transform(img)
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return img, label


def load_dataset_from_directory(data_dir='synthetic_eeg_data', test_split=0.2, val_split=0.1):
    """
    Load EEG spectrogram dataset from directory structure
    
    Expected structure:
    data_dir/
        Normal/
            image1.png
            image2.png
            ...
        Light_Sedation/
            image1.png
            ...
        ...
    
    Args:
        data_dir: Root directory containing subdirectories for each class
        test_split: Fraction of data to use for testing
        val_split: Fraction of training data to use for validation
    
    Returns:
        train_loader, val_loader, test_loader
    """
    print("\n" + "="*60)
    print("LOADING DATASET FROM DIRECTORY")
    print("="*60)
    print(f"Data directory: {data_dir}")
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}\n"
            "Please run 'python synthetic_data_generator.py' first to generate the dataset."
        )
    
    # Create label mapping
    state_to_label = {state: idx for idx, state in enumerate(BRAIN_STATES)}
    
    # Collect all image paths and labels
    all_image_paths = []
    all_labels = []
    
    for state in BRAIN_STATES:
        state_dir_name = state.replace(' ', '_')
        state_dir = os.path.join(data_dir, state_dir_name)
        
        if not os.path.exists(state_dir):
            print(f"Warning: Directory not found for state '{state}': {state_dir}")
            continue
        
        # Get all image files
        image_files = [f for f in os.listdir(state_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        print(f"Found {len(image_files)} images for: {state}")
        
        for img_file in image_files:
            img_path = os.path.join(state_dir, img_file)
            all_image_paths.append(img_path)
            all_labels.append(state_to_label[state])
    
    if len(all_image_paths) == 0:
        raise ValueError("No images found in dataset directory!")
    
    print(f"\nTotal images loaded: {len(all_image_paths)}")
    
    # Convert to numpy arrays
    all_image_paths = np.array(all_image_paths)
    all_labels = np.array(all_labels)
    
    # Split into train+val and test
    X_temp, X_test, y_temp, y_test = train_test_split(
        all_image_paths, all_labels,
        test_size=test_split,
        stratify=all_labels,
        random_state=42
    )
    
    # Split train into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_split / (1 - test_split),
        stratify=y_temp,
        random_state=42
    )
    
    print(f"\nDataset split:")
    print(f"  Training samples:   {len(X_train)} ({len(X_train)/len(all_image_paths)*100:.1f}%)")
    print(f"  Validation samples: {len(X_val)} ({len(X_val)/len(all_image_paths)*100:.1f}%)")
    print(f"  Test samples:       {len(X_test)} ({len(X_test)/len(all_image_paths)*100:.1f}%)")
    
    # Create datasets
    train_dataset = EEGSpectrogramDataset(X_train.tolist(), y_train.tolist())
    val_dataset = EEGSpectrogramDataset(X_val.tolist(), y_val.tolist())
    test_dataset = EEGSpectrogramDataset(X_test.tolist(), y_test.tolist())
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"\nData loaders created:")
    print(f"  Training batches:   {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"  Test batches:       {len(test_loader)}")
    print(f"  Batch size:         {BATCH_SIZE}")
    print("="*60 + "\n")
    
    return train_loader, val_loader, test_loader


def get_class_distribution(loader, dataset_name="Dataset"):
    """
    Print class distribution in the dataset
    
    Args:
        loader: DataLoader object
        dataset_name: Name for display
    """
    class_counts = {i: 0 for i in range(len(BRAIN_STATES))}
    
    for _, labels in loader:
        for label in labels:
            class_counts[label.item()] += 1
    
    print(f"\n{dataset_name} Class Distribution:")
    print("-" * 40)
    total = sum(class_counts.values())
    for idx, state in enumerate(BRAIN_STATES):
        count = class_counts[idx]
        percentage = (count / total * 100) if total > 0 else 0
        print(f"{state:20s}: {count:4d} ({percentage:5.1f}%)")
    print("-" * 40)
    print(f"Total: {total}")


if __name__ == "__main__":
    # Test data loading
    print("Testing data loader...")
    
    try:
        train_loader, val_loader, test_loader = load_dataset_from_directory()
        
        # Show class distribution
        get_class_distribution(train_loader, "Training Set")
        get_class_distribution(val_loader, "Validation Set")
        get_class_distribution(test_loader, "Test Set")
        
        # Test loading a batch
        for images, labels in train_loader:
            print(f"\n✓ Successfully loaded batch:")
            print(f"  Images shape: {images.shape}")
            print(f"  Labels shape: {labels.shape}")
            print(f"  Image range: [{images.min():.3f}, {images.max():.3f}]")
            break
        
        print("\n✓ Data loader test passed!")
        
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        print("\nPlease run 'python synthetic_data_generator.py' first!")