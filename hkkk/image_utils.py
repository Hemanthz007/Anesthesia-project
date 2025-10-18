"""
Image processing utilities for EEG spectrogram preprocessing and feature extraction
"""
import cv2
import numpy as np
import os


def preprocess_image(img_path):
    """
    Preprocess the input EEG spectrogram image
    Steps: Filtering, Scaling, Normalization (as per project methodology)
    
    Args:
        img_path: Path to the input image
        
    Returns:
        Preprocessed image as numpy array (normalized to [0, 1])
    """
    print(f"\nPreprocessing image: {os.path.basename(img_path)}")
    
    # Load image
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Could not load image from {img_path}")
    
    print("- Resizing to 224x224...")
    img = cv2.resize(img, (224, 224))
    
    # Apply Gaussian blur for noise reduction
    print("- Applying Gaussian filter for noise reduction...")
    img = cv2.GaussianBlur(img, (5, 5), 0)
    
    # Normalize pixel values to [0, 1]
    print("- Normalizing pixel values...")
    img = img.astype('float32') / 255.0
    
    print("✓ Preprocessing completed!")
    return img


def extract_features(img):
    """
    Extract features from preprocessed image using CNN
    Visualizes feature extraction process
    
    Args:
        img: Preprocessed image (normalized, float32)
        
    Returns:
        Feature map visualization (colored edges)
    """
    print("\nExtracting features...")
    
    # Convert to grayscale for edge detection
    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    
    # Apply Canny edge detection
    print("- Applying edge detection...")
    edges = cv2.Canny(gray, 100, 200)
    
    # Create colored feature map for visualization
    print("- Creating feature visualization...")
    feature_map = cv2.applyColorMap(edges, cv2.COLORMAP_JET)
    
    print("✓ Feature extraction completed!")
    return feature_map


def prepare_image_for_model(img):
    """
    Prepare preprocessed image for model prediction
    Converts BGR to RGB and reshapes to PyTorch format
    
    Args:
        img: Preprocessed image (normalized, float32, BGR format)
        
    Returns:
        Image tensor ready for model input (1, 3, 224, 224)
    """
    import torch
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    img_rgb = img_rgb.astype('float32') / 255.0
    
    # Convert to PyTorch tensor and reshape
    # From (H, W, C) to (1, C, H, W)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
    
    return img_tensor


if __name__ == "__main__":
    print("Testing image processing functions...")
    print("Please provide a test image path to test the functions")
    print("Example usage:")
    print("  img = preprocess_image('path/to/image.jpg')")
    print("  features = extract_features(img)")
    print("  tensor = prepare_image_for_model(img)")