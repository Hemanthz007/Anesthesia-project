"""
Inference functions for brain state prediction
"""
import torch
import os
from config import device, BRAIN_STATES, MODEL_PATH
from improved_model import create_improved_model
from image_utils import prepare_image_for_model


# Global model instance
_model = None


def load_model(model_path=MODEL_PATH):
    """
    Load the trained model from disk
    
    Args:
        model_path: Path to the saved model file
        
    Returns:
        Loaded model in evaluation mode
    """
    global _model
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please train the model first by running 'train_with_dataset.py'"
        )
    
    print(f"\nLoading model from {model_path}...")
    _model = create_improved_model()
    _model.load_state_dict(torch.load(model_path, map_location=device))
    _model.eval()
    print("✓ Model loaded successfully!")
    
    return _model


def predict_brain_state(img, model=None):
    """
    Predict brain state from preprocessed image using trained CNN-LSTM model
    RUNS ON GPU
    
    Args:
        img: Preprocessed image (normalized, float32, BGR format)
        model: Trained model (if None, will load from disk)
        
    Returns:
        brain_state: Predicted brain state name
        confidence: Confidence score (0-1)
        all_probabilities: Array of probabilities for all classes
    """
    global _model
    
    print("\n" + "="*60)
    print("PREDICTION PHASE (ON GPU)")
    print("="*60)
    
    # Load model if not already loaded
    if model is None:
        if _model is None:
            _model = load_model()
        model = _model
    
    # Prepare image for prediction
    print("\nPreparing image for prediction...")
    img_tensor = prepare_image_for_model(img)
    img_tensor = img_tensor.to(device)  # Move to GPU
    
    # Make prediction
    gpu_text = "(on GPU)" if torch.cuda.is_available() else "(on CPU)"
    print(f"Running inference {gpu_text}...")
    
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    brain_state = BRAIN_STATES[predicted_class]
    all_probs = probabilities[0].cpu().numpy()
    
    # Print results
    print("\n" + "-"*60)
    print("PREDICTION RESULTS")
    print("-"*60)
    print(f"Predicted Brain State: {brain_state}")
    print(f"Confidence: {confidence*100:.2f}%")
    print("\nAll Class Probabilities:")
    for i, state in enumerate(BRAIN_STATES):
        print(f"  {state:20s}: {all_probs[i]*100:6.2f}%")
    print("="*60)
    
    return brain_state, confidence, all_probs


if __name__ == "__main__":
    print("Testing inference functions...")
    print("\nTo use this module:")
    print("1. First train the model by running 'train_with_dataset.py'")
    print("2. Then use predict_brain_state(preprocessed_image)")
    print("\nExample:")
    print("  from image_utils import preprocess_image")
    print("  from inference import predict_brain_state")
    print("  img = preprocess_image('path/to/image.jpg')")
    print("  state, conf, probs = predict_brain_state(img)")