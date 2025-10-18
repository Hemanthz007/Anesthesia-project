"""
Configuration settings for Brain State Inference System
"""
import torch
import numpy as np

# ============================================================================
# GPU CONFIGURATION
# ============================================================================
print("\n" + "="*60)
print("CHECKING GPU AVAILABILITY")
print("="*60)

# Check for CUDA GPU
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"✓ GPU DETECTED!")
    print(f"✓ GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"✓ CUDA Version: {torch.version.cuda}")
    print(f"✓ PyTorch will use: {device}")
else:
    device = torch.device('cpu')
    print("✗ No GPU detected - running on CPU")
    print("  Please ensure NVIDIA drivers are installed")

print("="*60)

# ============================================================================
# RANDOM SEEDS FOR REPRODUCIBILITY
# ============================================================================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
NUM_CLASSES = 5
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3

# Training parameters
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# Model paths
MODEL_PATH = 'trained_model_LSTM.pth'
TRAINING_HISTORY_PATH = 'training_history.png'

# ============================================================================
# BRAIN STATE CLASSES
# ============================================================================
BRAIN_STATES = [
    'Normal',
    'Light Sedation',
    'Deep Sedation', 
    'Analgesia',
    'Overdose'
]

# State colors for visualization
STATE_COLORS = {
    'Normal': '#00cc00',
    'Light Sedation': '#66ccff',
    'Deep Sedation': '#ffcc00',
    'Analgesia': '#ff9933',
    'Overdose': '#ff3333'
}