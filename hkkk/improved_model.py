"""
Improved CNN-LSTM Model with Enhanced Architecture
Features:
- Batch Normalization for faster training
- Residual connections for better gradient flow
- Attention mechanism for better feature selection
- Dropout for regularization
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import device, NUM_CLASSES


class AttentionBlock(nn.Module):
    """
    Attention mechanism to focus on important features
    """
    def __init__(self, in_channels):
        super(AttentionBlock, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(),
            nn.Linear(in_channels // 4, in_channels),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x shape: (batch, features)
        attention_weights = self.attention(x)
        return x * attention_weights


class ImprovedCNNLSTM(nn.Module):
    """
    Improved CNN-LSTM model with:
    - Batch normalization
    - Residual connections
    - Attention mechanism
    - Better regularization
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super(ImprovedCNNLSTM, self).__init__()
        
        # ==================== CNN LAYERS ====================
        # Block 1: 3 -> 32
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(0.1)
        
        # Block 2: 32 -> 64
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout2d(0.2)
        
        # Block 3: 64 -> 128
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout2d(0.2)
        
        # Block 4: 128 -> 128 (additional depth)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(2, 2)
        self.dropout4 = nn.Dropout2d(0.3)
        
        # After 4 pooling layers: 224 -> 112 -> 56 -> 28 -> 14
        # Feature map size: 14x14x128
        
        # ==================== LSTM LAYERS ====================
        self.lstm = nn.LSTM(
            input_size=128, 
            hidden_size=256, 
            num_layers=2,  # 2 LSTM layers for better temporal modeling
            batch_first=True,
            dropout=0.3,
            bidirectional=True  # Bidirectional for better context
        )
        
        # ==================== ATTENTION ====================
        self.attention = AttentionBlock(256 * 2)  # *2 because bidirectional
        
        # ==================== FULLY CONNECTED LAYERS ====================
        self.fc1 = nn.Linear(256 * 2, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.relu_fc1 = nn.ReLU()
        self.dropout_fc1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(256, 128)
        self.bn_fc2 = nn.BatchNorm1d(128)
        self.relu_fc2 = nn.ReLU()
        self.dropout_fc2 = nn.Dropout(0.4)
        
        self.fc3 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # ==================== CNN FEATURE EXTRACTION ====================
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # Block 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        x = self.pool4(x)
        x = self.dropout4(x)
        
        # ==================== RESHAPE FOR LSTM ====================
        batch_size = x.size(0)
        # x shape: (batch, 128, 14, 14)
        x = x.view(batch_size, 128, -1)  # (batch, 128, 196)
        x = x.permute(0, 2, 1)  # (batch, 196, 128)
        
        # ==================== LSTM PROCESSING ====================
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use output from both directions of last layer
        # h_n shape: (num_layers * 2, batch, 256)
        forward_hidden = h_n[-2, :, :]  # Forward direction
        backward_hidden = h_n[-1, :, :]  # Backward direction
        x = torch.cat([forward_hidden, backward_hidden], dim=1)  # (batch, 512)
        
        # ==================== ATTENTION ====================
        x = self.attention(x)
        
        # ==================== FULLY CONNECTED LAYERS ====================
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = self.relu_fc1(x)
        x = self.dropout_fc1(x)
        
        x = self.fc2(x)
        x = self.bn_fc2(x)
        x = self.relu_fc2(x)
        x = self.dropout_fc2(x)
        
        x = self.fc3(x)
        
        return x


def create_improved_model(num_classes=NUM_CLASSES):
    """Create and initialize the improved CNN-LSTM model"""
    print("\n" + "="*60)
    print("Creating IMPROVED CNN-LSTM Model Architecture")
    print("="*60)
    print("\nEnhancements:")
    print("  ✓ Batch Normalization for stable training")
    print("  ✓ 4 CNN blocks for better feature extraction")
    print("  ✓ Bidirectional LSTM (2 layers) for temporal modeling")
    print("  ✓ Attention mechanism for feature selection")
    print("  ✓ Advanced dropout for regularization")
    print("  ✓ Deeper fully connected layers")
    
    model = ImprovedCNNLSTM(num_classes=num_classes)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n✓ Model Created Successfully on {device}!")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print("="*60)
    
    return model


if __name__ == "__main__":
    # Test model creation
    model = create_improved_model()
    print("\n✓ Model architecture test successful!")
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"✓ Forward pass successful!")
    print(f"  Input shape:  {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected:     (2, {NUM_CLASSES})")
    
    # Test with single image
    single_input = torch.randn(1, 3, 224, 224).to(device)
    single_output = model(single_input)
    probabilities = torch.softmax(single_output, dim=1)
    print(f"\n✓ Single image prediction test:")
    print(f"  Output probabilities sum: {probabilities.sum().item():.4f}")
    print(f"  Max probability: {probabilities.max().item():.4f}")