"""
Synthetic EEG Spectrogram Data Generator
Creates realistic-looking EEG spectrograms for each brain state
"""
import numpy as np
import cv2
import os
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import signal
from config import BRAIN_STATES, IMG_HEIGHT, IMG_WIDTH


class SyntheticEEGGenerator:
    """
    Generate synthetic EEG spectrogram images that mimic real patterns
    for different brain states under anesthesia
    """
    
    def __init__(self, output_dir='synthetic_eeg_data'):
        self.output_dir = output_dir
        self.create_directories()
        
        # EEG frequency bands (Hz)
        self.delta = (0.5, 4)    # Deep sleep
        self.theta = (4, 8)      # Drowsiness
        self.alpha = (8, 13)     # Relaxed
        self.beta = (13, 30)     # Alert/Active
        self.gamma = (30, 50)    # High mental activity
        
    def create_directories(self):
        """Create output directories for each brain state"""
        for state in BRAIN_STATES:
            state_dir = os.path.join(self.output_dir, state.replace(' ', '_'))
            Path(state_dir).mkdir(parents=True, exist_ok=True)
    
    def generate_frequency_pattern(self, state, duration=4, fs=256):
        """
        Generate EEG-like signal for specific brain state
        
        Args:
            state: Brain state name
            duration: Duration in seconds
            fs: Sampling frequency
        
        Returns:
            EEG signal array
        """
        t = np.linspace(0, duration, int(duration * fs))
        signal_data = np.zeros_like(t)
        
        if state == 'Normal':
            # Normal: Strong alpha (8-13 Hz), moderate beta
            signal_data += 3.0 * np.sin(2 * np.pi * 10 * t)  # Alpha
            signal_data += 1.5 * np.sin(2 * np.pi * 20 * t)  # Beta
            signal_data += 0.5 * np.random.randn(len(t))     # Noise
            
        elif state == 'Light Sedation':
            # Light Sedation: Increased theta (4-8 Hz), decreased beta
            signal_data += 2.5 * np.sin(2 * np.pi * 6 * t)   # Theta
            signal_data += 2.0 * np.sin(2 * np.pi * 10 * t)  # Alpha
            signal_data += 1.0 * np.sin(2 * np.pi * 15 * t)  # Low Beta
            signal_data += 0.8 * np.random.randn(len(t))     # Noise
            
        elif state == 'Deep Sedation':
            # Deep Sedation: Strong delta (0.5-4 Hz), reduced higher frequencies
            signal_data += 4.0 * np.sin(2 * np.pi * 2 * t)   # Delta
            signal_data += 2.0 * np.sin(2 * np.pi * 5 * t)   # Theta
            signal_data += 0.5 * np.sin(2 * np.pi * 10 * t)  # Weak Alpha
            signal_data += 1.0 * np.random.randn(len(t))     # Noise
            
        elif state == 'Analgesia':
            # Analgesia: Mixed pattern with moderate delta and theta
            signal_data += 2.5 * np.sin(2 * np.pi * 3 * t)   # Delta
            signal_data += 2.5 * np.sin(2 * np.pi * 7 * t)   # Theta
            signal_data += 1.5 * np.sin(2 * np.pi * 12 * t)  # Alpha
            signal_data += 0.7 * np.random.randn(len(t))     # Noise
            
        elif state == 'Overdose':
            # Overdose: Very strong delta, burst suppression pattern
            signal_data += 5.0 * np.sin(2 * np.pi * 1.5 * t) # Very slow delta
            # Add burst suppression (periodic flat lines)
            burst_mask = (np.sin(2 * np.pi * 0.5 * t) > 0.5)
            signal_data *= burst_mask
            signal_data += 1.5 * np.random.randn(len(t))     # Noise
        
        return signal_data
    
    def create_spectrogram(self, signal_data, fs=256):
        """
        Create spectrogram from EEG signal
        
        Args:
            signal_data: EEG signal
            fs: Sampling frequency
            
        Returns:
            Spectrogram image as numpy array
        """
        # Compute spectrogram
        frequencies, times, Sxx = signal.spectrogram(
            signal_data, 
            fs=fs, 
            nperseg=128, 
            noverlap=64
        )
        
        # Limit to relevant frequency range (0-50 Hz)
        freq_mask = frequencies <= 50
        frequencies = frequencies[freq_mask]
        Sxx = Sxx[freq_mask, :]
        
        # Convert to dB scale
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        
        # Normalize to [0, 255]
        Sxx_norm = (Sxx_db - Sxx_db.min()) / (Sxx_db.max() - Sxx_db.min())
        Sxx_norm = (Sxx_norm * 255).astype(np.uint8)
        
        # Resize to target dimensions
        spectrogram_img = cv2.resize(Sxx_norm, (IMG_WIDTH, IMG_HEIGHT))
        
        # Apply colormap for better visualization
        spectrogram_colored = cv2.applyColorMap(spectrogram_img, cv2.COLORMAP_JET)
        
        return spectrogram_colored
    
    def add_realistic_variations(self, img, variation_level=0.1):
        """
        Add realistic variations to make data more diverse
        
        Args:
            img: Input spectrogram image
            variation_level: Amount of variation (0-1)
        
        Returns:
            Modified image
        """
        img_float = img.astype(np.float32)
        
        # Add brightness variation
        brightness = np.random.uniform(1 - variation_level, 1 + variation_level)
        img_float *= brightness
        
        # Add contrast variation
        contrast = np.random.uniform(1 - variation_level/2, 1 + variation_level/2)
        mean = img_float.mean()
        img_float = mean + contrast * (img_float - mean)
        
        # Add slight Gaussian noise
        noise = np.random.randn(*img_float.shape) * 5
        img_float += noise
        
        # Clip values
        img_float = np.clip(img_float, 0, 255)
        
        return img_float.astype(np.uint8)
    
    def generate_dataset(self, samples_per_state=200, variation=True):
        """
        Generate complete synthetic dataset
        
        Args:
            samples_per_state: Number of samples per brain state
            variation: Whether to add variations to samples
        
        Returns:
            Dictionary with dataset information
        """
        print("\n" + "="*60)
        print("GENERATING SYNTHETIC EEG DATASET")
        print("="*60)
        
        dataset_info = {
            'total_samples': 0,
            'samples_per_state': {},
            'output_dir': self.output_dir
        }
        
        for state in BRAIN_STATES:
            print(f"\nGenerating {samples_per_state} samples for: {state}")
            state_dir = os.path.join(self.output_dir, state.replace(' ', '_'))
            
            for i in range(samples_per_state):
                # Generate EEG signal
                eeg_signal = self.generate_frequency_pattern(state)
                
                # Create spectrogram
                spectrogram = self.create_spectrogram(eeg_signal)
                
                # Add variations if enabled
                if variation:
                    spectrogram = self.add_realistic_variations(spectrogram)
                
                # Save image
                filename = f"{state.replace(' ', '_')}_{i:04d}.png"
                filepath = os.path.join(state_dir, filename)
                cv2.imwrite(filepath, spectrogram)
                
                if (i + 1) % 50 == 0:
                    print(f"  Generated {i + 1}/{samples_per_state} samples")
            
            dataset_info['samples_per_state'][state] = samples_per_state
            dataset_info['total_samples'] += samples_per_state
            print(f"✓ Completed {state}: {samples_per_state} samples")
        
        print("\n" + "="*60)
        print("DATASET GENERATION COMPLETED!")
        print("="*60)
        print(f"Total samples generated: {dataset_info['total_samples']}")
        print(f"Samples per state: {samples_per_state}")
        print(f"Output directory: {self.output_dir}")
        print("="*60 + "\n")
        
        return dataset_info
    
    def visualize_samples(self, num_samples=1):
        """
        Visualize sample spectrograms from each brain state
        
        Args:
            num_samples: Number of samples to visualize per state
        """
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        fig.suptitle('Sample EEG Spectrograms for Each Brain State', 
                     fontsize=16, fontweight='bold')
        
        for idx, state in enumerate(BRAIN_STATES):
            state_dir = os.path.join(self.output_dir, state.replace(' ', '_'))
            files = os.listdir(state_dir)
            
            if files:
                # Load first image
                img_path = os.path.join(state_dir, files[0])
                img = cv2.imread(img_path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                axes[idx].imshow(img_rgb)
                axes[idx].set_title(state, fontweight='bold')
                axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('sample_spectrograms.png', dpi=150, bbox_inches='tight')
        print("✓ Sample visualization saved as 'sample_spectrograms.png'")
        plt.show()


def main():
    """Generate synthetic dataset"""
    print("\n" + "="*60)
    print("SYNTHETIC EEG SPECTROGRAM GENERATOR")
    print("="*60)
    print("\nThis will generate realistic EEG spectrograms for training")
    print("without requiring actual patient data.")
    print("="*60)
    
    # Create generator
    generator = SyntheticEEGGenerator(output_dir='synthetic_eeg_data')
    
    # Generate dataset
    # Adjust samples_per_state based on your needs
    # More samples = better training but longer generation time
    dataset_info = generator.generate_dataset(
        samples_per_state=200,  # 200 samples per state = 1000 total
        variation=True
    )
    
    # Visualize samples
    print("\nGenerating sample visualization...")
    generator.visualize_samples()
    
    print("\n" + "="*60)
    print("✓ Dataset ready for training!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run 'python train_with_dataset.py' to train with this dataset")
    print("2. The model will achieve much better accuracy with real patterns")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()