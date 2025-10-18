"""
Graphical User Interface for Brain State Inference System
Run this file to start the GUI application
"""
import tkinter as tk
from tkinter import Frame, Label, Button, BOTH, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os
import torch

from config import BRAIN_STATES, STATE_COLORS, MODEL_PATH
from image_utils import preprocess_image, extract_features
from inference import predict_brain_state, load_model
from train_with_dataset import train_model_with_dataset


# ============================================================================
# GLOBAL VARIABLES FOR GUI STATE
# ============================================================================
global_image_path = None
processed_image = None
feature_image = None


# ============================================================================
# GUI APPLICATION CLASS
# ============================================================================

class AnesthesiaGUI(Frame):
    """
    Graphical User Interface for Brain State Inference System
    Based on project specifications and screenshots
    """
    
    def __init__(self, master=None):
        Frame.__init__(self, master)
        self.master = master
        self.config(bg="#F3856D")
        
        # Configure main window
        gpu_status = "GPU ENABLED" if torch.cuda.is_available() else "CPU MODE"
        self.master.title(f"INFERENCE OF BRAIN STATES UNDER ANESTHESIA - BGSIT ({gpu_status})")
        self.master.geometry("1200x720")
        self.pack(fill=BOTH, expand=1)
        
        # Create UI elements
        self.create_widgets()
        
        print("\n" + "="*60)
        print(f"GUI INITIALIZED - SYSTEM READY ({gpu_status})")
        print("="*60)
        print("\nInstructions:")
        print("1. Click 'LOAD IMAGE' to select an EEG spectrogram image")
        print("2. Click 'PREPROCESSING' to prepare the image")
        print("3. Click 'FEATURE EXTRACTION' to extract relevant features")
        print("4. Click 'PREDICT' to classify the brain state (ON GPU)")
        print("="*60 + "\n")
    
    def create_widgets(self):
        """Create all GUI widgets"""
        
        # Title Label
        title_label = Label(
            self,
            text="INFERENCE OF BRAIN STATES UNDER ANESTHESIA",
            fg="#efffff",
            bg="#000404",
            font=("Verdana", 18, "bold"),
            pady=10
        )
        title_label.place(x=150, y=10)
        
        # Subtitle
        gpu_status = "GPU ENABLED ✓ (PyTorch)" if torch.cuda.is_available() else "CPU MODE"
        subtitle_label = Label(
            self,
            text=f"Meta Learning Based Deep Learning Model | BGSIT | {gpu_status}",
            fg="#000000",
            bg="#F3856D",
            font=("Verdana", 10)
        )
        subtitle_label.place(x=250, y=55)
        
        # Action Buttons
        self.load_btn = Button(
            self,
            command=self.load_image,
            text="LOAD IMAGE",
            bg="#006666",
            fg="#efffff",
            font=("Verdana", 11, "bold"),
            width=22,
            height=2,
            cursor="hand2"
        )
        self.load_btn.place(x=570, y=130)
        
        self.preprocess_btn = Button(
            self,
            command=self.preprocess_image,
            text="PREPROCESSING",
            bg="#006666",
            fg="#efffff",
            font=("Verdana", 11, "bold"),
            width=22,
            height=2,
            cursor="hand2",
            state='disabled'
        )
        self.preprocess_btn.place(x=570, y=330)
        
        self.feature_btn = Button(
            self,
            command=self.extract_features,
            text="FEATURE EXTRACTION",
            bg="#006666",
            fg="#efffff",
            font=("Verdana", 11, "bold"),
            width=22,
            height=2,
            cursor="hand2",
            state='disabled'
        )
        self.feature_btn.place(x=570, y=530)
        
        self.predict_btn = Button(
            self,
            command=self.predict,
            text="PREDICT BRAIN STATE",
            bg="#00cc00",
            fg="#000000",
            font=("Verdana", 11, "bold"),
            width=22,
            height=2,
            cursor="hand2",
            state='disabled'
        )
        self.predict_btn.place(x=820, y=330)
        
        # Image Display Panels with Labels
        # Panel 1 - Original Image
        Label(self, text="Original Image", bg="#F3856D", 
              font=("Verdana", 10, "bold")).place(x=320, y=85)
        self.image_panel1 = Label(
            self,
            borderwidth=3,
            relief="solid",
            bg='white'
        )
        self.image_panel1.place(x=280, y=110, width=200, height=200)
        
        # Panel 2 - Preprocessed Image
        Label(self, text="Preprocessed Image", bg="#F3856D",
              font=("Verdana", 10, "bold")).place(x=305, y=285)
        self.image_panel2 = Label(
            self,
            borderwidth=3,
            relief="solid",
            bg='white'
        )
        self.image_panel2.place(x=280, y=310, width=200, height=200)
        
        # Panel 3 - Feature Extraction
        Label(self, text="Feature Extraction", bg="#F3856D",
              font=("Verdana", 10, "bold")).place(x=305, y=485)
        self.image_panel3 = Label(
            self,
            borderwidth=3,
            relief="solid",
            bg='white'
        )
        self.image_panel3.place(x=280, y=510, width=200, height=200)
        
        # Status Panel
        status_frame = Frame(self, bg="#000404", relief="solid", borderwidth=2)
        status_frame.place(x=20, y=650, width=1160, height=50)
        
        Label(status_frame, text="Status:", bg="#000404", fg="#efffff",
              font=("Verdana", 10, "bold")).place(x=10, y=12)
        
        gpu_text = "GPU Mode Active ✓" if torch.cuda.is_available() else "CPU Mode"
        self.status_label = Label(
            status_frame,
            text=f"{gpu_text} | Ready to load EEG spectrogram image...",
            bg="#000404",
            fg="#00ff00",
            font=("Verdana", 10),
            anchor='w'
        )
        self.status_label.place(x=70, y=12)
        
        # Info Panel
        info_text = (
            "System: CNN-LSTM Meta-Learning Model (PyTorch GPU Accelerated)\n"
            "States: Normal | Light Sedation | Deep Sedation | Analgesia | Overdose"
        )
        info_label = Label(
            self,
            text=info_text,
            bg="#F3856D",
            fg="#000000",
            font=("Verdana", 8),
            justify='left'
        )
        info_label.place(x=800, y=450)
    
    def load_image(self):
        """Load EEG spectrogram image from file"""
        global global_image_path
        
        file_path = filedialog.askopenfilename(
            title="Select EEG Spectrogram Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                global_image_path = file_path
                
                # Display original image
                img = Image.open(file_path)
                img.thumbnail((200, 200), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                self.image_panel1.config(image=photo)
                self.image_panel1.image = photo
                
                # Enable preprocessing button
                self.preprocess_btn.config(state='normal')
                
                filename = os.path.basename(file_path)
                self.status_label.config(text=f"✓ Loaded: {filename}")
                
                print(f"\n✓ Image loaded: {filename}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image:\n{str(e)}")
                print(f"\n✗ Error loading image: {str(e)}")
    
    def preprocess_image(self):
        """Preprocess the loaded EEG spectrogram"""
        global global_image_path, processed_image
        
        if global_image_path is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        try:
            self.status_label.config(text="Processing... Please wait...")
            self.master.update()
            
            # Preprocess
            processed_image = preprocess_image(global_image_path)
            
            # Display preprocessed image
            display_img = (processed_image * 255).astype('uint8')
            display_img = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(display_img)
            img.thumbnail((200, 200), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            self.image_panel2.config(image=photo)
            self.image_panel2.image = photo
            
            # Enable feature extraction button
            self.feature_btn.config(state='normal')
            
            self.status_label.config(text="✓ Preprocessing completed successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Preprocessing failed:\n{str(e)}")
            self.status_label.config(text="✗ Preprocessing failed!")
            print(f"\n✗ Preprocessing error: {str(e)}")
    
    def extract_features(self):
        """Extract features from preprocessed image"""
        global processed_image, feature_image
        
        if processed_image is None:
            messagebox.showwarning("Warning", "Please preprocess the image first!")
            return
        
        try:
            self.status_label.config(text="Extracting features... Please wait...")
            self.master.update()
            
            # Extract features
            feature_image = extract_features(processed_image)
            
            # Display feature image
            display_img = cv2.cvtColor(feature_image, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(display_img)
            img.thumbnail((200, 200), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            self.image_panel3.config(image=photo)
            self.image_panel3.image = photo
            
            # Enable predict button
            self.predict_btn.config(state='normal')
            
            self.status_label.config(text="✓ Feature extraction completed!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Feature extraction failed:\n{str(e)}")
            self.status_label.config(text="✗ Feature extraction failed!")
            print(f"\n✗ Feature extraction error: {str(e)}")
    
    def predict(self):
        """Predict brain state using CNN-LSTM model ON GPU"""
        global processed_image
        
        if processed_image is None:
            messagebox.showwarning("Warning", "Please preprocess the image first!")
            return
        
        try:
            gpu_text = "(on GPU)" if torch.cuda.is_available() else "(on CPU)"
            self.status_label.config(text=f"Making prediction {gpu_text}... Please wait...")
            self.master.update()
            
            # Make prediction
            brain_state, confidence, all_probs = predict_brain_state(processed_image)
            
            # Create result window
            self.show_results(brain_state, confidence, all_probs)
            
            self.status_label.config(
                text=f"✓ Prediction complete {gpu_text}: {brain_state} ({confidence*100:.1f}% confidence)"
            )
            
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{str(e)}")
            self.status_label.config(text="✗ Prediction failed!")
            print(f"\n✗ Prediction error: {str(e)}")
    
    def show_results(self, brain_state, confidence, all_probs):
        """Display prediction results in a new window"""
        
        result_window = tk.Toplevel(self.master)
        result_window.title("Brain State Prediction Results")
        result_window.geometry("600x550")
        result_window.config(bg="#F3856D")
        result_window.resizable(False, False)
        
        # Title
        title_frame = Frame(result_window, bg="#000404", height=60)
        title_frame.pack(fill='x')
        
        Label(
            title_frame,
            text="PREDICTION RESULTS",
            font=("Verdana", 16, "bold"),
            bg="#000404",
            fg="#efffff",
            pady=15
        ).pack()
        
        # Main result
        result_frame = Frame(result_window, bg="#ffffff", relief="solid", borderwidth=3)
        result_frame.pack(pady=30, padx=40, fill='x')
        
        Label(
            result_frame,
            text="Predicted Brain State:",
            font=("Verdana", 12),
            bg="#ffffff",
            fg="#000000"
        ).pack(pady=(15, 5))
        
        Label(
            result_frame,
            text=brain_state,
            font=("Verdana", 20, "bold"),
            bg="#ffffff",
            fg=STATE_COLORS.get(brain_state, '#000000')
        ).pack(pady=10)
        
        Label(
            result_frame,
            text=f"Confidence: {confidence*100:.2f}%",
            font=("Verdana", 12),
            bg="#ffffff",
            fg="#000000"
        ).pack(pady=(5, 15))
        
        # All probabilities
        prob_frame = Frame(result_window, bg="#ffffff", relief="solid", borderwidth=3)
        prob_frame.pack(pady=10, padx=40, fill='both', expand=True)
        
        Label(
            prob_frame,
            text="All Class Probabilities:",
            font=("Verdana", 11, "bold"),
            bg="#ffffff",
            fg="#000000"
        ).pack(pady=(10, 15))
        
        for i, state in enumerate(BRAIN_STATES):
            prob_value = all_probs[i] * 100
            
            state_frame = Frame(prob_frame, bg="#ffffff")
            state_frame.pack(fill='x', padx=20, pady=3)
            
            Label(
                state_frame,
                text=f"{state}:",
                font=("Verdana", 9),
                bg="#ffffff",
                fg="#000000",
                width=20,
                anchor='w'
            ).pack(side='left')
            
            Label(
                state_frame,
                text=f"{prob_value:6.2f}%",
                font=("Verdana", 9, "bold"),
                bg="#ffffff",
                fg=STATE_COLORS.get(state, '#000000'),
                width=10,
                anchor='e'
            ).pack(side='right')
        
        # Close button
        Button(
            result_window,
            text="Close",
            command=result_window.destroy,
            bg="#006666",
            fg="#efffff",
            font=("Verdana", 11, "bold"),
            width=15,
            height=1,
            cursor="hand2"
        ).pack(pady=20)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main function to run the GUI application"""
    
    print("\n" + "="*60)
    print("INFERENCE OF BRAIN STATES UNDER ANESTHESIA")
    print("Meta Learning Based Deep Learning Model")
    print("PyTorch GPU ACCELERATED VERSION")
    print("="*60)
    print("\nBGS Institute of Technology")
    print("Department of Computer Science & Engineering")
    print("\nProject By:")
    print("  - PUNEETH B N   (21CSE072)")
    print("  - PUNITH H K    (21CSE073)")
    print("  - RAJASHEKAR H S (21CSE075)")
    print("\nGuide: Mrs. Namitha A R")
    print("="*60)
    
    # Initialize tkinter
    root = tk.Tk()
    app = AnesthesiaGUI(master=root)
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        gpu_msg = "GPU accelerated - will be much faster!" if torch.cuda.is_available() else "This will take 30-60 minutes"
        response = messagebox.askyesno(
            "Model Not Found",
            "Trained CNN-LSTM model not found.\n\n"
            "Would you like to train a new model now?\n"
            f"({gpu_msg})\n\n"
            "NOTE: You must generate the dataset first!\n"
            "Run: python synthetic_data_generator.py",
            icon='question'
        )
        if response:
            # Train model
            print("\nInitiating model training...")
            try:
                train_model_with_dataset(epochs=50, learning_rate=0.001)
            except FileNotFoundError as e:
                messagebox.showerror(
                    "Dataset Not Found",
                    f"{e}\n\nPlease run 'python synthetic_data_generator.py' first!"
                )
    else:
        print(f"\n✓ Found existing trained model: {MODEL_PATH}")
        # Pre-load model for faster inference
        try:
            load_model()
        except Exception as e:
            print(f"Warning: Could not pre-load model: {e}")
    
    # Start GUI
    root.mainloop()


if __name__ == "__main__":
    main()