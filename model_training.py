"""
Breast Cancer Prediction Model Training Script
==============================================
This script trains a deep learning model to classify breast cancer images.

INSTRUCTIONS FOR GOOGLE COLAB:
1. Upload this file to Colab
2. Prepare your dataset (see dataset preparation section below)
3. Run all cells
4. Download the generated Model.h5 file

Dataset Structure Expected:
dataset/
├── train/
│   ├── benign/     # Non-cancerous images
│   └── malignant/  # Cancerous images
└── validation/
    ├── benign/
    └── malignant/
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================
# CONFIGURATION
# ============================================

class Config:
    """Configuration parameters for model training"""
    
    # Image parameters
    IMG_HEIGHT = 224
    IMG_WIDTH = 224
    IMG_CHANNELS = 3
    
    # Training parameters
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.0001
    
    # Dataset paths (modify these for your dataset location)
    TRAIN_DIR = 'dataset/train'
    VALIDATION_DIR = 'dataset/validation'
    
    # Model save path
    MODEL_SAVE_PATH = 'Model.h5'
    
    # Class names
    CLASS_NAMES = ['benign', 'malignant']


# ============================================
# DATA PREPARATION
# ============================================

def create_data_generators():
    """
    Creates data generators for training and validation.
    
    Data augmentation helps the model learn better by showing it
    variations of images (rotated, flipped, zoomed, etc.)
    """
    
    # Training data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,              # Normalize pixel values to 0-1
        rotation_range=20,           # Randomly rotate images up to 20 degrees
        width_shift_range=0.2,       # Randomly shift images horizontally
        height_shift_range=0.2,      # Randomly shift images vertically
        shear_range=0.2,             # Shear transformation
        zoom_range=0.2,              # Randomly zoom into images
        horizontal_flip=True,        # Randomly flip images horizontally
        fill_mode='nearest'          # Fill in missing pixels after transformation
    )
    
    # Validation data (no augmentation, only rescaling)
    validation_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load training data
    train_generator = train_datagen.flow_from_directory(
        Config.TRAIN_DIR,
        target_size=(Config.IMG_HEIGHT, Config.IMG_WIDTH),
        batch_size=Config.BATCH_SIZE,
        class_mode='binary',         # Binary classification (benign vs malignant)
        shuffle=True
    )
    
    # Load validation data
    validation_generator = validation_datagen.flow_from_directory(
        Config.VALIDATION_DIR,
        target_size=(Config.IMG_HEIGHT, Config.IMG_WIDTH),
        batch_size=Config.BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    return train_generator, validation_generator


# ============================================
# MODEL ARCHITECTURE
# ============================================

def build_model():
    """
    Builds the neural network model using transfer learning.
    
    Transfer learning: We use a pre-trained model (MobileNetV2) that already
    knows how to recognize patterns in images, then customize it for our task.
    """
    
    # Load pre-trained MobileNetV2 (trained on ImageNet)
    base_model = MobileNetV2(
        input_shape=(Config.IMG_HEIGHT, Config.IMG_WIDTH, Config.IMG_CHANNELS),
        include_top=False,           # Don't include the classification layer
        weights='imagenet'           # Use weights from ImageNet training
    )
    
    # Freeze the base model layers (don't retrain them initially)
    base_model.trainable = False
    
    # Build the complete model
    model = keras.Sequential([
        base_model,
        
        # Global average pooling to reduce dimensions
        layers.GlobalAveragePooling2D(),
        
        # Dropout for regularization (prevents overfitting)
        layers.Dropout(0.5),
        
        # Dense layer with ReLU activation
        layers.Dense(128, activation='relu'),
        
        # Another dropout layer
        layers.Dropout(0.3),
        
        # Output layer (sigmoid for binary classification)
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model


# ============================================
# TRAINING
# ============================================

def train_model(model, train_generator, validation_generator):
    """
    Trains the model with callbacks for optimization.
    """
    
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall'),
                 keras.metrics.AUC(name='auc')]
    )
    
    # Callbacks
    callbacks = [
        # Stop training if validation loss doesn't improve
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            verbose=1,
            min_lr=1e-7
        )
    ]
    
    # Train the model
    print("Starting model training...")
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {validation_generator.samples}")
    print(f"Batch size: {Config.BATCH_SIZE}")
    print(f"Epochs: {Config.EPOCHS}\n")
    
    history = model.fit(
        train_generator,
        epochs=Config.EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    return history


# ============================================
# FINE-TUNING (OPTIONAL BUT RECOMMENDED)
# ============================================

def fine_tune_model(model, train_generator, validation_generator):
    """
    Fine-tune the model by unfreezing some layers of the base model.
    This can improve performance after initial training.
    """
    
    print("\nStarting fine-tuning...")
    
    # Unfreeze the base model
    base_model = model.layers[0]
    base_model.trainable = True
    
    # Freeze all layers except the last 20
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    
    # Recompile with a lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE / 10),
        loss='binary_crossentropy',
        metrics=['accuracy',
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall'),
                 keras.metrics.AUC(name='auc')]
    )
    
    # Train for a few more epochs
    history_fine = model.fit(
        train_generator,
        epochs=10,
        validation_data=validation_generator,
        verbose=1
    )
    
    return history_fine


# ============================================
# VISUALIZATION
# ============================================

def plot_training_history(history, history_fine=None):
    """
    Visualizes the training progress.
    """
    
    # Accuracy plot
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    if history_fine:
        offset = len(history.history['accuracy'])
        plt.plot(range(offset, offset + len(history_fine.history['accuracy'])),
                history_fine.history['accuracy'], label='Fine-tune Train')
        plt.plot(range(offset, offset + len(history_fine.history['val_accuracy'])),
                history_fine.history['val_accuracy'], label='Fine-tune Val')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    # Loss plot
    plt.subplot(1, 3, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    if history_fine:
        offset = len(history.history['loss'])
        plt.plot(range(offset, offset + len(history_fine.history['loss'])),
                history_fine.history['loss'], label='Fine-tune Train')
        plt.plot(range(offset, offset + len(history_fine.history['val_loss'])),
                history_fine.history['val_loss'], label='Fine-tune Val')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # AUC plot
    plt.subplot(1, 3, 3)
    plt.plot(history.history['auc'], label='Train AUC')
    plt.plot(history.history['val_auc'], label='Val AUC')
    if history_fine:
        offset = len(history.history['auc'])
        plt.plot(range(offset, offset + len(history_fine.history['auc'])),
                history_fine.history['auc'], label='Fine-tune Train')
        plt.plot(range(offset, offset + len(history_fine.history['val_auc'])),
                history_fine.history['val_auc'], label='Fine-tune Val')
    plt.title('Model AUC')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()


# ============================================
# MODEL EVALUATION
# ============================================

def evaluate_model(model, validation_generator):
    """
    Evaluates the final model performance.
    """
    
    print("\n" + "="*50)
    print("FINAL MODEL EVALUATION")
    print("="*50)
    
    results = model.evaluate(validation_generator, verbose=1)
    
    print(f"\nValidation Loss: {results[0]:.4f}")
    print(f"Validation Accuracy: {results[1]:.4f}")
    print(f"Validation Precision: {results[2]:.4f}")
    print(f"Validation Recall: {results[3]:.4f}")
    print(f"Validation AUC: {results[4]:.4f}")


# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """
    Main function to orchestrate the entire training process.
    """
    
    print("="*70)
    print("BREAST CANCER PREDICTION MODEL TRAINING")
    print("="*70)
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Check if GPU is available
    print(f"\nGPU Available: {tf.config.list_physical_devices('GPU')}")
    
    # Create data generators
    print("\n[1/5] Loading and preparing data...")
    train_gen, val_gen = create_data_generators()
    
    # Build model
    print("\n[2/5] Building model architecture...")
    model = build_model()
    model.summary()
    
    # Train model
    print("\n[3/5] Training model...")
    history = train_model(model, train_gen, val_gen)
    
    # Fine-tune model (optional)
    print("\n[4/5] Fine-tuning model...")
    history_fine = fine_tune_model(model, train_gen, val_gen)
    
    # Evaluate model
    print("\n[5/5] Evaluating model...")
    evaluate_model(model, val_gen)
    
    # Plot training history
    print("\nGenerating training visualizations...")
    plot_training_history(history, history_fine)
    
    # Save the model
    print(f"\nSaving model to {Config.MODEL_SAVE_PATH}...")
    model.save(Config.MODEL_SAVE_PATH)
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)
    print(f"\nYour trained model has been saved as: {Config.MODEL_SAVE_PATH}")
    print("Download this file from Colab and use it in your Flask application.")
    print("\nNext steps:")
    print("1. Download Model.h5 from Colab")
    print("2. Place it in your project's root directory")
    print("3. Run the Flask application (app.py)")


# ============================================
# DATASET PREPARATION HELPER
# ============================================

def prepare_sample_dataset():
    """
    If you don't have a dataset, this shows you how to structure it.
    
    For a real project, you would use a dataset like:
    - Breast Cancer Histopathology Images (Kaggle)
    - MIAS Mammography Database
    - INbreast Database
    """
    
    instructions = """
    ================================================================
    DATASET PREPARATION INSTRUCTIONS
    ================================================================
    
    1. Download a breast cancer image dataset. Recommended sources:
       - Kaggle: "Breast Histopathology Images"
       - https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images
    
    2. Create this folder structure in your Colab environment:
    
       dataset/
       ├── train/
       │   ├── benign/      (put non-cancerous images here)
       │   └── malignant/   (put cancerous images here)
       └── validation/
           ├── benign/      (put validation non-cancerous images here)
           └── malignant/   (put validation cancerous images here)
    
    3. Split your data:
       - 80% for training
       - 20% for validation
    
    4. Make sure you have at least:
       - 500+ images per class for training
       - 100+ images per class for validation
    
    5. Upload the dataset folder to Google Colab or mount Google Drive
    
    6. Update the Config.TRAIN_DIR and Config.VALIDATION_DIR paths
    
    ================================================================
    """
    
    print(instructions)


# Run the training if this script is executed directly
if __name__ == "__main__":
    # Uncomment the line below if you need dataset preparation instructions
    # prepare_sample_dataset()
    
    main()