"""
Training script for Trochoidal Laser Pattern Recognition CNN

This script trains a CNN model on OAM (Orbital Angular Momentum) dataset
to recognize trochoidal laser patterns.

Usage:
    python train_trochoidal_cnn.py --data_dir /path/to/dataset --model_type custom --epochs 50
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    TensorBoard, CSVLogger
)
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from trochoidal_cnn_model import create_trochoidal_cnn


class TrochoidalCNNTrainer:
    """
    Trainer class for trochoidal laser pattern recognition CNN.
    """

    def __init__(self, data_dir, model_type='custom', input_shape=(224, 224, 3),
                 batch_size=32, learning_rate=0.001, epochs=50, output_dir='./models'):
        """
        Initialize the trainer.

        Args:
            data_dir: Path to dataset directory containing mode_* subdirectories
            model_type: Type of CNN model ('custom', 'resnet', 'lightweight')
            input_shape: Input image shape
            batch_size: Training batch size
            learning_rate: Initial learning rate
            epochs: Number of training epochs
            output_dir: Directory to save trained models and results
        """
        self.data_dir = data_dir
        self.model_type = model_type
        self.input_shape = input_shape
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.output_dir = output_dir

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Training state
        self.model = None
        self.history = None
        self.train_generator = None
        self.val_generator = None
        self.test_generator = None
        self.num_classes = None
        self.class_names = None

    def prepare_data(self, validation_split=0.15, test_split=0.15):
        """
        Prepare data generators for training, validation, and testing.

        Args:
            validation_split: Fraction of data for validation
            test_split: Fraction of data for testing
        """
        print("Preparing data generators...")

        # Get class information
        class_dirs = sorted([d for d in os.listdir(self.data_dir)
                           if os.path.isdir(os.path.join(self.data_dir, d)) and d.startswith('mode_')])
        self.num_classes = len(class_dirs)
        self.class_names = class_dirs
        print(f"Found {self.num_classes} classes: {self.class_names}")

        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            fill_mode='nearest',
            validation_split=validation_split + test_split
        )

        # Only rescaling for validation and test
        val_test_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=test_split / (validation_split + test_split)
        )

        # Training generator
        self.train_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.input_shape[:2],
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True,
            seed=42
        )

        # Validation generator (from the validation split of the validation_split)
        temp_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.input_shape[:2],
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
            seed=42
        )

        # Create proper validation and test generators
        # For simplicity, we'll use a second ImageDataGenerator approach
        all_datagen = ImageDataGenerator(rescale=1./255)

        # Get all image paths and split them
        all_images = []
        all_labels = []
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(self.data_dir, class_name)
            images = [os.path.join(class_name, img) for img in os.listdir(class_dir)
                     if img.endswith(('.png', '.jpg', '.jpeg'))]
            all_images.extend(images)
            all_labels.extend([class_idx] * len(images))

        # Shuffle and split
        from sklearn.model_selection import train_test_split
        train_imgs, temp_imgs, train_lbls, temp_lbls = train_test_split(
            all_images, all_labels, test_size=(validation_split + test_split), random_state=42
        )
        val_imgs, test_imgs, val_lbls, test_lbls = train_test_split(
            temp_imgs, temp_lbls, test_size=test_split/(validation_split + test_split), random_state=42
        )

        print(f"Training samples: {len(train_imgs)}")
        print(f"Validation samples: {len(val_imgs)}")
        print(f"Test samples: {len(test_imgs)}")

        # Store split information
        self.data_split = {
            'train': (train_imgs, train_lbls),
            'val': (val_imgs, val_lbls),
            'test': (test_imgs, test_lbls)
        }

    def build_model(self):
        """
        Build and compile the CNN model.
        """
        print(f"\nBuilding {self.model_type} model...")
        self.model = create_trochoidal_cnn(
            model_type=self.model_type,
            input_shape=self.input_shape,
            num_classes=self.num_classes,
            learning_rate=self.learning_rate
        )
        print("Model built successfully!")
        print(f"Total parameters: {self.model.count_params():,}")

    def get_callbacks(self):
        """
        Create training callbacks.

        Returns:
            List of Keras callbacks
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"{self.model_type}_trochoidal_cnn_{timestamp}"

        callbacks = [
            # Save best model
            ModelCheckpoint(
                os.path.join(self.output_dir, f'{model_name}_best.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),

            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),

            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),

            # TensorBoard logging
            TensorBoard(
                log_dir=os.path.join(self.output_dir, 'logs', model_name),
                histogram_freq=1
            ),

            # CSV logging
            CSVLogger(
                os.path.join(self.output_dir, f'{model_name}_training.csv')
            )
        ]

        return callbacks, model_name

    def train(self):
        """
        Train the model.
        """
        print("\nStarting training...")

        callbacks, model_name = self.get_callbacks()

        # Train the model
        self.history = self.model.fit(
            self.train_generator,
            epochs=self.epochs,
            validation_data=self.val_generator,
            callbacks=callbacks,
            verbose=1
        )

        # Save final model
        final_model_path = os.path.join(self.output_dir, f'{model_name}_final.h5')
        self.model.save(final_model_path)
        print(f"\nFinal model saved to: {final_model_path}")

        return model_name

    def evaluate(self, model_name):
        """
        Evaluate the model on test set.

        Args:
            model_name: Name of the trained model
        """
        print("\nEvaluating model on test set...")

        # Evaluate
        test_loss, test_accuracy, test_precision, test_recall = self.model.evaluate(
            self.test_generator,
            verbose=1
        )

        # Calculate F1 score
        test_f1 = 2 * (test_precision * test_recall) / (test_precision + test_recall + 1e-7)

        print(f"\nTest Results:")
        print(f"  Loss: {test_loss:.4f}")
        print(f"  Accuracy: {test_accuracy:.4f}")
        print(f"  Precision: {test_precision:.4f}")
        print(f"  Recall: {test_recall:.4f}")
        print(f"  F1 Score: {test_f1:.4f}")

        # Get predictions for classification report
        self.test_generator.reset()
        y_pred_probs = self.model.predict(self.test_generator, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = self.test_generator.classes

        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=self.class_names))

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        self.plot_confusion_matrix(cm, model_name)

        # Save metrics
        metrics = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_accuracy),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'test_f1': float(test_f1),
            'classification_report': classification_report(y_true, y_pred, target_names=self.class_names, output_dict=True)
        }

        with open(os.path.join(self.output_dir, f'{model_name}_metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)

    def plot_training_history(self, model_name):
        """
        Plot and save training history.

        Args:
            model_name: Name of the trained model
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Train')
        axes[1, 0].plot(self.history.history['val_precision'], label='Validation')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Train')
        axes[1, 1].plot(self.history.history['val_recall'], label='Validation')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'{model_name}_training_history.png'), dpi=300)
        print(f"Training history plot saved to: {self.output_dir}/{model_name}_training_history.png")
        plt.close()

    def plot_confusion_matrix(self, cm, model_name):
        """
        Plot and save confusion matrix.

        Args:
            cm: Confusion matrix
            model_name: Name of the trained model
        """
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'{model_name}_confusion_matrix.png'), dpi=300)
        print(f"Confusion matrix saved to: {self.output_dir}/{model_name}_confusion_matrix.png")
        plt.close()


def main():
    """
    Main training function.
    """
    parser = argparse.ArgumentParser(description='Train Trochoidal CNN for laser pattern recognition')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--model_type', type=str, default='custom',
                       choices=['custom', 'resnet', 'lightweight'],
                       help='Type of CNN model to train')
    parser.add_argument('--input_size', type=int, default=224,
                       help='Input image size (will be input_size x input_size)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--output_dir', type=str, default='./models',
                       help='Directory to save models and results')
    parser.add_argument('--validation_split', type=float, default=0.15,
                       help='Validation data split ratio')
    parser.add_argument('--test_split', type=float, default=0.15,
                       help='Test data split ratio')

    args = parser.parse_args()

    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)

    # Print configuration
    print("="*60)
    print("Trochoidal Laser Pattern Recognition - CNN Training")
    print("="*60)
    print(f"Configuration:")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Model type: {args.model_type}")
    print(f"  Input size: {args.input_size}x{args.input_size}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Output directory: {args.output_dir}")
    print("="*60)

    # Create trainer
    input_shape = (args.input_size, args.input_size, 3)
    trainer = TrochoidalCNNTrainer(
        data_dir=args.data_dir,
        model_type=args.model_type,
        input_shape=input_shape,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        output_dir=args.output_dir
    )

    # Prepare data
    trainer.prepare_data(
        validation_split=args.validation_split,
        test_split=args.test_split
    )

    # Build model
    trainer.build_model()

    # Train model
    model_name = trainer.train()

    # Plot training history
    trainer.plot_training_history(model_name)

    # Evaluate model
    trainer.evaluate(model_name)

    print("\n" + "="*60)
    print("Training completed successfully!")
    print(f"Model saved in: {args.output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
