"""
Trochoidal Laser Pattern Recognition CNN Model

This module defines a CNN architecture specifically designed for recognizing
trochoidal laser patterns in OAM (Orbital Angular Momentum) images.

The model uses a deep convolutional architecture with batch normalization
and dropout for robust pattern recognition.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50


class TrochoidalCNN:
    """
    CNN model for trochoidal laser pattern recognition.

    This model is designed to classify OAM mode patterns with different
    orbital angular momentum values.
    """

    def __init__(self, input_shape=(224, 224, 3), num_classes=10):
        """
        Initialize the Trochoidal CNN model.

        Args:
            input_shape: Tuple of (height, width, channels) for input images
            num_classes: Number of OAM mode classes to predict
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None

    def build_custom_cnn(self):
        """
        Build a custom CNN architecture optimized for trochoidal patterns.

        Architecture:
        - 5 Convolutional blocks with batch normalization
        - Max pooling for spatial dimension reduction
        - Dropout for regularization
        - Dense layers for classification

        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),

            # Block 1: Initial feature extraction
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Block 2: Feature refinement
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Block 3: Deep feature learning
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),

            # Block 4: High-level feature extraction
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),

            # Block 5: Final feature maps
            layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),

            # Classification head
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        self.model = model
        return model

    def build_resnet_transfer(self):
        """
        Build a transfer learning model using ResNet50 backbone.

        Uses pre-trained ResNet50 with custom classification head.
        Good for leveraging pre-trained features.

        Returns:
            Compiled Keras model
        """
        # Load pre-trained ResNet50 without top layers
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )

        # Freeze base model layers initially
        base_model.trainable = False

        # Build model with custom head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        self.model = model
        return model

    def build_lightweight_cnn(self):
        """
        Build a lightweight CNN for faster training and inference.

        Suitable for resource-constrained environments or quick experiments.

        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            layers.Input(shape=self.input_shape),

            # Block 1
            layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),

            # Block 2
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),

            # Block 3
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),

            # Block 4
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.4),

            # Classification
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        self.model = model
        return model

    def compile_model(self, learning_rate=0.001, optimizer='adam'):
        """
        Compile the model with optimizer and loss function.

        Args:
            learning_rate: Learning rate for the optimizer
            optimizer: Optimizer name ('adam', 'sgd', 'rmsprop')
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_* method first.")

        # Select optimizer
        if optimizer == 'adam':
            opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer == 'sgd':
            opt = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        elif optimizer == 'rmsprop':
            opt = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            opt = optimizer

        # Compile model
        self.model.compile(
            optimizer=opt,
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )

    def get_model(self):
        """
        Get the compiled model.

        Returns:
            Compiled Keras model
        """
        return self.model

    def summary(self):
        """
        Print model architecture summary.
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_* method first.")
        return self.model.summary()


def create_trochoidal_cnn(model_type='custom', input_shape=(224, 224, 3),
                          num_classes=10, learning_rate=0.001):
    """
    Factory function to create and compile a trochoidal CNN model.

    Args:
        model_type: Type of model ('custom', 'resnet', 'lightweight')
        input_shape: Input image shape
        num_classes: Number of classification classes
        learning_rate: Learning rate for optimizer

    Returns:
        Compiled Keras model
    """
    cnn = TrochoidalCNN(input_shape=input_shape, num_classes=num_classes)

    if model_type == 'custom':
        cnn.build_custom_cnn()
    elif model_type == 'resnet':
        cnn.build_resnet_transfer()
    elif model_type == 'lightweight':
        cnn.build_lightweight_cnn()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    cnn.compile_model(learning_rate=learning_rate)

    return cnn.get_model()


if __name__ == "__main__":
    # Example usage
    print("Creating Custom CNN model...")
    model = create_trochoidal_cnn(model_type='custom')
    print("\nModel architecture:")
    model.summary()

    print("\n" + "="*50)
    print("Model created successfully!")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
    print(f"Total parameters: {model.count_params():,}")
