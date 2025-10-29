"""
Inference script for Trochoidal Laser Pattern Recognition CNN

This script performs inference on single images or batch of images using
a trained CNN model for OAM pattern recognition.

Usage:
    # Single image prediction
    python predict_trochoidal_cnn.py --model_path ./models/model.h5 --image_path ./test_image.png

    # Batch prediction
    python predict_trochoidal_cnn.py --model_path ./models/model.h5 --image_dir ./test_images/

    # With visualization
    python predict_trochoidal_cnn.py --model_path ./models/model.h5 --image_path ./test_image.png --visualize
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import json


class TrochoidalCNNPredictor:
    """
    Predictor class for trochoidal laser pattern recognition.
    """

    def __init__(self, model_path, input_size=224):
        """
        Initialize the predictor.

        Args:
            model_path: Path to trained model file (.h5)
            input_size: Input image size (height and width)
        """
        self.model_path = model_path
        self.input_size = input_size
        self.model = None
        self.class_names = None

        # Load model
        self.load_model()

    def load_model(self):
        """
        Load the trained model.
        """
        print(f"Loading model from: {self.model_path}")
        self.model = load_model(self.model_path)
        print("Model loaded successfully!")

        # Try to infer class names
        # Assuming standard OAM mode naming: mode_-5, mode_-4, ..., mode_4
        num_classes = self.model.output_shape[1]
        start_mode = -(num_classes // 2)
        self.class_names = [f"mode_{start_mode + i}" for i in range(num_classes)]
        print(f"Number of classes: {num_classes}")
        print(f"Class names: {self.class_names}")

    def preprocess_image(self, img_path):
        """
        Preprocess a single image for prediction.

        Args:
            img_path: Path to image file

        Returns:
            Preprocessed image array
        """
        # Load image
        img = image.load_img(img_path, target_size=(self.input_size, self.input_size))
        img_array = image.img_to_array(img)

        # If grayscale, convert to RGB
        if img_array.shape[-1] == 1:
            img_array = np.repeat(img_array, 3, axis=-1)

        # Normalize
        img_array = img_array / 255.0

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        return img_array

    def predict_single(self, img_path, top_k=3):
        """
        Predict the OAM mode for a single image.

        Args:
            img_path: Path to image file
            top_k: Number of top predictions to return

        Returns:
            Dictionary with prediction results
        """
        # Preprocess image
        img_array = self.preprocess_image(img_path)

        # Predict
        predictions = self.model.predict(img_array, verbose=0)[0]

        # Get top-k predictions
        top_indices = np.argsort(predictions)[::-1][:top_k]
        top_probs = predictions[top_indices]
        top_classes = [self.class_names[i] for i in top_indices]

        # Create result dictionary
        result = {
            'image_path': img_path,
            'predicted_class': top_classes[0],
            'confidence': float(top_probs[0]),
            'top_k_predictions': [
                {'class': cls, 'confidence': float(prob)}
                for cls, prob in zip(top_classes, top_probs)
            ],
            'all_predictions': {
                cls: float(prob) for cls, prob in zip(self.class_names, predictions)
            }
        }

        return result

    def predict_batch(self, image_dir, output_json=None):
        """
        Predict OAM modes for all images in a directory.

        Args:
            image_dir: Path to directory containing images
            output_json: Optional path to save results as JSON

        Returns:
            List of prediction results
        """
        # Get all image files
        image_files = [f for f in os.listdir(image_dir)
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

        if not image_files:
            print(f"No image files found in {image_dir}")
            return []

        print(f"Found {len(image_files)} images")

        # Predict for each image
        results = []
        for img_file in image_files:
            img_path = os.path.join(image_dir, img_file)
            try:
                result = self.predict_single(img_path)
                results.append(result)
                print(f"✓ {img_file}: {result['predicted_class']} ({result['confidence']:.2%})")
            except Exception as e:
                print(f"✗ {img_file}: Error - {str(e)}")

        # Save results to JSON if specified
        if output_json:
            with open(output_json, 'w') as f:
                json.dump(results, f, indent=4)
            print(f"\nResults saved to: {output_json}")

        return results

    def visualize_prediction(self, img_path, result, save_path=None):
        """
        Visualize the prediction result.

        Args:
            img_path: Path to image file
            result: Prediction result dictionary
            save_path: Optional path to save the visualization
        """
        # Load original image
        img = Image.open(img_path)

        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Display image
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title(f"Input Image\n{os.path.basename(img_path)}")
        axes[0].axis('off')

        # Display top predictions
        top_k = result['top_k_predictions']
        classes = [pred['class'] for pred in top_k]
        confidences = [pred['confidence'] for pred in top_k]

        axes[1].barh(classes, confidences, color='skyblue')
        axes[1].set_xlabel('Confidence')
        axes[1].set_title('Top Predictions')
        axes[1].set_xlim([0, 1])

        # Add confidence values on bars
        for i, (cls, conf) in enumerate(zip(classes, confidences)):
            axes[1].text(conf + 0.02, i, f'{conf:.2%}', va='center')

        # Add main prediction text
        main_pred = result['predicted_class']
        main_conf = result['confidence']
        fig.suptitle(f"Predicted: {main_pred} (Confidence: {main_conf:.2%})",
                    fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        else:
            plt.show()

        plt.close()

    def visualize_all_probabilities(self, result, save_path=None):
        """
        Visualize probabilities for all classes.

        Args:
            result: Prediction result dictionary
            save_path: Optional path to save the visualization
        """
        all_preds = result['all_predictions']
        classes = list(all_preds.keys())
        probabilities = list(all_preds.values())

        plt.figure(figsize=(12, 6))
        bars = plt.bar(classes, probabilities, color='steelblue', alpha=0.7)

        # Highlight the predicted class
        predicted_idx = classes.index(result['predicted_class'])
        bars[predicted_idx].set_color('crimson')

        plt.xlabel('OAM Mode')
        plt.ylabel('Probability')
        plt.title(f"Prediction Probabilities for All Classes\n"
                 f"Predicted: {result['predicted_class']} ({result['confidence']:.2%})")
        plt.xticks(rotation=45)
        plt.ylim([0, 1])
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Probability visualization saved to: {save_path}")
        else:
            plt.show()

        plt.close()


def main():
    """
    Main inference function.
    """
    parser = argparse.ArgumentParser(description='Predict trochoidal laser patterns using trained CNN')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model file (.h5)')
    parser.add_argument('--image_path', type=str,
                       help='Path to single image for prediction')
    parser.add_argument('--image_dir', type=str,
                       help='Path to directory containing images for batch prediction')
    parser.add_argument('--input_size', type=int, default=224,
                       help='Input image size (must match training)')
    parser.add_argument('--top_k', type=int, default=3,
                       help='Number of top predictions to show')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize prediction results')
    parser.add_argument('--output_json', type=str,
                       help='Path to save prediction results as JSON')
    parser.add_argument('--output_viz', type=str,
                       help='Path to save visualization image')

    args = parser.parse_args()

    # Validate arguments
    if not args.image_path and not args.image_dir:
        parser.error("Either --image_path or --image_dir must be specified")

    if args.image_path and args.image_dir:
        parser.error("Cannot specify both --image_path and --image_dir")

    # Print configuration
    print("="*60)
    print("Trochoidal Laser Pattern Recognition - Inference")
    print("="*60)
    print(f"Model: {args.model_path}")
    print(f"Input size: {args.input_size}x{args.input_size}")
    print("="*60)

    # Create predictor
    predictor = TrochoidalCNNPredictor(
        model_path=args.model_path,
        input_size=args.input_size
    )

    # Single image prediction
    if args.image_path:
        print(f"\nPredicting for: {args.image_path}")
        result = predictor.predict_single(args.image_path, top_k=args.top_k)

        # Print results
        print("\n" + "="*60)
        print("Prediction Results:")
        print("="*60)
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"\nTop {args.top_k} Predictions:")
        for i, pred in enumerate(result['top_k_predictions'], 1):
            print(f"  {i}. {pred['class']}: {pred['confidence']:.2%}")
        print("="*60)

        # Save results to JSON if specified
        if args.output_json:
            with open(args.output_json, 'w') as f:
                json.dump(result, f, indent=4)
            print(f"\nResults saved to: {args.output_json}")

        # Visualize if requested
        if args.visualize or args.output_viz:
            print("\nGenerating visualization...")
            predictor.visualize_prediction(
                args.image_path,
                result,
                save_path=args.output_viz
            )
            predictor.visualize_all_probabilities(
                result,
                save_path=args.output_viz.replace('.png', '_probs.png') if args.output_viz else None
            )

    # Batch prediction
    elif args.image_dir:
        print(f"\nBatch prediction for directory: {args.image_dir}")
        results = predictor.predict_batch(
            args.image_dir,
            output_json=args.output_json
        )

        # Print summary
        print("\n" + "="*60)
        print("Batch Prediction Summary:")
        print("="*60)
        print(f"Total images processed: {len(results)}")
        if results:
            avg_confidence = np.mean([r['confidence'] for r in results])
            print(f"Average confidence: {avg_confidence:.2%}")

            # Class distribution
            predicted_classes = [r['predicted_class'] for r in results]
            unique_classes, counts = np.unique(predicted_classes, return_counts=True)
            print("\nPredicted class distribution:")
            for cls, count in zip(unique_classes, counts):
                print(f"  {cls}: {count}")
        print("="*60)


if __name__ == "__main__":
    main()
