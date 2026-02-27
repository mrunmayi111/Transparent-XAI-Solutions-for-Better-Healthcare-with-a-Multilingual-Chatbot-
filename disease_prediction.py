import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import os
from PIL import Image
import cv2
import matplotlib.pyplot as plt

# Configure TensorFlow memory growth
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"GPU memory growth configuration error: {e}")

# Limit CPU memory usage
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(2)

class DiseasePredictor:
    def __init__(self, model_path):
        """
        Initialize the disease predictor with the model path
        """
        try:
            # Load model with custom_objects to handle any custom layers
            self.model = load_model(model_path, compile=False)
            # Compile the model with minimal memory usage
            self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            self.target_size = (150, 150)
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            raise

        
    def preprocess_image(self, image_path):
        """
        Preprocess the input image to match the model's expected format
        Args:
            image_path: Path to the MRI image file
        Returns:
            Preprocessed image array ready for model prediction
        """
        try:
            # Load and resize the image
            img = load_img(image_path, target_size=self.target_size)
            
            # Convert to array and normalize
            img_array = img_to_array(img)
            img_array = img_array / 255.0  # Rescale to [0, 1]
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)
            
            return img_array
        except Exception as e:
            print(f"Error preprocessing image: {str(e)}")
            return None
        
    def predict(self, image_path):
        """
        Make a prediction based on the input MRI image
        Args:
            image_path: Path to the MRI image file
        Returns:
            Dictionary containing prediction results:
            {
                "class": "Benign" or "Malignant",
                "confidence": float between 0 and 1,
                "probability": float between 0 and 1
            }
        """
        try:
            # Preprocess the image
            processed_image = self.preprocess_image(image_path)
            if processed_image is None:
                return None
            
            # Make prediction
            prediction = self.model.predict(processed_image)
            probability = float(prediction[0][0])
            
            # Determine class based on probability threshold
            predicted_class = "Malignant" if probability >= 0.5 else "Benign"
            
            return {
                "class": predicted_class,
                "confidence": probability,
                "probability": probability
            }
            
        except Exception as e:
            print(f"Error making prediction: {str(e)}")
            return None

    def generate_gradcam(self, img_path, output_path=None):
        """
        Generate GradCAM visualization for the input image
        Args:
            img_path: Path to the input image
            output_path: Path to save the heatmap visualization
        Returns:
            Tuple of (original image, heatmap image)
        """
        try:
            # Load and preprocess image
            img = load_img(img_path, target_size=self.target_size)
            img_array = img_to_array(img) / 255.0
            img_array_expanded = np.expand_dims(img_array, axis=0)

            # Get last convolutional layer
            last_conv_layer = next(layer for layer in self.model.layers[::-1] 
                                if isinstance(layer, tf.keras.layers.Conv2D))

            # Create gradient model
            grad_model = tf.keras.models.Model(
                inputs=[self.model.inputs],
                outputs=[last_conv_layer.output, self.model.output]
            )

            # Compute gradients
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(img_array_expanded)
                pred_index = tf.argmax(predictions[0])
                loss = predictions[:, pred_index]

            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

            # Create heatmap
            conv_outputs = conv_outputs[0].numpy()
            heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap).numpy()
            heatmap = np.maximum(heatmap, 0)
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

            # Resize and process heatmap
            heatmap = cv2.resize(heatmap, (img_array.shape[1], img_array.shape[0]))
            heatmap = np.uint8(255 * heatmap)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

            # Superimpose on original image
            superimposed_img = cv2.addWeighted(
                cv2.cvtColor(img_array.astype('uint8'), cv2.COLOR_RGB2BGR), 
                0.6,
                heatmap,
                0.4,
                0
            )

            # Create visualization
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(img_array)
            plt.title('Original Image')
            plt.axis('off')

            plt.subplot(1, 2, 2)
            plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
            plt.title('Grad-CAM Heatmap')
            plt.axis('off')

            plt.tight_layout()
            
            if output_path:
                plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
            plt.close()

            return img_array, superimposed_img

        except Exception as e:
            print(f"Error generating GradCAM: {str(e)}")
            return None, None

# Example usage:
# predictor = DiseasePredictor('models/disease_model_1.h5')
# result = predictor.predict('path/to/mri/image.jpg') 
# original_img, heatmap = predictor.generate_gradcam('path/to/mri/image.jpg', 'output_heatmap.jpg') 