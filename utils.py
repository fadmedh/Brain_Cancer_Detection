"""
Utility Functions for Brain Cancer Detection Project.
This module provides functions for loading, preprocessing MRI images to match
ResNet50 requirements, and running predictions using the trained binary model.
"""

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

def preprocess_mri_image(image_path_or_file, target_size=(224, 224)):
    """
    Loads and preprocesses an MRI image to match ResNet50 input requirements.
    
    Args:
        image_path_or_file: A path to the image file, or a file-like object (e.g., from Streamlit uploader).
        target_size: A tuple representing the target size (height, width).
        
    Returns:
        A preprocessed numpy array of shape (1, target_size[0], target_size[1], 3)
        ready to be fed into the Keras model.
    """
    # Load the image using PIL and ensure it is in RGB format
    # (ResNet50 expects 3 color channels)
    img = Image.open(image_path_or_file).convert('RGB')
    
    # Resize to the target shape of (224, 224)
    img = img.resize(target_size)
    
    # Convert image to numpy array
    img_array = np.array(img, dtype=np.float32)
    
    # Add batch dimension: shape becomes (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Apply standard ResNet50 preprocessing
    # (Converts RGB to BGR and subtracts ImageNet mean pixel values)
    preprocessed_img = preprocess_input(img_array)
    
    return preprocessed_img

def predict_abnormality(model, preprocessed_image):
    """
    Runs model prediction on a preprocessed image and returns class label and confidence.
    
    The model is a binary classifier using a sigmoid activation function outputting a single value p.
    Class indices generated during Keras training are:
      - Class 0: 'abnormal' (Tumor detected)
      - Class 1: 'healthy' (No abnormality detected)
      
    Args:
        model: Loaded Keras model instance.
        preprocessed_image: Numpy array of shape (1, 224, 224, 3).
        
    Returns:
        dict: A dictionary containing:
            - 'class_id': 0 or 1
            - 'label': 'Healthy' or 'Abnormal (Tumor Detected)'
            - 'confidence': Percentage confidence (float)
            - 'raw_probability': Raw sigmoid output probability (float)
    """
    # Run model prediction
    raw_prediction = model.predict(preprocessed_image)
    raw_prob = float(raw_prediction[0][0])
    
    # Class mapping
    # Since 'abnormal' is index 0 and 'healthy' is index 1:
    # Probability p is the probability of class 1 ('healthy')
    if raw_prob < 0.5:
        # Predicts Class 0: Abnormal (Tumor)
        class_id = 0
        label = "Abnormal (Tumor Detected)"
        confidence = (1.0 - raw_prob) * 100.0
    else:
        # Predicts Class 1: Healthy
        class_id = 1
        label = "Healthy"
        confidence = raw_prob * 100.0
        
    return {
        'class_id': class_id,
        'label': label,
        'confidence': confidence,
        'raw_probability': raw_prob
    }
