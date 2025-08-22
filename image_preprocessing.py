import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.densenet import preprocess_input

def read_image(image_path, img_size=224):
    """Loads and preprocesses an image for the model."""
    img = load_img(image_path, target_size=(img_size, img_size))
    img = img_to_array(img) / 255.0  # Normalize pixel values
    return np.expand_dims(img, axis=0)  # Add batch dimension
