import os
import numpy as np
from tqdm import tqdm
from tensorflow.keras.applications import DenseNet201
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

def extract_features(image_folder, img_size=224):
    """Extracts features from images using DenseNet201."""
    model = DenseNet201(weights="imagenet", include_top=False, pooling="avg")
    feature_extractor = Model(inputs=model.input, outputs=model.output)

    features = {}
    for image_name in tqdm(os.listdir(image_folder)):
        image_path = os.path.join(image_folder, image_name)
        img = load_img(image_path, target_size=(img_size, img_size))
        img = img_to_array(img) / 255.0
        img = np.expand_dims(img, axis=0)
        feature = feature_extractor.predict(img, verbose=0)
        features[image_name] = feature
    return features

def save_feature_extractor():
    """Saves the feature extractor model."""
    model = DenseNet201(weights="imagenet", include_top=False, pooling="avg")
    feature_extractor = Model(inputs=model.input, outputs=model.output)
    
    feature_extractor.save("feature_extractor.keras")  # Save the model
    print("Feature extractor saved as feature_extractor.keras")

# Call this function to save
save_feature_extractor()

