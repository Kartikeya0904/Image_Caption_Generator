import os
import random
import numpy as np
import pickle
import matplotlib.pyplot as plt
import nltk
from nltk.translate.bleu_score import corpus_bleu
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from feature_extractor import extract_features
from text_preprocessing import preprocess_captions

# Load necessary files
model_path = "model.keras"
tokenizer_path = "tokenizer.pkl"
feature_extractor_path = "feature_extractor.keras"
test_data_path = "C:/ic3/captions.txt"
image_folder = "C:/ic3/Images"
max_length = 34  # Adjust based on training

# Load trained model & tokenizer
caption_model = load_model(model_path)
feature_extractor = load_model(feature_extractor_path)

with open(tokenizer_path, "rb") as f:
    tokenizer = pickle.load(f)

# Load test dataset
test_data = preprocess_captions(test_data_path)
test_images = test_data["image"].unique()

# Select 5 random test images
random_images = random.sample(list(test_images), 5)

# Function to generate captions
def generate_caption(image_path):
    """Generates a caption for a given image."""
    img = load_img(image_path, target_size=(224, 224))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    
    image_features = feature_extractor.predict(img, verbose=0)
    in_text = "startseq"
    
    for _ in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = caption_model.predict([image_features, sequence], verbose=0)
        word = tokenizer.index_word.get(np.argmax(yhat), None)
        if word is None or word == "endseq":
            break
        in_text += " " + word
    
    return in_text.replace("startseq", "").replace("endseq", "").strip()

# Evaluate BLEU scores
actual_captions = []
predicted_captions = []

for image_name in random_images:
    image_path = os.path.join(image_folder, image_name)
    
    # Generate caption
    predicted_caption = generate_caption(image_path)
    
    # Get actual captions (all captions related to the image)
    actual = test_data[test_data["image"] == image_name]["caption"].tolist()
    actual = [caption.split() for caption in actual]  # Tokenize ground-truth captions
    
    # Store results
    predicted_captions.append(predicted_caption.split())  # Tokenized predicted caption
    actual_captions.append(actual)

    # Display image & generated caption
    img = load_img(image_path, target_size=(224, 224))
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Predicted: {predicted_caption}", fontsize=12, color="blue")
    plt.show()

# Calculate BLEU scores
bleu1 = corpus_bleu(actual_captions, predicted_captions, weights=(1.0, 0, 0, 0))
bleu2 = corpus_bleu(actual_captions, predicted_captions, weights=(0.5, 0.5, 0, 0))
bleu3 = corpus_bleu(actual_captions, predicted_captions, weights=(0.33, 0.33, 0.33, 0))
bleu4 = corpus_bleu(actual_captions, predicted_captions, weights=(0.25, 0.25, 0.25, 0.25))

# Display BLEU scores
print(f"BLEU-1: {bleu1:.4f}")
print(f"BLEU-2: {bleu2:.4f}")
print(f"BLEU-3: {bleu3:.4f}")
print(f"BLEU-4: {bleu4:.4f}")
