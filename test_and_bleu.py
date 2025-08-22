import os
import random
import numpy as np
import pandas as pd
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
import pickle

# Load saved models and tokenizer
model_path = "model.keras"
tokenizer_path = "tokenizer.pkl"
feature_extractor_path = "feature_extractor.keras"
image_directory = r"C:\ic1\Images"
captions_file = "C:/ic1/captions.txt"  # File containing actual captions

# Load actual captions
data = pd.read_csv(captions_file)

# Load trained models & tokenizer
caption_model = load_model(model_path)
feature_extractor = load_model(feature_extractor_path)

with open(tokenizer_path, "rb") as f:
    tokenizer = pickle.load(f)

# Get list of images and randomly select 10-15
image_files = data["image"].unique().tolist()
selected_images = random.sample(image_files, min(len(image_files), 15))

# Caption generation function
def generate_caption(image_path, max_length=34, img_size=224):
    img = load_img(image_path, target_size=(img_size, img_size))
    img = img_to_array(img) / 255.0  
    img = np.expand_dims(img, axis=0)
    image_features = feature_extractor.predict(img, verbose=0)  

    in_text = "startseq"
    for _ in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = caption_model.predict([image_features, sequence], verbose=0)
        yhat_index = np.argmax(yhat)
        word = tokenizer.index_word.get(yhat_index, None)
        if word is None:
            break
        in_text += " " + word
        if word == "endseq":
            break
    return in_text.replace("startseq", "").replace("endseq", "").strip()

# Compute BLEU Score
smoothie = SmoothingFunction().method1  # Smoothing function for BLEU
bleu1_scores, bleu2_scores, bleu3_scores, bleu4_scores = [], [], [], []

plt.figure(figsize=(15, 15))
for i, image_name in enumerate(selected_images):
    image_path = os.path.join(image_directory, image_name)
    generated_caption = generate_caption(image_path)

    # Get 5 actual captions for the image
    actual_captions = data[data["image"] == image_name]["caption"].tolist()
    references = [caption.lower().split() for caption in actual_captions]  # Tokenize references

    # Tokenize generated caption
    generated_caption_tokens = generated_caption.lower().split()

    # Compute BLEU scores
    bleu1 = sentence_bleu(references, generated_caption_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
    bleu2 = sentence_bleu(references, generated_caption_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
    bleu3 = sentence_bleu(references, generated_caption_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothie)
    bleu4 = sentence_bleu(references, generated_caption_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)

    bleu1_scores.append(bleu1)
    bleu2_scores.append(bleu2)
    bleu3_scores.append(bleu3)
    bleu4_scores.append(bleu4)

    # Display images with captions
    plt.subplot(4, 4, i + 1)
    img = load_img(image_path, target_size=(224, 224))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Pred: {generated_caption}\nBLEU-1: {bleu1:.2f}, BLEU-4: {bleu4:.2f}", fontsize=10, color='blue')

plt.tight_layout()
plt.show()

# Print average BLEU scores across all images
print(f"\n🔹 **Average BLEU Scores Across All Images:**")
print(f"BLEU-1: {np.mean(bleu1_scores):.2f}")
print(f"BLEU-2: {np.mean(bleu2_scores):.2f}")
print(f"BLEU-3: {np.mean(bleu3_scores):.2f}")
print(f"BLEU-4: {np.mean(bleu4_scores):.2f}")
