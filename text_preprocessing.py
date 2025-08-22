import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer

def clean_text(text):
    """Cleans captions by removing unwanted characters and formatting."""
    text = text.lower().replace("[^A-Za-z]", "").replace("\s+", " ")
    text = " ".join([word for word in text.split() if len(word) > 1])
    return f"startseq {text} endseq"

def preprocess_captions(data_path):
    """Loads and preprocesses captions from a CSV file."""
    data = pd.read_csv(data_path)
    data["caption"] = data["caption"].apply(clean_text)
    return data

def create_tokenizer(captions):
    """Creates a tokenizer and fits it on the given captions."""
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(captions)
    return tokenizer
