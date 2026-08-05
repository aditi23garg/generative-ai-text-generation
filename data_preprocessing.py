import os
import urllib.request
import numpy as np
import tensorflow as tf

import string

def load_data(url="https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt", filepath="shakespeare.txt"):
    """
    Downloads and loads the text dataset.
    
    Args:
        url (str): The URL to download the dataset from.
        filepath (str): The local path where the file will be saved.
        
    Returns:
        str: The full text from the dataset, converted to lowercase with all punctuation removed.
    """
    if not os.path.exists(filepath):
        print(f"Downloading dataset from {url}...")
        urllib.request.urlretrieve(url, filepath)
    
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    translator = str.maketrans('', '', string.punctuation)
    text = text.translate(translator)
    
    # We will also remove newlines so the output is purely alphabetical/spaces
    text = text.replace('\n', ' ').replace('\r', '')

    
    print(f"Total characters in dataset: {len(text)}")
    return text

def preprocess_data(text, seq_length=40, step=3):
    """
    Tokenizes characters and prepares sequences for LSTM training.
    
    This function processes the clean text into sequences of characters (x) and 
    their corresponding next character (y).
    
    Args:
        text (str): The clean string to process.
        seq_length (int): Number of characters in each input sequence.
        step (int): Number of characters to skip between sequences (stride).
        
    Returns:
        tuple: (x, y, chars, char_indices, indices_char)
            x: Input sequences (numpy array of integers).
            y: Target next character (one-hot encoded numpy array).
            chars: Sorted list of unique characters (the vocabulary).
            char_indices: Dictionary mapping characters to integer indices.
            indices_char: Dictionary mapping integer indices to characters.
    """
    # Unique characters in the text
    chars = sorted(list(set(text)))
    char_indices = dict((c, i) for i, c in enumerate(chars))
    indices_char = dict((i, c) for i, c in enumerate(chars))
    
    print(f"Total unique characters (vocab size): {len(chars)}")
    
    # Prepare sequences
    sentences = []
    next_chars = []
    for i in range(0, len(text) - seq_length, step):
        sentences.append(text[i : i + seq_length])
        next_chars.append(text[i + seq_length])
        
    print(f"Number of sequences: {len(sentences)}")
    
    # Vectorize
    # Since dataset is large, we can limit the size for faster training in this example
    MAX_SEQUENCES = 100000 
    sentences = sentences[:MAX_SEQUENCES]
    next_chars = next_chars[:MAX_SEQUENCES]
    
    x = np.zeros((len(sentences), seq_length), dtype=np.int32)
    y = np.zeros((len(sentences), len(chars)), dtype=np.float32)
    
    for i, sentence in enumerate(sentences):
        for t, char in enumerate(sentence):
            x[i, t] = char_indices[char]
        y[i, char_indices[next_chars[i]]] = 1.0
        
    return x, y, chars, char_indices, indices_char

if __name__ == "__main__":
    text = load_data()
    x, y, chars, char_indices, indices_char = preprocess_data(text)
    
    print(f"Input shape (x): {x.shape}")
    print(f"Output shape (y): {y.shape}")
    
    # Save the processed items (optional, but good for modularity)
    if not os.path.exists("data"):
        os.makedirs("data")
    np.save("data/x.npy", x)
    np.save("data/y.npy", y)
    
    # Save vocab mappings
    import json
    with open("data/vocab.json", "w") as f:
        json.dump({
            "chars": chars,
            "char_indices": char_indices,
            "indices_char": {int(k): v for k, v in indices_char.items()}
        }, f)
        
    print("Preprocessing complete. Data saved to 'data/' folder.")
