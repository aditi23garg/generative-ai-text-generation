import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import json
import random

def sample(preds, temperature=1.0):
    """Helper function to sample an index from a probability array."""
    preds = np.asarray(preds).astype('float64')
    # apply temperature
    preds = np.log(preds + 1e-7) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)

def generate_text(seed_text=None, length=200, temperature=1.0):
    # Load model and vocab
    model = load_model("models/lstm_model.keras")
    
    with open("data/vocab.json", "r") as f:
        vocab = json.load(f)
        
    chars = vocab['chars']
    char_indices = vocab['char_indices']
    indices_char = vocab['indices_char']
    # indices_char keys are loaded as strings from json, need to map back to int
    indices_char = {int(k): v for k, v in indices_char.items()}
    
    # We need to know the seq_length used during training
    # The model's embedding layer input length tells us that
    seq_length = model.layers[0].input_length
    
    if seed_text is None:
        # Load the original text to pick a random seed
        with open("shakespeare.txt", 'r', encoding='utf-8') as f:
            text = f.read().lower()
        start_index = random.randint(0, len(text) - seq_length - 1)
        seed_text = text[start_index: start_index + seq_length]
    else:
        # Pad or truncate seed text to seq_length
        seed_text = seed_text.lower()
        if len(seed_text) < seq_length:
            seed_text = seed_text.rjust(seq_length)
        elif len(seed_text) > seq_length:
            seed_text = seed_text[-seq_length:]
            
    print(f"--- Seed text: '{seed_text}' ---")
    
    generated = seed_text
    
    for _ in range(length):
        x_pred = np.zeros((1, seq_length))
        for t, char in enumerate(seed_text):
            x_pred[0, t] = char_indices.get(char, 0) # default to 0 if char not in vocab
            
        preds = model.predict(x_pred, verbose=0)[0]
        next_index = sample(preds, temperature)
        next_char = indices_char[next_index]
        
        generated += next_char
        seed_text = seed_text[1:] + next_char
        
    print(f"\n--- Generated Text (Temperature: {temperature}) ---\n")
    print(generated)
    print("\n-------------------------------------------------\n")

if __name__ == "__main__":
    generate_text(length=400, temperature=0.5)
    generate_text(length=400, temperature=1.0)
