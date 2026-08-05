import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.optimizers import Adam

def build_model(vocab_size, seq_length):
    """
    Builds an LSTM model for text generation.
    Since we are feeding characters encoded as integer sequences if we use an Embedding layer,
    Wait, in `data_preprocessing.py`, we actually one-hot encoded `y` but `x` is integer encoded.
    Let's check data_preprocessing.py:
    x[i, t] = char_indices[char]
    y[i, char_indices[next_chars[i]]] = 1.0
    So x is integer encoded (shape: [samples, seq_length]), y is one-hot encoded (shape: [samples, vocab_size]).
    This is perfect for an Embedding layer.
    """
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=64, input_length=seq_length),
        LSTM(128, return_sequences=True),
        LSTM(128),
        Dense(vocab_size, activation='softmax')
    ])
    
    # We use categorical crossentropy because y is one-hot encoded
    model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.005), metrics=['accuracy'])
    return model

if __name__ == "__main__":
    # Test the model build
    model = build_model(vocab_size=40, seq_length=40)
    model.summary()
