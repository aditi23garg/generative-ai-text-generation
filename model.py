import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.optimizers import Adam

def build_model(vocab_size, seq_length):
    """
    Builds an LSTM neural network model for text generation.
    
    The architecture is designed to learn patterns in sequences of characters.
    - Embedding Layer: Maps discrete character indices to dense vectors of fixed size (64).
    - LSTM Layers: Two stacked LSTM layers with 128 units each. The first returns 
                   sequences so the second can process the full temporal output.
    - Dense Layer: A fully connected layer with Softmax activation that outputs 
                   a probability distribution over the vocabulary.
                   
    Args:
        vocab_size (int): Number of unique characters in the dataset.
        seq_length (int): Length of the input sequences.
        
    Returns:
        tf.keras.Model: The compiled Keras model ready for training.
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
