import os
import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from model import build_model
import json

def train():
    """
    Loads preprocessed dataset, compiles the LSTM model, and trains it.
    
    This function utilizes ModelCheckpoint to save the best model weights based
    on validation loss, and EarlyStopping to halt training if the model stops improving.
    """
    # Load dataset
    print("Loading preprocessed data...")
    x = np.load("data/x.npy")
    y = np.load("data/y.npy")
    
    with open("data/vocab.json", "r") as f:
        vocab = json.load(f)
    
    vocab_size = len(vocab['chars'])
    seq_length = x.shape[1]
    
    print(f"Data shape: x={x.shape}, y={y.shape}")
    print(f"Vocab size: {vocab_size}, Sequence length: {seq_length}")
    
    # Validation split handled in model.fit (or we can manually split, we'll use validation_split)
    
    # Build model
    model = build_model(vocab_size, seq_length)
    model.summary()
    
    # Callbacks
    if not os.path.exists("models"):
        os.makedirs("models")
        
    checkpoint = ModelCheckpoint(
        "models/lstm_model.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=3,
        verbose=1,
        restore_best_weights=True
    )
    
    # Train model (using small epochs/batch_size for demonstration purposes to avoid timeouts)
    print("Starting training...")
    
    # Take a smaller slice of data for faster training demonstration
    x_train = x[:10000]
    y_train = y[:10000]
    
    model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=5,
        validation_split=0.1,
        callbacks=[checkpoint, early_stopping]
    )
    
    print("Training completed.")

if __name__ == "__main__":
    train()
