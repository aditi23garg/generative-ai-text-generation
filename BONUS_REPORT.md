# Bonus: Architecture Experimentation Report

This report discusses how varying the hyperparameters and model architecture affects the generative capability of the LSTM.

## 1. Sequence Length Variations
**Current Implementation**: `seq_length = 40`
- **Impact**: A sequence length of 40 characters gives the model enough context to learn standard English word structures and simple spelling rules (e.g., "th", "ing", "ly"). 
- **Longer Sequences (e.g., 100)**: If increased to 100, the model gains a broader context window, allowing it to remember subject-verb agreement or character names across sentences. However, this drastically increases training time and makes it harder for the recurrent gradient to propagate backwards (vanishing gradient problem).
- **Shorter Sequences (e.g., 10)**: The model will only learn to guess the immediate next character based on a few preceding letters. It might spell small words correctly but will fail to produce coherent sentences.

## 2. Deeper LSTM Layers
**Current Implementation**: 2 Stacked LSTM Layers (128 units each)
- **Impact**: Stacking two LSTM layers allows the network to build hierarchical representations of the text. The first layer might learn character combinations (syllables), while the second layer learns grammatical combinations (words).
- **More Layers (e.g., 4 LSTMs)**: Deepening the network can increase its capacity to generate long-term dependencies. However, in small text generation tasks, it is highly prone to overfitting unless heavy dropout is used. It also significantly slows down training and inference.
- **Wider Layers (e.g., 512 units)**: Increasing the hidden state size allows the model to memorize more specific training sequences, capturing complex structural nuances. This requires a large dataset (like the full Shakespeare corpus) to avoid simply memorizing the dataset (overfitting).

## 3. Temperature Scaling
**Current Implementation**: Tested at `0.5` and `1.0`
- **Temperature = 1.0**: The original probability distribution is used. This results in more creative, sometimes chaotic text that features diverse vocabulary but makes more spelling mistakes.
- **Temperature = 0.5**: The probabilities are scaled to heavily favor the most likely predictions. The output text is much safer and more structurally sound, but can become repetitive and dull (e.g., repeating the same phrase like "the king is the king").
