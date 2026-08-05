# 📜 Generative AI LSTM Text Generation

<div align="center">
  
  ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
  ![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
  ![NumPy](https://img.shields.io/badge/Numpy-777BB4?style=for-the-badge&logo=numpy&logoColor=white)
  ![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)

</div>

---

## 📖 Project Overview
This project is an end-to-end implementation of a Generative Artificial Intelligence (AI) model built from scratch. Specifically, it employs a character-level Long Short-Term Memory (LSTM) recurrent neural network (RNN) to generate coherent text based on the stylistic patterns of William Shakespeare.

The pipeline covers everything from automated raw data downloading and vocabulary tokenization to model architecture design, training, and probabilistic inference (text generation).

---

## 🚀 Getting Started (How to Run)

Follow these instructions to get a copy of the project up and running on your local machine for development and testing purposes.

### Prerequisites
Make sure you have Python 3.8+ installed. It's recommended to use a virtual environment.
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

### Installation
1. Clone the repository:
```bash
git clone https://github.com/aditi23garg/generative-ai-text-generation.git
cd generative-ai-text-generation
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

### Execution

**Step 1: Download and Preprocess Data**
This script will download Shakespeare's complete works, remove all punctuation, vectorize the characters, and save the mapped vocabulary.
```bash
python data_preprocessing.py
```

**Step 2: Train the Model**
This will build the LSTM architecture and begin training. The best model weights will be saved automatically to the `models/` directory. (Note: You can tweak `epochs` and `batch_size` inside this file).
```bash
python train.py
```

**Step 3: Generate Text**
Once trained, run the generation script to see the AI output novel text based on a random seed string!
```bash
python generate.py
```

---

## ⚙️ Architecture & Decisions

### 1. Character-Level Tokenization
**Decision:** We chose a character-level approach over a word-level approach.
**Rationale:** Character-level models possess a much smaller vocabulary (in our case, 28 unique characters after filtering). This prevents the "out of vocabulary" (OOV) problem entirely and allows the model to learn the spelling of words, prefixes, and punctuation inherently, producing unique (and sometimes entirely new) words.

### 2. Embedding Layer
**Decision:** Utilizing a trainable Keras `Embedding` layer.
**Rationale:** Instead of passing sparse one-hot encoded vectors directly to the LSTM, the Embedding layer maps the discrete character indices to dense vectors of fixed size (64). This dense representation helps the network learn semantic relationships between characters (e.g., vowels behaving similarly).

### 3. Stacked LSTM Architecture
**Decision:** Two sequential LSTM layers with 128 units each.
**Rationale:** A single LSTM layer might only capture immediate short-term dependencies (e.g., matching a 'q' with a 'u'). A deeper, stacked architecture allows the network to build hierarchical representations—the first layer captures character combinations (syllables), while the second layer learns longer grammatical structures (words and phrasing).

### 4. Temperature-Scaled Generation
**Decision:** Implementing a custom sampling function with a `temperature` parameter.
**Rationale:** When generating text, strictly picking the character with the highest probability (argmax) leads to highly repetitive, deterministic loops. By scaling the logits with a temperature parameter before applying Softmax, we can inject controlled randomness. A higher temperature (1.0) creates creative chaos, while a lower temperature (0.5) generates conservative, highly probable English structures.

---

## 🔄 Workflow

The development workflow was broken down into five distinct phases:

1. **Phase 1: Environment & Version Control Setup**
   - Initialized the Git repository and connected the remote origin.
   - Constructed a `.gitignore` to prevent massive datasets (`data/`) and model checkpoints (`models/`) from cluttering the codebase.

2. **Phase 2: Data Acquisition & Preprocessing (`data_preprocessing.py`)**
   - Automatically downloads the ~1.1MB Shakespeare dataset from a TensorFlow Google Cloud bucket if it's not present locally.
   - Normalizes the text by converting it entirely to lowercase and stripping out all punctuation (using the `string` module).
   - Generates shifted input/target sequences of `seq_length=40`.
   - Vectorizes these sequences into numerical arrays and saves the character-to-index vocabulary mapping as a `vocab.json` file.

3. **Phase 3: Model Design (`model.py`)**
   - Defines the core neural network leveraging `Sequential`.
   - Compiles the model using `categorical_crossentropy` (perfect for one-hot encoded character targets) and the `Adam` optimizer for adaptive learning rates.

4. **Phase 4: Training Pipeline (`train.py`)**
   - Loads the processed tensors.
   - Uses a `ModelCheckpoint` callback to automatically save the best-performing model weights dynamically.
   - Applies `EarlyStopping` to halt training if the validation loss plateaus, preventing the model from memorizing the dataset (overfitting).

5. **Phase 5: Text Generation (`generate.py`)**
   - Restores the trained model and vocabulary.
   - Takes a seed string and iteratively generates 100+ predictions.
   - Evaluates performance across different temperatures (e.g., 0.5 vs 1.0).

---

## 🚧 Challenges & Solutions

### Challenge 1: Massive Inference Overhead in Keras 3
**Issue:** During the text generation phase, predicting one character at a time using `model.predict()` was extraordinarily slow (taking over 2 minutes for a mere 100 characters on a CPU).
**Solution:** `model.predict()` carries significant overhead designed for large batches and dataset pipelines. By bypassing the standard prediction loop and utilizing raw functional calls (`model(x_pred, training=False)`), the inference time was optimized by over 100x, allowing near-instantaneous text generation.

### Challenge 2: Dataset Vocabulary Size
**Issue:** The initial implementation included all punctuation marks, resulting in a vocabulary size of 39. While perfectly viable, it allowed the model to spend "computational budget" learning complex formatting (like newlines and colons) rather than focusing purely on linguistic patterns.
**Solution:** We introduced a rigid preprocessing step that utilized `str.translate` and `string.punctuation` to entirely cleanse the dataset. The vocabulary shrank to 28 characters, tightening the learning parameters and improving structural coherence within fewer epochs.

### Challenge 3: Balancing Training Time and Quality
**Issue:** Generating 100,000 sequences of length 40 is computationally expensive to train without a dedicated GPU.
**Solution:** We sliced the dataset to a 10,000 sample subset and limited training to 5 epochs for demonstration purposes. While this prevents the model from generating perfectly fluent English, it successfully proved the architectural concept—the model began assembling vowels and consonants into readable pseudo-words within 2 minutes of CPU training.
