<div align="center">
  <h1>📜 Generative AI Text Generation</h1>
  <p><i>A character-level LSTM neural network trained to write like William Shakespeare.</i></p>
  
  ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
  ![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
  ![NumPy](https://img.shields.io/badge/Numpy-777BB4?style=for-the-badge&logo=numpy&logoColor=white)
</div>

<br />

> **Generative AI** is everywhere, but how does it actually learn to write? This project builds a Deep Learning text generator entirely from scratch. By analyzing over 1 million characters of Shakespearean plays, the AI learns spelling, grammar, and style—character by character.

---

## ✨ Project Highlights

- 🧠 **Character-Level Learning**: Bypasses traditional word-level limits, allowing the AI to learn spelling inherently and invent unique words.
- ⚡ **Optimized Inference**: Utilizes rapid functional execution in Keras 3 to generate text up to 100x faster than standard prediction loops.
- 🧽 **Automated Pipeline**: From downloading raw text to filtering punctuation and vectorizing arrays, data is handled seamlessly.
- 🌡️ **Temperature Scaling**: Features adjustable "creativity" levels during generation (e.g., safe predictions vs. chaotic outputs).

---

## 🚀 Quick Start

Get the AI running on your local machine in under two minutes!

### 1. Install Dependencies
```bash
git clone https://github.com/aditi23garg/generative-ai-text-generation.git
cd generative-ai-text-generation

# Install TensorFlow and NumPy
pip install -r requirements.txt
```

### 2. Run the Pipeline
Execute the scripts in order to watch the AI learn and generate:

```bash
# 1. Download & clean the dataset
python data_preprocessing.py

# 2. Train the LSTM model
python train.py

# 3. Generate your own Shakespeare text!
python generate.py
```

---

## ⚙️ Architecture & Design Decisions

Designing a generative model requires balancing computational efficiency with linguistic accuracy. Here are the core architectural decisions made for this project:

### 1. Character-Level Tokenization over Word-Level
- **The Decision:** We opted to predict sequences character-by-character rather than word-by-word.
- **The Rationale:** Character-level models possess a much smaller vocabulary (in our case, 28 unique characters after filtering). This prevents the "out of vocabulary" (OOV) problem entirely and forces the model to learn the fundamental spelling of words, prefixes, and suffixes natively.

### 2. Trainable Embedding Layer
- **The Decision:** Utilizing a Keras `Embedding` layer at the input level.
- **The Rationale:** Instead of passing sparse one-hot encoded vectors directly to the LSTM, the Embedding layer maps the discrete character indices to dense vectors of fixed size (64). This dense representation helps the network learn semantic and structural relationships between characters (e.g., recognizing that vowels often behave similarly).

### 3. Stacked LSTM Architecture
- **The Decision:** Deploying two sequential LSTM layers with 128 units each.
- **The Rationale:** A single LSTM layer might only capture immediate short-term dependencies (e.g., matching a 'q' with a 'u'). A deeper, stacked architecture allows the network to build hierarchical representations—the first layer captures character combinations (syllables), while the second layer interprets longer grammatical structures (words and phrasing).

### 4. Temperature-Scaled Probabilistic Generation
- **The Decision:** Implementing a custom sampling function with a `temperature` parameter.
- **The Rationale:** Strictly picking the character with the highest probability (`argmax`) leads to highly repetitive, deterministic loops. By scaling the logits with a temperature parameter before applying Softmax, we inject controlled randomness. A higher temperature (1.0) creates creative chaos, while a lower temperature (0.5) generates conservative, highly probable English structures.

---

## 🔄 Development Workflow

The development process was broken down into five distinct phases, engineered for modularity and maintainability:

1. 🗄️ **Phase 1: Environment & Version Control Setup**
   - Initialized the Git repository and connected the remote origin.
   - Constructed a `.gitignore` to prevent massive datasets (`data/`) and multi-megabyte model checkpoints (`models/`) from cluttering the source code.

2. 🧹 **Phase 2: Data Acquisition & Preprocessing (`data_preprocessing.py`)**
   - Automatically downloads the ~1.1MB Shakespeare dataset from a TensorFlow Google Cloud bucket.
   - Normalizes the text by converting it to lowercase and stripping out all punctuation using the `string` module to shrink the vocabulary space.
   - Generates shifted input/target sequences of `seq_length=40`.
   - Vectorizes these sequences into numerical NumPy arrays and exports the vocabulary mapping as `vocab.json`.

3. 🏗️ **Phase 3: Model Design (`model.py`)**
   - Defines the core neural network leveraging Keras' `Sequential` API.
   - Compiles the model using `categorical_crossentropy` (perfect for one-hot encoded character targets) and the `Adam` optimizer for adaptive learning rates.

4. 🏋️‍♂️ **Phase 4: Training Pipeline (`train.py`)**
   - Ingests the processed tensors.
   - Implements a `ModelCheckpoint` callback to automatically save the best-performing model weights dynamically.
   - Implements `EarlyStopping` to halt training if the validation loss plateaus, preventing the model from overfitting.

5. 🗣️ **Phase 5: Text Generation (`generate.py`)**
   - Restores the trained `.keras` model and vocabulary JSON.
   - Ingests a seed string, maps it to integers, and iteratively generates predictions.
   - Outputs side-by-side evaluations at different temperature scales.

---

## 🚧 Challenges & Solutions

<details>
<summary><b>🔴 Challenge 1: Massive Inference Overhead</b></summary>
<br>

**The Issue:** During the text generation phase, predicting one character at a time using the standard `model.predict()` function was extraordinarily slow (taking over 2 minutes for a mere 100 characters on a CPU).

**The Solution:** `model.predict()` carries significant internal overhead designed for large batches and dataset pipelines. By bypassing the standard prediction loop and utilizing raw functional calls (`model(x_pred, training=False)`), the inference time was optimized by over 100x, allowing near-instantaneous text generation!
</details>

<details>
<summary><b>🔴 Challenge 2: Dataset Vocabulary Pollution</b></summary>
<br>

**The Issue:** The initial implementation included all punctuation marks natively found in the text, resulting in a vocabulary size of 39. While viable, it allowed the model to spend "computational budget" learning complex formatting (like newlines, colons, and brackets) rather than focusing purely on linguistic and alphabetical patterns.

**The Solution:** We introduced a rigid preprocessing step that utilized `str.translate` and `string.punctuation` to entirely cleanse the dataset. The vocabulary shrank to 28 characters (the alphabet + spaces + rare chars), tightening the learning parameters and improving structural coherence within fewer epochs.
</details>

<details>
<summary><b>🔴 Challenge 3: Balancing Training Time vs Quality</b></summary>
<br>

**The Issue:** Generating 100,000 sequences of length 40 is computationally expensive to train without a dedicated GPU.

**The Solution:** We sliced the dataset to a 10,000 sample subset and limited training to 5 epochs for rapid demonstration purposes. While this prevents the model from generating perfectly fluent English right out of the box, it successfully proved the architectural concept—the model began assembling vowels and consonants into readable pseudo-words within just 2 minutes of CPU training.
</details>

---

## 🎭 Sample AI Output

Curious what the AI sounds like? After only a few minutes of training, the model can generate structurally valid pseudo-English!

**Seed Phrase:** *"nd lands restored again be freely grante"*

> *nd lands restored again be freely granters the a cire cimias*

<br />

<div align="center">
  <i>Built with ❤️ using TensorFlow & Keras.</i>
</div>
