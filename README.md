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

## 🛠️ How It Works

The AI relies on a **Stacked LSTM (Long Short-Term Memory)** architecture to remember context over time:

1. **Embedding**: Discrete characters are mapped into a dense 64-dimensional vector space.
2. **Deep Learning**: Two LSTM layers (128 units each) process the sequential data to understand linguistic hierarchy (syllables to words).
3. **Prediction**: A Dense Softmax layer outputs the mathematical probability of what the *next* character should be.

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

## 🎭 Sample AI Output

Curious what the AI sounds like? After only a few minutes of training, the model can generate structurally valid pseudo-English:

**Seed Phrase:** *"nd lands restored again be freely grante"*

> *nd lands restored again be freely granters the a cire cimias*

<br />

<div align="center">
  <i>Built with ❤️ using TensorFlow & Keras.</i>
</div>
