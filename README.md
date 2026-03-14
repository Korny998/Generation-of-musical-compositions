# Neural Networks for Musical Composition Generation

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/tensorflow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A simple deep learning project demonstrating how an **LSTM-based neural network** can be used for **symbolic music generation** from MIDI files.

The project downloads a classical music dataset, extracts note and chord sequences, trains a recurrent neural network, and generates new musical phrases inspired by works from:

- Bach
- Beethoven
- Tchaikovsky

The goal is to illustrate how deep learning models can capture **temporal structure in symbolic musical sequences**.

---

# Project Structure

```bash
├── constants.py        # Global configuration and preprocessing constants
├── dataset.py          # Dataset download, MIDI parsing, tokenization, and sequence creation
├── model.py            # LSTM neural network architecture
├── train.py            # Training pipeline and music generation function
├── visualization.py    # Training history plots
├── requirements.txt    # Python dependencies
├── LICENSE             # License file
├── venv/               # Virtual environment (not tracked)
└── README.md           # Project documentation
```

---

# Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Model Architecture](#model-architecture)
- [Training Pipeline](#training-pipeline)
- [Music Generation](#music-generation)
- [Visualization](#visualization)
- [License](#license)

---

# Installation

## 1. Clone the repository

```bash
git clone https://github.com/Korny998/Generation-of-musical-compositions.git
cd Generation-of-musical-compositions
```

## 2. Create a virtual environment

```bash
python -m venv venv
```

## 3. Activate the environment

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

## 4. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Note:

`TensorFlow` is used by the project and should be installed in the environment if it is not already available.

Example:

```bash
pip install tensorflow
```

---

# Usage

To train the model, plot the training history, and generate a short musical sequence, run:

```bash
python train.py
```

The script will automatically:

1. Download the classical MIDI dataset if it is missing
2. Parse MIDI files with `music21`
3. Convert notes and chords into token sequences
4. Build training windows of fixed length
5. Train the LSTM model
6. Plot training accuracy and loss
7. Generate a new musical sequence

---

# Dataset

The project uses a classical MIDI dataset containing works by several composers.

Source:

```text
https://storage.yandexcloud.net/academy.ai/classical-music-midi.zip
```

Composers currently selected in [`constants.py`](./constants.py):

- `Bach`
- `Beethoven`
- `Tchaikovsky`

The dataset is downloaded dynamically using `requests` and parsed with `music21`.

---

# Data Preprocessing

The preprocessing pipeline is implemented in [`dataset.py`](./dataset.py).

### 1. Dataset Download and Extraction

If the dataset folder is missing, the archive is downloaded and extracted automatically.

---

### 2. MIDI Parsing

Each `.mid` file is loaded using:

```python
converter.parse(midi_path)
```

This converts raw MIDI files into structured `music21` objects.

---

### 3. Note and Chord Tokenization

The project converts music into symbolic tokens:

- single notes are stored as pitch strings, for example `C4`
- chords are stored as dot-separated pitch-class values, for example `0.4.7`

This creates a token sequence called the corpus.

---

### 4. Rare Token Filtering

Only tokens with frequency greater than or equal to:

```python
MIN_TOKEN_FREQUENCY = 100
```

are kept.

This reduces noise and shrinks the output vocabulary.

---

### 5. Sequence Generation for Training

Training samples are created using sliding windows of length:

```python
LENGTH = 40
```

Each input sequence contains 40 previous tokens, and the target is the next token.

---

### 6. Normalization and One-Hot Encoding

- input sequences are reshaped to `(samples, LENGTH, 1)`
- token indices are normalized to `[0, 1]`
- targets are converted using `to_categorical(...)`

---

### 7. Train / Seed Split

The processed data is split using:

```python
train_test_split(..., test_size=0.2, random_state=42)
```

The training split is used for model fitting, and the seed split is used to start generation.

---

# Model Architecture

The neural network architecture is defined in [`model.py`](./model.py).

Architecture:

```text
Input(shape=(LENGTH, 1))
LSTM(256, return_sequences=True)
Dropout(0.3)
LSTM(128)
Dense(128, activation="relu")
Dropout(0.1)
Dense(class_count, activation="softmax")
```

Purpose:

- model temporal musical dependencies
- predict the next symbolic music token
- generate new note/chord sequences autoregressively

---

# Training Pipeline

The training process is implemented in [`train.py`](./train.py).

The model is compiled with:

```text
Adam optimizer
Categorical Crossentropy loss
Accuracy metric
```

Training settings:

```text
epochs = 100
batch_size = 256
```

Workflow:

```text
Load dataset -> Build corpus -> Create sequences -> Train model -> Plot history -> Generate music
```

---

# Music Generation

The `music_generator(...)` function in [`train.py`](./train.py) performs autoregressive generation.

Generation process:

1. Randomly select a seed sequence from `x_seed`
2. Reshape it for model input
3. Predict the next token probabilities
4. Select the most likely token with `argmax`
5. Append the predicted token back into the sequence
6. Repeat for the requested output length
7. Convert generated tokens back to `music21` note/chord objects

Current example in `train.py` generates:

```python
music_generator(model, 200)
```

which produces 200 symbolic musical events.

---

# Visualization

The [`visualization.py`](./visualization.py) module plots:

- training accuracy
- training loss

These plots help inspect:

- convergence behavior
- optimization stability
- possible overfitting trends

---

# Example Workflow

```text
Download MIDI data -> Parse music -> Build token corpus ->
Create training windows -> Train LSTM -> Generate new sequence -> Plot training history
```

---

# License

This project is released under the **MIT License**.

You are free to use, modify, and distribute the code for educational or commercial purposes.
