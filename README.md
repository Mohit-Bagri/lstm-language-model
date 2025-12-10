# LSTM Language Model (PyTorch)

A simple **LSTM-based language model** built with PyTorch to understand sequence modeling fundamentals.

## Goal
Predict the **next word** in a sentence using previous words, and generate text autoregressively.

## Key Concepts Learned
- Tokenization and vocabulary building
- Word embeddings
- Variable-length sequences (padding & packing)
- LSTM sequence modeling
- Cross-entropy loss for token prediction
- Gradient clipping for stable training
- Perplexity as an evaluation metric
- Safe separation of training and inference

## Model Overview
Input tokens → Embedding → LSTM → Linear → Next-token prediction


## Project Structure
```
lstm_language_model/
├── train.py
├── inference.py
├── lstm_lm.pth
└── README.md
```

## Train the Model
```
python train.py
```
Run Inference
```
python inference.py
```
Example Output
```
deep learning is fun
machine learning is useful
deep neural networks learn representations
```
## Note:
This project uses a small custom text corpus to focus on learning sequence-model mechanics rather than performance.
