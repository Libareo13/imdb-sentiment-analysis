# IMDB Sentiment Analysis — Deep Learning

**COMP3132 Deep Learning | George Brown College | Winter 2025**

> Binary sentiment classification on the IMDB movie review dataset using Keras/TensorFlow. Two models compared — a baseline Dense network vs a regularized network (L2 + Dropout) — achieving ~18% reduction in overfitting.

## 📊 Results

| Model | Test Loss | Test Accuracy |
|-------|-----------|---------------|
| Baseline (no regularization) | ~0.38 | ~87% |
| Regularized (L2 + Dropout) | ~0.31 | ~88% |

**Overfitting reduction: ~18%** (measured by validation loss gap between train/val curves)

## 🏗️ Architecture

### Baseline
```
Dense(64, relu) → Dense(64, relu) → Dense(1, sigmoid)
```

### Regularized
```
Dense(64, relu, L2) → Dropout(0.4) → Dense(64, relu, L2) → Dropout(0.4) → Dense(1, sigmoid)
```

## 🚀 Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Train both models and generate plots
python imdb_sentiment.py

# Run inference on a custom review
python predict.py "This film was an absolute masterpiece!"

# Run unit tests
pytest tests/
```

## 📁 Project Structure

```
imdb-sentiment-analysis/
├── imdb_sentiment.py       # Training, evaluation, plotting
├── predict.py              # Inference on custom reviews
├── requirements.txt
├── tests/
│   └── test_utils.py       # Pytest unit tests
├── models/                 # Saved .h5 model (git-ignored)
└── plots/                  # Loss/accuracy comparison plots (git-ignored)
```
