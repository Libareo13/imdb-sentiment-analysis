"""
predict.py — Run inference on custom reviews using the saved model.

Usage:
    python predict.py "This movie was absolutely fantastic!"
"""

import sys
import numpy as np
from tensorflow import keras
from tensorflow.keras.datasets import imdb

NUM_WORDS = 10000

# Load word index
word_index = imdb.get_word_index()
reverse_word_index = {v: k for k, v in word_index.items()}

def encode_review(text: str) -> np.ndarray:
    """Encode a raw text review into a binary bag-of-words vector."""
    words = text.lower().split()
    indices = [word_index.get(w, 2) for w in words]  # 2 = <UNK>
    vec = np.zeros((1, NUM_WORDS))
    for idx in indices:
        if idx < NUM_WORDS:
            vec[0, idx] = 1.0
    return vec

def predict_sentiment(review: str, model) -> None:
    vec = encode_review(review)
    score = model.predict(vec, verbose=0)[0][0]
    sentiment = "POSITIVE 😊" if score >= 0.5 else "NEGATIVE 😞"
    print(f"\nReview   : {review}")
    print(f"Score    : {score:.4f}")
    print(f"Sentiment: {sentiment}")

if __name__ == "__main__":
    model = keras.models.load_model('models/imdb_regularized.h5')
    review = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "This movie was absolutely fantastic!"
    predict_sentiment(review, model)
