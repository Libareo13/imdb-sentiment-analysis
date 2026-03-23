"""
tests/test_utils.py — Unit tests for data preprocessing and model utilities.
Run with: pytest tests/
"""

import numpy as np
import pytest

NUM_WORDS = 10000

def vectorize_sequences(sequences, dimension=NUM_WORDS):
    results = np.zeros((len(sequences), dimension))
    for i, seq in enumerate(sequences):
        results[i, seq] = 1.0
    return results


class TestVectorization:
    def test_output_shape(self):
        seqs = [[1, 5, 200], [3, 4]]
        result = vectorize_sequences(seqs)
        assert result.shape == (2, NUM_WORDS)

    def test_correct_indices_set(self):
        seqs = [[0, 5, 9999]]
        result = vectorize_sequences(seqs)
        assert result[0, 0] == 1.0
        assert result[0, 5] == 1.0
        assert result[0, 9999] == 1.0

    def test_all_zeros_for_empty_seq(self):
        seqs = [[]]
        result = vectorize_sequences(seqs)
        assert result.sum() == 0.0

    def test_binary_values_only(self):
        seqs = [[1, 1, 2, 3]]  # duplicate index
        result = vectorize_sequences(seqs)
        assert set(result.flatten().tolist()).issubset({0.0, 1.0})

    def test_batch_size_matches_input(self):
        seqs = [[1], [2], [3], [4], [5]]
        result = vectorize_sequences(seqs)
        assert result.shape[0] == 5


class TestModelConfig:
    """Sanity checks on model hyperparameter constants."""

    def test_num_words_positive(self):
        assert NUM_WORDS > 0

    def test_num_words_reasonable(self):
        # IMDB vocab is typically 10k-88k words
        assert 1000 <= NUM_WORDS <= 100000
