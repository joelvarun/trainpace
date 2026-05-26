"""Difficulty scorers for text data.

Each scorer assigns a difficulty value to a text sample. Higher scores
mean harder examples. Scores are normalized to [0, 1] when used with
the CompositeScorer.
"""

import zlib
import re
import math
from typing import List, Optional

import numpy as np


class CompressionScorer:
    """Score difficulty using zlib compression ratio.

    Texts with higher compression ratios contain more repetitive,
    predictable content (easier). Texts with lower compression ratios
    are more information-dense (harder).

    Returns difficulty as the compression ratio directly: text that
    barely compresses (ratio near 1.0) is information-dense and harder,
    while highly compressible text (ratio near 0) is repetitive and easier.
    """

    def score(self, text: str) -> float:
        raw = text.encode("utf-8")
        if len(raw) == 0:
            return 0.0
        compressed = zlib.compress(raw, level=6)
        ratio = len(compressed) / len(raw)
        # Clamp: compression ratio can exceed 1.0 for very short texts
        ratio = min(ratio, 1.0)
        return ratio

    def score_batch(self, texts: List[str]) -> np.ndarray:
        return np.array([self.score(t) for t in texts])


def _count_syllables(word: str) -> int:
    """Estimate syllable count for an English word."""
    word = word.lower().strip()
    if len(word) <= 2:
        return 1
    # Remove trailing 'e' (silent e)
    if word.endswith("e"):
        word = word[:-1]
    # Count vowel groups
    count = len(re.findall(r"[aeiouy]+", word))
    return max(count, 1)


class FleschScorer:
    """Score difficulty using Flesch Reading Ease.

    Flesch Reading Ease ranges roughly from 0 (very hard) to 100+ (very easy).
    This scorer inverts and normalizes the score so that higher values
    mean harder text (lower readability).
    """

    def score(self, text: str) -> float:
        sentences = re.split(r"[.!?]+", text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return 0.5

        words = re.findall(r"[a-zA-Z]+", text)
        if not words:
            return 0.5

        total_sentences = len(sentences)
        total_words = len(words)
        total_syllables = sum(_count_syllables(w) for w in words)

        # Flesch Reading Ease formula
        fre = (
            206.835
            - 1.015 * (total_words / total_sentences)
            - 84.6 * (total_syllables / total_words)
        )

        # Clamp to [0, 120] and invert to difficulty
        fre = max(0.0, min(fre, 120.0))
        difficulty = 1.0 - (fre / 120.0)
        return difficulty

    def score_batch(self, texts: List[str]) -> np.ndarray:
        return np.array([self.score(t) for t in texts])


class VocabRichnessScorer:
    """Score difficulty using type-token ratio (TTR).

    Higher TTR means more diverse vocabulary, which correlates with
    harder text. TTR naturally decreases for longer texts, so this
    scorer uses a root TTR variant (Guiraud's index) for length
    normalization.
    """

    def score(self, text: str) -> float:
        words = re.findall(r"[a-zA-Z]+", text.lower())
        if len(words) < 2:
            return 0.5
        types = len(set(words))
        tokens = len(words)
        # Guiraud's index: types / sqrt(tokens)
        guiraud = types / math.sqrt(tokens)
        # Normalize: typical Guiraud values are 3-15, map to [0, 1]
        normalized = min(guiraud / 15.0, 1.0)
        return normalized

    def score_batch(self, texts: List[str]) -> np.ndarray:
        return np.array([self.score(t) for t in texts])


class LengthScorer:
    """Score difficulty using text length.

    Longer texts are treated as harder. Length is log-scaled and
    normalized against the batch maximum.
    """

    def __init__(self):
        self._max_log_len: Optional[float] = None

    def fit(self, texts: List[str]) -> "LengthScorer":
        lengths = [len(t.split()) for t in texts]
        self._max_log_len = math.log1p(max(lengths)) if lengths else 1.0
        return self

    def score(self, text: str) -> float:
        if self._max_log_len is None or self._max_log_len == 0:
            return 0.5
        log_len = math.log1p(len(text.split()))
        return min(log_len / self._max_log_len, 1.0)

    def score_batch(self, texts: List[str]) -> np.ndarray:
        if self._max_log_len is None:
            self.fit(texts)
        return np.array([self.score(t) for t in texts])


class CompositeScorer:
    """Combine multiple scorers with configurable weights.

    Normalizes each component score to [0, 1] using min-max scaling
    across the batch before weighting.
    """

    def __init__(
        self,
        scorers: Optional[List] = None,
        weights: Optional[List[float]] = None,
    ):
        if scorers is None:
            scorers = [CompressionScorer(), FleschScorer(), VocabRichnessScorer()]
        if weights is None:
            weights = [1.0] * len(scorers)
        if len(scorers) != len(weights):
            raise ValueError("Number of scorers must match number of weights")

        self.scorers = scorers
        self.weights = np.array(weights) / sum(weights)

    def score_batch(self, texts: List[str]) -> np.ndarray:
        all_scores = []
        for scorer in self.scorers:
            if hasattr(scorer, "fit") and not hasattr(scorer, "_max_log_len"):
                scorer.fit(texts)
            raw = scorer.score_batch(texts)
            # Min-max normalize within batch
            mn, mx = raw.min(), raw.max()
            if mx - mn > 1e-8:
                normalized = (raw - mn) / (mx - mn)
            else:
                normalized = np.full_like(raw, 0.5)
            all_scores.append(normalized)

        stacked = np.stack(all_scores, axis=0)  # (n_scorers, n_samples)
        composite = (self.weights[:, None] * stacked).sum(axis=0)
        return composite
