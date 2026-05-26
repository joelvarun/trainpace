"""Tests for trainpace difficulty scorers."""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trainpace.scorers import (
    CompressionScorer,
    FleschScorer,
    VocabRichnessScorer,
    LengthScorer,
    CompositeScorer,
)


def test_compression_scorer_ordering():
    """Repetitive text should be scored as easier than diverse text."""
    scorer = CompressionScorer()
    easy = "the the the the the the the the the the the the the"
    hard = "Quantum chromodynamics predicts asymptotic freedom at ultraviolet scales."
    assert scorer.score(easy) < scorer.score(hard)


def test_compression_scorer_empty():
    scorer = CompressionScorer()
    assert scorer.score("") == 0.0


def test_compression_scorer_batch():
    scorer = CompressionScorer()
    texts = ["hello hello hello", "complex varied sentence structures"]
    scores = scorer.score_batch(texts)
    assert scores.shape == (2,)
    assert 0 <= scores[0] <= 1
    assert 0 <= scores[1] <= 1


def test_flesch_scorer_ordering():
    """Simple text should be easier (lower difficulty) than complex text."""
    scorer = FleschScorer()
    easy = "The cat sat on the mat. The dog ran fast. It was fun."
    hard = ("The epistemological implications of phenomenological hermeneutics "
            "necessitate a reconsideration of ontological presuppositions.")
    assert scorer.score(easy) < scorer.score(hard)


def test_flesch_scorer_empty():
    scorer = FleschScorer()
    assert scorer.score("") == 0.5


def test_vocab_richness_ordering():
    """Text with repeated words should score lower than diverse vocab."""
    scorer = VocabRichnessScorer()
    low_diversity = "run run run run run run run run run run run"
    high_diversity = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
    assert scorer.score(low_diversity) < scorer.score(high_diversity)


def test_length_scorer():
    scorer = LengthScorer()
    texts = ["short", "this is a medium length sentence", "this " * 100]
    scores = scorer.score_batch(texts)
    assert scores[0] < scores[1] < scores[2]


def test_composite_scorer():
    scorer = CompositeScorer()
    texts = [
        "The cat sat. Dogs run.",
        "Epistemological hermeneutics necessitates ontological reconsideration "
        "of phenomenological presuppositions regarding transcendental idealism.",
    ]
    scores = scorer.score_batch(texts)
    assert scores.shape == (2,)
    # The complex text should have a higher difficulty score
    assert scores[1] > scores[0]


def test_composite_scorer_custom_weights():
    scorer = CompositeScorer(
        scorers=[CompressionScorer(), FleschScorer()],
        weights=[2.0, 1.0],
    )
    texts = ["aaa bbb ccc", "complex multisyllabic terminology"]
    scores = scorer.score_batch(texts)
    assert scores.shape == (2,)


if __name__ == "__main__":
    tests = [
        test_compression_scorer_ordering,
        test_compression_scorer_empty,
        test_compression_scorer_batch,
        test_flesch_scorer_ordering,
        test_flesch_scorer_empty,
        test_vocab_richness_ordering,
        test_length_scorer,
        test_composite_scorer,
        test_composite_scorer_custom_weights,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
            print(f"  PASS: {test.__name__}")
        except AssertionError as e:
            print(f"  FAIL: {test.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR: {test.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
