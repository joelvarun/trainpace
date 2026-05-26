"""Curriculum-aware data samplers for PyTorch training loops.

These samplers replace torch.utils.data.RandomSampler to control the
order in which training examples are seen, implementing easy-to-hard
(curriculum) or hard-to-easy (anti-curriculum) strategies with
configurable pacing functions.

Each epoch always produces the same number of indices as the full
dataset, sampling with replacement from the difficulty-gated pool.
This ensures fair comparison: random and curriculum strategies process
the same number of examples per epoch, but with different distributions.
"""

from typing import Iterator

import numpy as np
from torch.utils.data import Sampler

from trainpace.pacing import LinearPacing


class CurriculumSampler(Sampler[int]):
    """Samples from an expanding easy-to-hard pool with replacement.

    At each epoch, the pacing function determines what fraction of the
    (difficulty-sorted) dataset is available. Indices are drawn uniformly
    from that pool WITH REPLACEMENT so that len(sampler) == len(dataset)
    in every epoch. This oversamples easy examples in early epochs (the
    core curriculum learning mechanism) while processing the same total
    number of training steps as random sampling.

    Args:
        difficulty_scores: Array of difficulty scores (higher = harder).
        total_epochs: Total number of training epochs.
        pacing: Pacing function mapping progress [0,1] to available
            data fraction [0,1]. Defaults to LinearPacing(0.2).
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        difficulty_scores: np.ndarray,
        total_epochs: int,
        pacing=None,
        seed: int = 42,
    ):
        self.n = len(difficulty_scores)
        self.sorted_indices = np.argsort(difficulty_scores)
        self.total_epochs = total_epochs
        self.pacing = pacing or LinearPacing(initial=0.2)
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self) -> Iterator[int]:
        progress = self._epoch / max(self.total_epochs - 1, 1)
        available_frac = self.pacing(progress)
        pool_size = max(int(available_frac * self.n), 1)

        pool = self.sorted_indices[:pool_size]

        rng = np.random.RandomState(self.seed + self._epoch)
        # Sample WITH REPLACEMENT to always yield self.n indices
        sampled = rng.choice(pool, size=self.n, replace=True)
        # Shuffle the result
        rng.shuffle(sampled)

        return iter(sampled.tolist())

    def __len__(self) -> int:
        return self.n


class AntiCurriculumSampler(Sampler[int]):
    """Samples from an expanding hard-to-easy pool with replacement.

    Mirrors CurriculumSampler but starts with the hardest examples
    and gradually introduces easier ones.
    """

    def __init__(
        self,
        difficulty_scores: np.ndarray,
        total_epochs: int,
        pacing=None,
        seed: int = 42,
    ):
        self.n = len(difficulty_scores)
        self.sorted_indices = np.argsort(difficulty_scores)[::-1].copy()
        self.total_epochs = total_epochs
        self.pacing = pacing or LinearPacing(initial=0.2)
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self) -> Iterator[int]:
        progress = self._epoch / max(self.total_epochs - 1, 1)
        available_frac = self.pacing(progress)
        pool_size = max(int(available_frac * self.n), 1)

        pool = self.sorted_indices[:pool_size]

        rng = np.random.RandomState(self.seed + self._epoch)
        sampled = rng.choice(pool, size=self.n, replace=True)
        rng.shuffle(sampled)

        return iter(sampled.tolist())

    def __len__(self) -> int:
        return self.n
