"""Pacing functions for curriculum learning.

A pacing function maps training progress (fraction in [0, 1]) to the
fraction of the dataset that should be available at that point. At
progress=0, only the easiest examples are available. At progress=1,
the full dataset is available.
"""

import math


class LinearPacing:
    """Linear increase from initial fraction to 1.0.

    At progress p, the available fraction is:
        initial + (1.0 - initial) * p
    """

    def __init__(self, initial: float = 0.2):
        self.initial = initial

    def __call__(self, progress: float) -> float:
        return self.initial + (1.0 - self.initial) * min(max(progress, 0.0), 1.0)


class QuadraticPacing:
    """Quadratic (slow start, fast ramp) increase to 1.0.

    At progress p:
        initial + (1.0 - initial) * p^2
    """

    def __init__(self, initial: float = 0.2):
        self.initial = initial

    def __call__(self, progress: float) -> float:
        p = min(max(progress, 0.0), 1.0)
        return self.initial + (1.0 - self.initial) * p * p


class ExponentialPacing:
    """Exponential ramp (quick early expansion, slow late expansion).

    At progress p:
        initial + (1.0 - initial) * (1 - e^(-rate * p)) / (1 - e^(-rate))
    """

    def __init__(self, initial: float = 0.2, rate: float = 5.0):
        self.initial = initial
        self.rate = rate

    def __call__(self, progress: float) -> float:
        p = min(max(progress, 0.0), 1.0)
        denom = 1.0 - math.exp(-self.rate)
        if abs(denom) < 1e-8:
            return 1.0
        frac = (1.0 - math.exp(-self.rate * p)) / denom
        return self.initial + (1.0 - self.initial) * frac


class StepPacing:
    """Step function: introduce data in discrete stages.

    Divides training into n_steps equal phases. In phase k, the
    available fraction is initial + k * (1.0 - initial) / (n_steps - 1).
    """

    def __init__(self, initial: float = 0.2, n_steps: int = 5):
        self.initial = initial
        self.n_steps = max(n_steps, 2)

    def __call__(self, progress: float) -> float:
        p = min(max(progress, 0.0), 1.0)
        step = min(int(p * self.n_steps), self.n_steps - 1)
        return self.initial + step * (1.0 - self.initial) / (self.n_steps - 1)
