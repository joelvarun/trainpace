"""trainpace: Curriculum learning data scoring and sampling for ML training."""

from trainpace.scorers import (
    CompressionScorer,
    FleschScorer,
    VocabRichnessScorer,
    LengthScorer,
    CompositeScorer,
)
from trainpace.samplers import CurriculumSampler, AntiCurriculumSampler
from trainpace.pacing import (
    LinearPacing,
    QuadraticPacing,
    ExponentialPacing,
    StepPacing,
)

__version__ = "0.1.0"

__all__ = [
    "CompressionScorer",
    "FleschScorer",
    "VocabRichnessScorer",
    "LengthScorer",
    "CompositeScorer",
    "CurriculumSampler",
    "AntiCurriculumSampler",
    "LinearPacing",
    "QuadraticPacing",
    "ExponentialPacing",
    "StepPacing",
]
