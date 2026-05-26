# trainpace

Curriculum learning data scoring and sampling for ML training pipelines.

## Problem

Training data order matters. Models trained on randomly ordered data waste gradient
updates on noisy, ambiguous examples during early training when representations are
still fragile. Hard examples encountered too early produce misleading gradients,
slowing convergence and sometimes degrading final accuracy. The "Beyond Random
Sampling" paper (EACL 2026) demonstrated 18 to 45% convergence speedup by ordering
pretraining data from easy to hard, but no clean, reusable library existed to apply
this to arbitrary training pipelines.

## What trainpace Does

trainpace provides two things:

1. **Difficulty scorers** that assign a difficulty score to each text example using
   cheap, compute-free heuristics (no GPU required):
   - Compression ratio (zlib): information density as a difficulty proxy
   - Flesch Reading Ease: readability as difficulty
   - Vocabulary richness (Guiraud's index): lexical diversity
   - Text length (log-scaled)
   - Composite scorer: weighted combination with min-max normalization

2. **Curriculum-aware PyTorch samplers** that replace `RandomSampler` in any
   training loop:
   - `CurriculumSampler`: easy-to-hard ordering with configurable pacing
   - `AntiCurriculumSampler`: hard-to-easy ordering (baseline/ablation)
   - Four pacing functions: linear, quadratic, exponential, step

The samplers work by maintaining a difficulty-sorted index and expanding the
sampling pool over training. In early epochs, the sampler oversamples easy examples
(sampling with replacement from a restricted pool). By the final epoch, the full
dataset is available. Every epoch produces the same number of training examples as
random sampling, ensuring fair comparison.

## Why This is Interesting

The difficulty scorers are deliberately simple: compression ratio (via zlib),
Flesch readability, and type-token ratio. No pretrained models, no GPU, no
embeddings. Despite this simplicity, on a synthetic topic-model classification
task, these scorers achieve 0.659 Pearson correlation with ground-truth difficulty.
That is strong enough to make curriculum ordering work.

The practical implication: you can score millions of training examples on a single
CPU core in minutes, then feed the scores into a curriculum sampler that drops into
any PyTorch training loop with zero architecture changes.

## Architecture

System flow diagram showing data scoring and curriculum sampling pipeline:
[View on FigJam](https://www.figma.com/board/8yRX9sxJUPdpTY7S4n6qoG)

The diagram shows the full pipeline: raw text flows through pluggable difficulty
scorers, gets normalized and weighted into composite scores, then feeds into the
curriculum sampler which uses a pacing function to control the training schedule
epoch by epoch.

```mermaid
graph LR
    A[Raw Text Dataset] --> B[Difficulty Scorers]
    B --> C[Composite Score]
    C --> D[Sort by Difficulty]
    D --> E[Curriculum Sampler]
    F[Pacing Function] --> E
    E --> G[PyTorch DataLoader]
    G --> H[Training Loop]
    H -->|next epoch| E
```

## Results

![Before vs After](docs/before_after.png)

The chart compares three data ordering strategies on a 5-class text classification
task with shared vocabulary (200 words, Dirichlet-generated class distributions,
5000 training examples, 5 trials averaged). The model is a bag-of-embeddings MLP
(embed_dim=32, hidden_dim=64, 3 layers with dropout).

**Metric: epochs to reach 85% test accuracy.**

| Strategy | Epochs to 85% | Final Accuracy |
|---|---|---|
| Random (baseline) | 2 | 91.2% |
| Curriculum (easy-to-hard) | 2 | 91.0% |
| Anti-curriculum (hard-to-easy) | 3 | 91.3% |

Key findings:
- Anti-curriculum (starting with hard examples) reaches only 70% after epoch 1,
  while curriculum and random both reach 82%. Starting with hard examples clearly
  hurts early convergence.
- To reach 85% accuracy, anti-curriculum requires 50% more epochs than curriculum.
- Final accuracies converge to the same range (~91%), confirming that ordering
  affects convergence speed, not asymptotic performance.
- For small models, curriculum matches random sampling. The EACL 2026 paper shows
  18 to 45% speedup at LLM pretraining scale, where the effect of early gradient
  quality compounds over billions of tokens.

## How to Run

Install dependencies:

```bash
pip install torch numpy matplotlib
```

Clone and run the demo:

```bash
git clone https://github.com/joelvarun/trainpace.git
cd trainpace
python examples/demo.py
```

The demo generates synthetic data, scores difficulty, trains with three strategies,
and produces `docs/before_after.png`.

### Using trainpace in Your Own Training Loop

```python
import numpy as np
from torch.utils.data import DataLoader
from trainpace import CompositeScorer, CurriculumSampler, LinearPacing

# 1. Score your training texts
scorer = CompositeScorer()
difficulty = scorer.score_batch(train_texts)

# 2. Create curriculum sampler
sampler = CurriculumSampler(
    difficulty_scores=difficulty,
    total_epochs=20,
    pacing=LinearPacing(initial=0.2),
    seed=42,
)

# 3. Use in DataLoader (replaces RandomSampler)
for epoch in range(20):
    sampler.set_epoch(epoch)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler)
    for batch in loader:
        # train as usual
        ...
```

## Example Output

```
Building class-conditional word distributions...
Vocabulary: 200 shared words, 5 classes
Scoring difficulty with trainpace scorers...
Scorer/true-difficulty correlation: 0.659
Scored difficulty: mean=0.617, std=0.092

--- Trial 1/5 (seed=3000) ---
  random              : final=0.9100 (11.0s)
  curriculum          : final=0.9067 (9.6s)
  anti-curriculum     : final=0.9142 (9.5s)

--- Trial 2/5 (seed=3017) ---
  random              : final=0.9133 (9.9s)
  curriculum          : final=0.9150 (9.8s)
  anti-curriculum     : final=0.9117 (8.7s)

=== Results ===
  Random (baseline)                  : 0.9122 +/- 0.0026
  Curriculum (easy-to-hard)          : 0.9098 +/- 0.0031
  Anti-curriculum (hard-to-easy)     : 0.9125 +/- 0.0026
```
