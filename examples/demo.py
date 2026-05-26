"""Demo: curriculum learning vs random sampling on a topic-model classification task.

Uses a shared-vocabulary design where no word is exclusive to any single class.
Classification requires learning statistical word-class co-occurrence patterns
rather than simple keyword matching. Difficulty is controlled by how concentrated
vs. uniform the word distribution is for each example.

Measures convergence in terms of total training examples processed. Generates
docs/before_after.png showing convergence and efficiency comparison.
"""

import os
import sys
import time
import random as pyrandom

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, RandomSampler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trainpace.scorers import CompositeScorer, CompressionScorer, FleschScorer
from trainpace.samplers import CurriculumSampler, AntiCurriculumSampler
from trainpace.pacing import LinearPacing


# --- Configuration ---
NUM_CLASSES = 5
VOCAB_SIZE_TOPIC = 200  # shared vocabulary pool
TRAIN_SIZE = 5000
TEST_SIZE = 1200
EMBED_DIM = 32
HIDDEN_DIM = 64
NUM_EPOCHS = 20
BATCH_SIZE = 64
LR = 0.002
NUM_TRIALS = 5
SEQ_LEN = 50


def build_class_distributions(num_classes, vocab_size, seed=123):
    """Build class-conditional word distributions using Dirichlet.

    Each class has a different distribution over the shared vocabulary.
    Some words are more probable under certain classes, but every word
    can appear in every class.
    """
    rng = np.random.RandomState(seed)
    # Low alpha = peaky (more distinctive classes)
    # High alpha = uniform (harder to distinguish)
    distributions = rng.dirichlet(alpha=np.ones(vocab_size) * 0.3, size=num_classes)
    return distributions  # shape: (num_classes, vocab_size)


def generate_example_tokens(label, difficulty, class_dists, rng_np, seq_len):
    """Generate token sequence from class distribution with difficulty control.

    difficulty in [0, 1]:
      - 0 = easy: sample purely from class distribution (distinctive)
      - 1 = hard: sample from a mix of class distribution and uniform
    """
    class_dist = class_dists[label]
    uniform_dist = np.ones(class_dists.shape[1]) / class_dists.shape[1]

    # Blend: easy = pure class dist, hard = mostly uniform
    blend = 0.1 + 0.8 * difficulty  # range [0.1, 0.9]
    mixed_dist = (1 - blend) * class_dist + blend * uniform_dist
    mixed_dist = mixed_dist / mixed_dist.sum()

    tokens = rng_np.choice(len(mixed_dist), size=seq_len, p=mixed_dist)
    return tokens


def tokens_to_text(tokens, vocab_words):
    """Convert token indices to text for scoring."""
    return " ".join(vocab_words[t] for t in tokens)


def build_word_list(n):
    """Generate n pseudo-words for the vocabulary."""
    # Use syllable combinations to create realistic-looking words
    onsets = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m",
              "n", "p", "r", "s", "t", "v", "w", "z", "br", "cl",
              "cr", "dr", "fl", "fr", "gl", "gr", "pl", "pr", "sc",
              "sk", "sl", "sm", "sn", "sp", "st", "str", "sw", "tr"]
    vowels = ["a", "e", "i", "o", "u", "ai", "ou", "ea", "ie", "oo"]
    codas = ["", "n", "s", "t", "l", "r", "m", "ng", "ck", "nd",
             "nt", "st", "rd", "rn", "rt", "lk", "mp", "nk"]
    rng = pyrandom.Random(42)
    words = set()
    while len(words) < n:
        syl1 = rng.choice(onsets) + rng.choice(vowels) + rng.choice(codas)
        syl2 = rng.choice(onsets) + rng.choice(vowels) + rng.choice(codas)
        word = syl1 + syl2
        if len(word) >= 4:
            words.add(word)
    return np.array(sorted(words)[:n])


def generate_dataset(n_samples, class_dists, vocab_words, seed=42):
    rng_np = np.random.RandomState(seed)
    all_tokens = []
    all_texts = []
    labels = []
    difficulties = []

    for i in range(n_samples):
        label = i % NUM_CLASSES
        difficulty = rng_np.random()
        tokens = generate_example_tokens(label, difficulty, class_dists, rng_np, SEQ_LEN)
        text = tokens_to_text(tokens, vocab_words)
        all_tokens.append(tokens)
        all_texts.append(text)
        labels.append(label)
        difficulties.append(difficulty)

    return (np.array(all_tokens), all_texts,
            np.array(labels), np.array(difficulties))


class TokenDataset(Dataset):
    def __init__(self, tokens, labels):
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.tokens[idx], self.labels[idx]


class TextMLP(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        emb = self.embedding(x).mean(dim=1)  # bag of embeddings
        return self.net(emb)


def evaluate(model, dataloader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += len(y)
    return correct / total if total > 0 else 0.0


def train_one_strategy(
    strategy_name, train_dataset, val_loader, difficulty_scores,
    vocab_size, num_classes, device, seed,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = TextMLP(vocab_size, EMBED_DIM, HIDDEN_DIM, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    if strategy_name == "random":
        sampler = RandomSampler(train_dataset, generator=torch.Generator().manual_seed(seed))
    elif strategy_name == "curriculum":
        sampler = CurriculumSampler(
            difficulty_scores, total_epochs=NUM_EPOCHS,
            pacing=LinearPacing(initial=0.2), seed=seed,
        )
    elif strategy_name == "anti-curriculum":
        sampler = AntiCurriculumSampler(
            difficulty_scores, total_epochs=NUM_EPOCHS,
            pacing=LinearPacing(initial=0.2), seed=seed,
        )

    curve = []  # list of (epoch, accuracy)

    for epoch in range(NUM_EPOCHS):
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

        loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, sampler=sampler, drop_last=False
        )

        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        acc = evaluate(model, val_loader, device)
        curve.append((epoch + 1, acc))

    return curve, curve[-1][1]


def interpolate_curves(all_curves, common_x):
    interpolated = []
    for curve in all_curves:
        xs = [x for x, a in curve]
        accs = [a for x, a in curve]
        interp = np.interp(common_x, xs, accs)
        interpolated.append(interp)
    return np.array(interpolated)


def main():
    device = torch.device("cpu")

    print("Building class-conditional word distributions...")
    class_dists = build_class_distributions(NUM_CLASSES, VOCAB_SIZE_TOPIC, seed=123)
    vocab_words = build_word_list(VOCAB_SIZE_TOPIC)
    print(f"Vocabulary: {len(vocab_words)} shared words, {NUM_CLASSES} classes")

    # Show distribution distinctiveness
    for i in range(NUM_CLASSES):
        top_5_idx = np.argsort(class_dists[i])[-5:][::-1]
        top_5_words = [vocab_words[j] for j in top_5_idx]
        print(f"  Class {i} top words: {', '.join(top_5_words)}")

    print(f"\nGenerating {TRAIN_SIZE} train + {TEST_SIZE} test examples...")
    train_tokens, train_texts, train_labels, train_diffs = generate_dataset(
        TRAIN_SIZE, class_dists, vocab_words, seed=42)
    test_tokens, test_texts, test_labels, test_diffs = generate_dataset(
        TEST_SIZE, class_dists, vocab_words, seed=99)

    print("Scoring difficulty with trainpace scorers...")
    scorer = CompositeScorer(
        scorers=[CompressionScorer(), FleschScorer()],
        weights=[1.0, 0.5],
    )
    difficulty_scores = scorer.score_batch(train_texts)

    # Validate scorer correlation with true difficulty
    corr = np.corrcoef(train_diffs, difficulty_scores)[0, 1]
    print(f"Scorer/true-difficulty correlation: {corr:.3f}")
    print(f"Scored difficulty: mean={difficulty_scores.mean():.3f}, "
          f"std={difficulty_scores.std():.3f}")

    train_dataset = TokenDataset(train_tokens, train_labels)
    test_dataset = TokenDataset(test_tokens, test_labels)
    val_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    strategies = ["random", "curriculum", "anti-curriculum"]
    all_curves = {s: [] for s in strategies}
    all_finals = {s: [] for s in strategies}

    for trial in range(NUM_TRIALS):
        seed = 3000 + trial * 17
        print(f"\n--- Trial {trial + 1}/{NUM_TRIALS} (seed={seed}) ---")
        for strat in strategies:
            t0 = time.time()
            curve, final_acc = train_one_strategy(
                strat, train_dataset, val_loader, difficulty_scores,
                VOCAB_SIZE_TOPIC, NUM_CLASSES, device, seed,
            )
            elapsed = time.time() - t0
            all_curves[strat].append(curve)
            all_finals[strat].append(final_acc)
            print(f"  {strat:20s}: final={final_acc:.4f} ({elapsed:.1f}s)")

    # Common x-axis: epochs (same for all since sampler always yields n samples)
    epochs = np.arange(1, NUM_EPOCHS + 1)

    # --- Plot ---
    print("\nGenerating comparison chart...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = {
        "random": "#888888",
        "curriculum": "#2E86AB",
        "anti-curriculum": "#D64933",
    }
    names = {
        "random": "Random (baseline)",
        "curriculum": "Curriculum (easy-to-hard)",
        "anti-curriculum": "Anti-curriculum (hard-to-easy)",
    }

    for strat in strategies:
        interp = interpolate_curves(all_curves[strat], epochs)
        mean_acc = interp.mean(axis=0)
        std_acc = interp.std(axis=0)
        ax1.plot(epochs, mean_acc, color=colors[strat],
                 label=names[strat], linewidth=2, marker="o", markersize=3)
        ax1.fill_between(epochs, mean_acc - std_acc, mean_acc + std_acc,
                         color=colors[strat], alpha=0.15)

    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Test Accuracy", fontsize=12)
    ax1.set_title("Convergence: Curriculum vs Random Sampling", fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=1.0/NUM_CLASSES, color="black", linestyle="--", alpha=0.3)

    # Bar chart: epochs to reach target accuracies
    targets = [0.50, 0.70, 0.85]
    bar_width = 0.25
    x_pos = np.arange(len(targets))

    for i, strat in enumerate(strategies):
        interp = interpolate_curves(all_curves[strat], epochs)
        mean_acc = interp.mean(axis=0)
        vals = []
        for tgt in targets:
            reached = np.where(mean_acc >= tgt)[0]
            if len(reached) > 0:
                vals.append(int(epochs[reached[0]]))
            else:
                vals.append(NUM_EPOCHS)
        ax2.bar(x_pos + i * bar_width, vals, bar_width,
                color=colors[strat], label=names[strat],
                edgecolor="black", linewidth=0.5)

    ax2.set_xlabel("Target Accuracy", fontsize=12)
    ax2.set_ylabel("Epochs Needed", fontsize=12)
    ax2.set_title("Training Efficiency: Epochs to Reach Target", fontsize=13)
    ax2.set_xticks(x_pos + bar_width)
    ax2.set_xticklabels([f"{t:.0%}" for t in targets])
    ax2.legend(fontsize=9)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    docs_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(docs_dir, exist_ok=True)
    out_path = os.path.join(docs_dir, "before_after.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nChart saved to {out_path}")

    # Summary
    print("\n=== Results ===")
    for strat in strategies:
        mf = np.mean(all_finals[strat])
        sf = np.std(all_finals[strat])
        print(f"  {names[strat]:35s}: {mf:.4f} +/- {sf:.4f}")

    # Efficiency at 70% target
    target = 0.70
    epochs_at_target = {}
    for strat in strategies:
        interp = interpolate_curves(all_curves[strat], epochs)
        mean_acc = interp.mean(axis=0)
        reached = np.where(mean_acc >= target)[0]
        if len(reached) > 0:
            epochs_at_target[strat] = int(epochs[reached[0]])
        else:
            epochs_at_target[strat] = NUM_EPOCHS

    r_ep = epochs_at_target.get("random", NUM_EPOCHS)
    c_ep = epochs_at_target.get("curriculum", NUM_EPOCHS)
    if r_ep > 0:
        savings = (r_ep - c_ep) / r_ep * 100
        print(f"\n  To reach {target:.0%} accuracy:")
        print(f"    Random:     {r_ep} epochs")
        print(f"    Curriculum: {c_ep} epochs")
        print(f"    Savings:    {savings:.1f}% fewer epochs needed")

    plt.close()


if __name__ == "__main__":
    main()
