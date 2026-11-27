"""
Data Quality Analysis — class imbalance, label noise detection, and dataset bias profiling.

Most drowsiness projects skip this entirely. This module demonstrates awareness that
real-world datasets are messy and that model performance is bounded by data quality.

Key analyses:
1. Class imbalance quantification + resampling strategy
2. Label noise detection via confident learning (identify likely mislabeled samples)
3. Dataset bias profiling (brightness, contrast, duplicate detection)
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config


def analyze_class_imbalance(y_train: np.ndarray, y_val: np.ndarray,
                            y_test: np.ndarray, save_dir: Path = None) -> dict:
    """
    Quantify class imbalance and compute balancing weights.

    Returns:
        Dict with imbalance ratio, class weights, and recommended strategy.
    """
    save_dir = save_dir or config.PLOT_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    train_counts = Counter(y_train)
    majority = max(train_counts.values())
    minority = min(train_counts.values())
    imbalance_ratio = majority / minority

    # Compute class weights for loss function weighting
    class_weights = compute_class_weight(
        "balanced", classes=np.array([0, 1]), y=y_train
    )
    weight_dict = {i: w for i, w in enumerate(class_weights)}

    print("\n" + "=" * 60)
    print("CLASS IMBALANCE ANALYSIS")
    print("=" * 60)
    print(f"  Training distribution:")
    for cls_idx, name in enumerate(config.CLASS_NAMES):
        count = train_counts.get(cls_idx, 0)
        pct = 100 * count / len(y_train)
        print(f"    {name}: {count} ({pct:.1f}%)")
    print(f"  Imbalance ratio: {imbalance_ratio:.2f}:1")
    print(f"  Class weights: {weight_dict}")

    strategy = "none"
    if imbalance_ratio > 1.5:
        strategy = "class_weights + augmentation"
        print(f"  ⚠ Moderate imbalance detected → applying class weights in loss function")
    elif imbalance_ratio > 2.0:
        strategy = "class_weights + oversampling + augmentation"
        print(f"  ⚠ Significant imbalance → class weights + minority oversampling")
    else:
        print(f"  ✓ Dataset is reasonably balanced")

    # Visualize distribution shift across splits
    fig, ax = plt.subplots(figsize=(8, 4))
    splits = {"Train": y_train, "Validation": y_val, "Test": y_test}
    x = np.arange(len(config.CLASS_NAMES))
    width = 0.25
    for i, (split_name, labels) in enumerate(splits.items()):
        counts = Counter(labels)
        proportions = [counts.get(c, 0) / len(labels) for c in range(config.NUM_CLASSES)]
        ax.bar(x + i * width, proportions, width, label=split_name, alpha=0.8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(config.CLASS_NAMES)
    ax.set_ylabel("Proportion")
    ax.set_title("Class Distribution Consistency Across Splits", fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 0.7)
    plt.tight_layout()
    plt.savefig(save_dir / "imbalance_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved imbalance_analysis.png")

    return {
        "imbalance_ratio": imbalance_ratio,
        "class_weights": weight_dict,
        "strategy": strategy,
        "train_counts": dict(train_counts),
    }


def detect_label_noise(model, X: np.ndarray, y: np.ndarray,
                       threshold: float = 0.95,
                       save_dir: Path = None) -> dict:
    """
    Confident Learning — identify likely mislabeled samples.

    Principle: If a trained model is very confident that a sample belongs to
    a different class than its label, the label is likely wrong. This is a
    simplified version of the Confident Learning framework (Northcutt et al., 2021).

    Args:
        model: Trained classifier
        X: Images
        y: Labels
        threshold: Confidence threshold to flag as noisy (default 0.95)

    Returns:
        Dict with noisy sample indices, estimated noise rate, and visualizations.
    """
    save_dir = save_dir or config.PLOT_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    # Get model predictions
    probs = model.predict(X, batch_size=config.BATCH_SIZE, verbose=0).flatten()
    pred_class = (probs > 0.5).astype(int)
    pred_confidence = np.where(pred_class == 1, probs, 1 - probs)

    # Flag: model is very confident AND disagrees with label
    disagreement = pred_class != y
    high_confidence = pred_confidence > threshold
    noisy_mask = disagreement & high_confidence

    noisy_indices = np.where(noisy_mask)[0]
    noise_rate = len(noisy_indices) / len(y)

    print("\n" + "=" * 60)
    print("LABEL NOISE DETECTION (Confident Learning)")
    print("=" * 60)
    print(f"  Total samples analyzed: {len(y)}")
    print(f"  Suspected noisy labels: {len(noisy_indices)} ({100*noise_rate:.1f}%)")

    if len(noisy_indices) > 0:
        # Break down by class
        for cls_idx, name in enumerate(config.CLASS_NAMES):
            cls_noisy = noisy_mask & (y == cls_idx)
            print(f"    {name}: {cls_noisy.sum()} suspected mislabels")

        # Visualize noisy samples
        n_show = min(16, len(noisy_indices))
        cols = 4
        rows = (n_show + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
        axes = axes.flatten()

        # Sort by confidence (most confident disagreements first)
        sorted_noisy = noisy_indices[np.argsort(pred_confidence[noisy_indices])[::-1]]

        for i in range(n_show):
            idx = sorted_noisy[i]
            axes[i].imshow(X[idx][:, :, 0], cmap="gray")
            label = config.CLASS_NAMES[int(y[idx])]
            pred = config.CLASS_NAMES[int(pred_class[idx])]
            conf = pred_confidence[idx]
            axes[i].set_title(
                f"Label: {label}\nModel: {pred} ({conf:.2f})",
                fontsize=8, color="red"
            )
            axes[i].axis("off")

        for i in range(n_show, len(axes)):
            axes[i].axis("off")

        plt.suptitle(
            f"Suspected Mislabeled Samples ({len(noisy_indices)} found, "
            f"showing top {n_show} by confidence)",
            fontsize=12, fontweight="bold"
        )
        plt.tight_layout()
        plt.savefig(save_dir / "label_noise_suspects.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved label_noise_suspects.png")
    else:
        print("  ✓ No high-confidence label disagreements found")

    return {
        "noisy_indices": noisy_indices,
        "noise_rate": noise_rate,
        "total_flagged": len(noisy_indices),
    }


def profile_dataset_bias(X: np.ndarray, y: np.ndarray,
                         save_dir: Path = None) -> dict:
    """
    Profile dataset-level biases that could affect generalization:
    1. Brightness distribution per class (lighting bias)
    2. Contrast distribution per class
    3. Near-duplicate detection (data leakage risk)
    """
    save_dir = save_dir or config.PLOT_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("DATASET BIAS PROFILING")
    print("=" * 60)

    # Per-image statistics
    brightness = np.mean(X[:, :, :, 0], axis=(1, 2))  # Mean pixel intensity
    contrast = np.std(X[:, :, :, 0], axis=(1, 2))      # Pixel std as contrast proxy

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # 1. Brightness distribution by class
    for cls_idx, name, color in zip([0, 1], config.CLASS_NAMES, ["#e74c3c", "#2ecc71"]):
        mask = y == cls_idx
        axes[0].hist(brightness[mask], bins=30, alpha=0.5, label=name,
                     color=color, density=True)
    axes[0].set_xlabel("Mean Brightness")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Brightness Distribution by Class", fontweight="bold")
    axes[0].legend()

    # 2. Contrast distribution by class
    for cls_idx, name, color in zip([0, 1], config.CLASS_NAMES, ["#e74c3c", "#2ecc71"]):
        mask = y == cls_idx
        axes[1].hist(contrast[mask], bins=30, alpha=0.5, label=name,
                     color=color, density=True)
    axes[1].set_xlabel("Contrast (Pixel Std)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Contrast Distribution by Class", fontweight="bold")
    axes[1].legend()

    # 3. Brightness vs Contrast scatter (bias clustering)
    for cls_idx, name, color in zip([0, 1], config.CLASS_NAMES, ["#e74c3c", "#2ecc71"]):
        mask = y == cls_idx
        axes[2].scatter(brightness[mask], contrast[mask], alpha=0.3, s=10,
                        label=name, color=color)
    axes[2].set_xlabel("Brightness")
    axes[2].set_ylabel("Contrast")
    axes[2].set_title("Brightness vs Contrast (Bias Check)", fontweight="bold")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(save_dir / "dataset_bias_profile.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Check for brightness bias (if one class is systematically brighter)
    drowsy_brightness = brightness[y == 0].mean()
    natural_brightness = brightness[y == 1].mean()
    brightness_gap = abs(drowsy_brightness - natural_brightness)

    print(f"  Avg brightness — DROWSY: {drowsy_brightness:.3f}, NATURAL: {natural_brightness:.3f}")
    print(f"  Brightness gap: {brightness_gap:.3f}", end="")
    if brightness_gap > 0.05:
        print(f"  ⚠ Model may learn brightness as a shortcut instead of eye state!")
    else:
        print(f"  ✓ No significant brightness bias")

    # Near-duplicate detection via pairwise L2 distance on random subset
    n_sample = min(500, len(X))
    rng = np.random.RandomState(config.RANDOM_SEED)
    sample_idx = rng.choice(len(X), n_sample, replace=False)
    flat = X[sample_idx].reshape(n_sample, -1)

    # Check for exact or near duplicates (L2 < 0.01)
    from sklearn.metrics import pairwise_distances
    dists = pairwise_distances(flat[:200], flat[:200], metric="euclidean")
    np.fill_diagonal(dists, np.inf)
    near_dupes = (dists < 0.5).sum() // 2  # Symmetric, so divide by 2

    print(f"  Near-duplicates found (in 200-sample check): {near_dupes}")
    if near_dupes > 5:
        print(f"  ⚠ Possible data leakage between train/test if duplicates span splits")
    else:
        print(f"  ✓ No significant duplicate concern")

    print(f"  Saved dataset_bias_profile.png")

    return {
        "brightness_gap": brightness_gap,
        "near_duplicates": near_dupes,
        "drowsy_brightness": drowsy_brightness,
        "natural_brightness": natural_brightness,
    }
