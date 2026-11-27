"""
Data loading, preprocessing, augmentation, and EDA for drowsiness detection.

Key design decisions:
- CLAHE histogram equalization to normalize lighting variation
- Keep native grayscale (no fake RGB) — custom CNN handles 1-channel input
- Resize to 64x64 (closer to native 48x48 than 96x96 was)
- Mixup augmentation for regularization on small dataset
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from collections import Counter

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config


def apply_clahe(image_uint8: np.ndarray) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    clahe = cv2.createCLAHE(
        clipLimit=config.CLAHE_CLIP_LIMIT,
        tileGridSize=(config.CLAHE_GRID_SIZE, config.CLAHE_GRID_SIZE),
    )
    return clahe.apply(image_uint8)


def load_images_from_dir(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load all images from a class-folder structure into arrays."""
    images, labels = [], []
    for class_idx, class_name in enumerate(config.CLASS_NAMES):
        class_dir = directory / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")

        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            try:
                img = Image.open(img_path).convert("L")  # Ensure grayscale
                img = img.resize(
                    (config.MODEL_INPUT_SIZE, config.MODEL_INPUT_SIZE),
                    Image.BILINEAR,
                )
                arr = np.array(img, dtype=np.uint8)

                # CLAHE: normalize lighting before converting to float
                if config.USE_CLAHE:
                    arr = apply_clahe(arr)

                arr = arr.astype(np.float32) / 255.0

                # Keep as single channel or expand to 3-channel based on model
                if config.NUM_CHANNELS == 1:
                    arr = arr[..., np.newaxis]  # (H, W, 1)
                else:
                    arr = np.stack([arr] * 3, axis=-1)  # (H, W, 3)

                images.append(arr)
                labels.append(class_idx)
            except Exception as e:
                print(f"  Skipping {img_path.name}: {e}")

    return np.array(images), np.array(labels)


def load_dataset() -> dict:
    """
    Load full dataset with train/val/test splits.

    Returns dict with keys: X_train, y_train, X_val, y_val, X_test, y_test
    """
    print("Loading training data...")
    X_train_full, y_train_full = load_images_from_dir(config.TRAIN_DIR)
    print(f"  Loaded {len(X_train_full)} training images")

    print("Loading test data...")
    X_test, y_test = load_images_from_dir(config.TEST_DIR)
    print(f"  Loaded {len(X_test)} test images")

    # Stratified validation split from training data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=config.VAL_SPLIT,
        stratify=y_train_full,
        random_state=config.RANDOM_SEED,
    )
    print(f"  Split: {len(X_train)} train / {len(X_val)} val / {len(X_test)} test")
    print(f"  Image shape: {X_train[0].shape}, CLAHE: {config.USE_CLAHE}")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }


def get_augmentation_layer():
    """Build a Keras augmentation layer for training-time augmentation."""
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom((-0.15, 0.15)),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ], name="augmentation")


def mixup_batch(x: np.ndarray, y: np.ndarray, alpha: float = 0.2):
    """
    Mixup augmentation: blend pairs of images and labels.
    Proven to improve generalization on small datasets.
    """
    import tensorflow as tf
    batch_size = tf.shape(x)[0]
    lam = tf.random.uniform([], 0, alpha)
    indices = tf.random.shuffle(tf.range(batch_size))
    x_mixed = lam * tf.gather(x, indices) + (1 - lam) * x
    y_mixed = lam * tf.cast(tf.gather(y, indices), tf.float32) + (1 - lam) * tf.cast(y, tf.float32)
    return x_mixed, y_mixed


def run_eda(data: dict, save_dir: Path = None):
    """
    Generate exploratory data analysis plots:
    1. Class distribution across splits
    2. Sample image grid (with CLAHE applied)
    3. Pixel intensity distributions
    """
    save_dir = save_dir or config.PLOT_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Class Distribution ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, labels) in zip(axes, [
        ("Train", data["y_train"]),
        ("Validation", data["y_val"]),
        ("Test", data["y_test"]),
    ]):
        counts = Counter(labels)
        bars = ax.bar(
            config.CLASS_NAMES,
            [counts.get(i, 0) for i in range(config.NUM_CLASSES)],
            color=["#e74c3c", "#2ecc71"],
        )
        ax.set_title(f"{name} Set (n={len(labels)})", fontweight="bold")
        ax.set_ylabel("Count")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    str(int(bar.get_height())), ha="center", fontsize=10)
    plt.suptitle("Class Distribution Across Splits", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_dir / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved class_distribution.png")

    # ── 2. Sample Grid ─────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    for row, (class_idx, class_name) in enumerate(zip([0, 1], config.CLASS_NAMES)):
        mask = data["X_train"][data["y_train"] == class_idx]
        indices = np.random.RandomState(42).choice(len(mask), 8, replace=False)
        for col, idx in enumerate(indices):
            axes[row, col].imshow(mask[idx][:, :, 0], cmap="gray")
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_ylabel(class_name, fontsize=12, fontweight="bold")
    plt.suptitle("Sample Eye Images (CLAHE Enhanced)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_dir / "sample_images.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved sample_images.png")

    # ── 3. Pixel Intensity Distribution ────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    for class_idx, class_name, color in zip([0, 1], config.CLASS_NAMES, ["#e74c3c", "#2ecc71"]):
        mask = data["X_train"][data["y_train"] == class_idx]
        pixel_values = mask[:, :, :, 0].flatten()
        ax.hist(pixel_values, bins=50, alpha=0.5, label=class_name, color=color, density=True)
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Density")
    ax.set_title("Pixel Intensity Distribution by Class (After CLAHE)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "pixel_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved pixel_distribution.png")
