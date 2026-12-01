"""
Dataset Exploratory Data Analysis (EDA) - Spatio-Temporal Seismic Grids
Analyzes class imbalance, feature statistics, sample distributions, and visualizes splits.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ...config import REPORTS_DIR, X_GRID_PATH, Y_GRID_PATH


def analyze_grid_dataset(output_image: Path = REPORTS_DIR / "data_analysis_summary.png") -> dict:
    print("=" * 60)
    print("EXPLORATORY DATASET ANALYSIS (EDA)")
    print("=" * 60)

    if not X_GRID_PATH.exists() or not Y_GRID_PATH.exists():
        raise FileNotFoundError(f"Grid dataset missing: {X_GRID_PATH}")

    X = np.load(X_GRID_PATH)
    y = np.load(Y_GRID_PATH)

    print("\nTensor Dimensions:")
    print(f"   X Shape: {X.shape}")
    print(f"   y Shape: {y.shape}")
    print(f"   Dtypes : X={X.dtype}, y={y.dtype}")

    # Class Imbalance Analysis
    print("\n" + "=" * 60)
    print("CLASS IMBALANCE EVALUATION")
    print("=" * 60)

    total_pixels = y.size
    pos_pixels = int(np.sum(y))
    neg_pixels = total_pixels - pos_pixels

    pos_ratio = (pos_pixels / total_pixels) * 100
    neg_ratio = (neg_pixels / total_pixels) * 100
    imbalance_ratio = neg_pixels / pos_pixels if pos_pixels > 0 else float("inf")

    print(f"\n   Total Pixels         : {total_pixels:,}")
    print(f"   Positive (Quake)     : {pos_pixels:,} ({pos_ratio:.4f}%)")
    print(f"   Negative (Normal)    : {neg_pixels:,} ({neg_ratio:.4f}%)")
    print(f"   Imbalance Ratio   : 1 : {imbalance_ratio:.2f}")

    # Sample-level Analysis
    print("\n" + "=" * 60)
    print("SAMPLE-LEVEL DISTRIBUTION")
    print("=" * 60)

    eq_pixels_per_sample = np.array([np.sum(y[i]) for i in range(len(y))])
    samples_with_earthquakes = int(np.sum(eq_pixels_per_sample > 0))

    print(f"   Total Sequences      : {len(y)}")
    print(
        f"   Sequences with Events: {samples_with_earthquakes} ({samples_with_earthquakes / len(y) * 100:.2f}%)"
    )

    # Feature Statistics
    print("\n" + "=" * 60)
    print("FEATURE DESCRIPTIVE STATISTICS")
    print("=" * 60)
    for f in range(X.shape[-1]):
        f_vals = X[:, :, :, :, f]
        print(
            f"   Channel {f}: min={f_vals.min():.2f}, max={f_vals.max():.2f}, mean={f_vals.mean():.4f}, std={f_vals.std():.4f}"
        )

    # Visualizations
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 1. Class Distribution
    axes[0].bar(
        ["Normal (0)", "Earthquake (1)"], [neg_pixels, pos_pixels], color=["#3498db", "#e74c3c"]
    )
    axes[0].set_title("Class Frequency (Log Scale)")
    axes[0].set_ylabel("Pixel Count")
    axes[0].set_yscale("log")

    # 2. Positive pixels per active sequence
    active_samples = eq_pixels_per_sample[eq_pixels_per_sample > 0]
    if len(active_samples) > 0:
        axes[1].hist(active_samples, bins=20, color="#e74c3c", alpha=0.75)
    axes[1].set_title("Active Cells per Positive Sequence")
    axes[1].set_xlabel("Number of Event Cells")
    axes[1].set_ylabel("Sequence Count")

    # 3. Timeline distribution
    split_idx = int(len(y) * 0.8)
    axes[2].plot(eq_pixels_per_sample, color="#e74c3c", alpha=0.6, linewidth=0.8)
    axes[2].axvline(x=split_idx, color="black", linestyle="--", label="80/20 Chrono Split")
    axes[2].set_title("Temporal Event Density")
    axes[2].set_xlabel("Sample Index")
    axes[2].set_ylabel("Active Pixels")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(str(output_image), dpi=150)
    plt.close()
    print(f"\nSummary visual saved to: {output_image}")
    print("=" * 60)

    return {
        "imbalance_ratio": imbalance_ratio,
        "positive_ratio": pos_ratio,
        "total_samples": len(y),
        "active_samples": samples_with_earthquakes,
    }


if __name__ == "__main__":
    analyze_grid_dataset()
