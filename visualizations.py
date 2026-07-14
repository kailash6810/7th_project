"""
Visualizations - Cyberbullying Detection System
SafeNet Analytics Project

Reads models/metrics.json, which cyberbullying_analysis.py generates after
training/evaluation. This means these charts always reflect whichever
dataset you actually trained on (Formspring, Twitter, or anything else
standardize_dataset() supports) instead of hardcoded numbers going stale.

Run `python cyberbullying_analysis.py` first if models/metrics.json
doesn't exist yet.
"""

import json
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

MODEL_DIR = "models"
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

if not os.path.exists(METRICS_PATH):
    sys.exit(
        f"ERROR: '{METRICS_PATH}' not found.\n"
        "Run `python cyberbullying_analysis.py` first to train the model "
        "and generate metrics, then re-run this script."
    )

with open(METRICS_PATH) as f:
    metrics = json.load(f)

# Set style for better-looking plots
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")

print("=" * 70)
print("GENERATING VISUALIZATIONS")
print(f"(from {METRICS_PATH}, generated {metrics['generated_at']})")
print("=" * 70)

# Create a large figure with multiple subplots
fig = plt.figure(figsize=(20, 12))

# ============================================================================
# 1. MODEL PERFORMANCE METRICS
# ============================================================================
ax1 = plt.subplot(2, 3, 1)
metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
metric_values = [
    metrics["performance"]["accuracy"],
    metrics["performance"]["precision"],
    metrics["performance"]["recall"],
    metrics["performance"]["f1_score"],
]
colors = ["#667eea", "#764ba2", "#f093fb", "#4facfe"]

bars = ax1.bar(metric_names, metric_values, color=colors, alpha=0.8, edgecolor="black", linewidth=2)
ax1.set_ylim([0, 100])
ax1.set_ylabel("Percentage (%)", fontsize=13, fontweight="bold")
ax1.set_title("Model Performance Metrics", fontsize=15, fontweight="bold", pad=15)
ax1.axhline(y=80, color="red", linestyle="--", alpha=0.3, linewidth=2)
ax1.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, metric_values):
    height = bar.get_height()
    ax1.text(
        bar.get_x() + bar.get_width() / 2.0,
        height + 1,
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=12,
    )

# ============================================================================
# 2. CONFUSION MATRIX
# ============================================================================
ax2 = plt.subplot(2, 3, 2)
cm_data = metrics["confusion_matrix"]
tn, fp = cm_data["true_negative"], cm_data["false_positive"]
fn, tp = cm_data["false_negative"], cm_data["true_positive"]
cm = np.array([[tn, fp], [fn, tp]])

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="RdYlGn_r",
    cbar=False,
    square=True,
    linewidths=2,
    linecolor="black",
    annot_kws={"size": 16, "weight": "bold"},
    ax=ax2,
)

ax2.set_xlabel("Predicted", fontsize=13, fontweight="bold")
ax2.set_ylabel("Actual", fontsize=13, fontweight="bold")
ax2.set_title("Confusion Matrix", fontsize=15, fontweight="bold", pad=15)
ax2.set_xticklabels(["Not CB", "CB"], fontsize=11)
ax2.set_yticklabels(["Not CB", "CB"], fontsize=11, rotation=0)

ax2.text(
    1, 0.2, f"False Positives\n({fp:,})",
    ha="center", fontsize=9, color="red", weight="bold",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)
ax2.text(
    0, 1.2, f"False Negatives\n({fn:,})",
    ha="center", fontsize=9, color="red", weight="bold",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)

# ============================================================================
# 3. CLASS DISTRIBUTION
# ============================================================================
ax3 = plt.subplot(2, 3, 3)
class_dist = metrics["dataset"]["class_distribution"]
categories = list(class_dist.keys())
counts = list(class_dist.values())

# Palette scales to however many categories this dataset actually has
# (e.g. 2 for Formspring's binary Yes/No, 6 for the Twitter dataset)
palette = sns.color_palette("husl", len(categories))

wedges, texts, autotexts = ax3.pie(
    counts,
    labels=[c.replace("_", " ").title() for c in categories],
    autopct="%1.1f%%",
    colors=palette,
    startangle=90,
    textprops={"fontsize": 11, "weight": "bold"},
    explode=[0.02] * len(categories),
)

ax3.set_title(
    f"Dataset Class Distribution\n"
    f"({metrics['dataset']['processed_samples']:,} samples after preprocessing)",
    fontsize=15,
    fontweight="bold",
    pad=15,
)

# ============================================================================
# 4. TOP CYBERBULLYING INDICATORS
# ============================================================================
ax4 = plt.subplot(2, 3, 4)
top_bullying = metrics["top_cyberbullying_indicators"]
words = [item["word"] for item in top_bullying]
weights = [item["weight"] for item in top_bullying]

y_pos = np.arange(len(words))
bars = ax4.barh(
    y_pos, weights, color="#e74c3c", alpha=0.8, edgecolor="black", linewidth=1.5
)
ax4.set_yticks(y_pos)
ax4.set_yticklabels(words, fontsize=11)
ax4.set_xlabel("Feature Weight", fontsize=13, fontweight="bold")
ax4.set_title("Top 10 Cyberbullying Indicators", fontsize=15, fontweight="bold", pad=15)
ax4.invert_yaxis()
ax4.grid(axis="x", alpha=0.3)

max_w = max(weights) if weights else 1
for i, (bar, weight) in enumerate(zip(bars, weights)):
    ax4.text(
        weight + max_w * 0.02, i, f"{weight:.3f}", va="center", fontweight="bold", fontsize=10
    )

# ============================================================================
# 5. TOP NON-CYBERBULLYING INDICATORS
# ============================================================================
ax5 = plt.subplot(2, 3, 5)
top_safe = metrics["top_safe_indicators"]
words_safe = [item["word"] for item in top_safe]
weights_safe = [abs(item["weight"]) for item in top_safe]

y_pos = np.arange(len(words_safe))
bars = ax5.barh(
    y_pos, weights_safe, color="#2ecc71", alpha=0.8, edgecolor="black", linewidth=1.5
)
ax5.set_yticks(y_pos)
ax5.set_yticklabels(words_safe, fontsize=11)
ax5.set_xlabel("Feature Weight (Absolute Value)", fontsize=13, fontweight="bold")
ax5.set_title(
    "Top 10 Non-Cyberbullying Indicators", fontsize=15, fontweight="bold", pad=15
)
ax5.invert_yaxis()
ax5.grid(axis="x", alpha=0.3)

max_ws = max(weights_safe) if weights_safe else 1
for i, (bar, weight) in enumerate(zip(bars, weights_safe)):
    ax5.text(
        weight + max_ws * 0.02, i, f"{weight:.3f}", va="center", fontweight="bold", fontsize=10
    )

# ============================================================================
# 6. ERROR ANALYSIS
# ============================================================================
ax6 = plt.subplot(2, 3, 6)
error_types = ["False\nPositives", "False\nNegatives", "True\nPositives", "True\nNegatives"]
error_counts = [fp, fn, tp, tn]
colors_errors = ["#ff6b6b", "#feca57", "#48dbfb", "#1dd1a1"]

bars = ax6.bar(
    range(len(error_types)),
    error_counts,
    color=colors_errors,
    alpha=0.8,
    edgecolor="black",
    linewidth=2,
)
ax6.set_xticks(range(len(error_types)))
ax6.set_xticklabels(error_types, fontsize=11, fontweight="bold")
ax6.set_ylabel("Count", fontsize=13, fontweight="bold")
ax6.set_title("Classification Results Breakdown", fontsize=15, fontweight="bold", pad=15)
ax6.set_yscale("log")
ax6.grid(axis="y", alpha=0.3)

for bar, count in zip(bars, error_counts):
    height = bar.get_height()
    ax6.text(
        bar.get_x() + bar.get_width() / 2.0,
        height * 1.15,
        f"{count:,}",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=11,
    )

# ============================================================================
# FINAL FORMATTING
# ============================================================================
plt.suptitle(
    "Cyberbullying Detection System - Comprehensive Analysis\nSafeNet Analytics Project",
    fontsize=20,
    fontweight="bold",
    y=0.995,
)
plt.tight_layout(rect=[0, 0, 1, 0.98])

# Save to disk (in addition to showing) so this can be embedded in a report
os.makedirs(MODEL_DIR, exist_ok=True)
output_path = os.path.join(MODEL_DIR, "analysis_visualizations.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\n✓ Saved figure to '{output_path}'")

plt.show()

print("\n✅ Visualizations generated successfully!")
print("📊 6 charts created showing:")
print("   1. Performance metrics")
print("   2. Confusion matrix")
print("   3. Class distribution")
print("   4. Top cyberbullying indicators")
print("   5. Top non-cyberbullying indicators")
print("   6. Error analysis breakdown")
