"""
Visualization Module for SPDX License Classifier Evaluation.

Generates publication-quality visualizations:
- Confusion matrix heatmap
- Per-class F1 bar chart
- Confidence distribution histogram
- Precision-recall curves
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving files
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve

from src.config import REPORTS_DIR, MODEL_VERSION, TEST_FILE
from src.evaluation.stratified import LICENSE_FAMILIES, get_license_family

# Setup logging
logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


# =============================================================================
# Confusion Matrix Visualization
# =============================================================================

def generate_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str],
    normalize: bool = False,
) -> np.ndarray:
    """
    Generate confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels  
        labels: Ordered list of class labels
        normalize: Whether to row-normalize
        
    Returns:
        Confusion matrix array
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    if normalize:
        # Row normalize (normalize by true class)
        row_sums = cm.sum(axis=1, keepdims=True)
        # Avoid division by zero
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm = cm.astype(float) / row_sums
    
    return cm


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    title: str = "Confusion Matrix",
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (16, 14),
    normalize: bool = False,
    cmap: str = "Blues",
) -> plt.Figure:
    """
    Plot confusion matrix as a heatmap.
    
    Args:
        cm: Confusion matrix array
        labels: Class labels
        title: Plot title
        output_path: Path to save image (optional)
        figsize: Figure size
        normalize: Whether matrix is normalized
        cmap: Colormap name
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    fmt = '.2f' if normalize else 'd'
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        square=True,
        cbar_kws={'shrink': 0.8},
        annot_kws={'size': 8},
    )
    
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Rotate labels for readability
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {output_path}")
    
    return fig


def compute_family_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute confusion matrix aggregated by license family.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Tuple of (confusion matrix, family labels)
    """
    # Map to families
    y_true_family = [get_license_family(y) for y in y_true]
    y_pred_family = [get_license_family(y) for y in y_pred]
    
    # Get unique families in order
    families = list(LICENSE_FAMILIES.keys())
    
    cm = confusion_matrix(y_true_family, y_pred_family, labels=families)
    return cm, families


def compute_cross_family_confusion_rate(cm: np.ndarray) -> float:
    """
    Compute rate of confusion between different families.
    
    Args:
        cm: Family-level confusion matrix
        
    Returns:
        Cross-family confusion rate (0-1)
    """
    total = cm.sum()
    if total == 0:
        return 0.0
    
    diagonal = np.trace(cm)
    off_diagonal = total - diagonal
    
    return off_diagonal / total


def compute_within_family_confusion_rate(
    y_true: List[str],
    y_pred: List[str],
) -> float:
    """
    Compute rate of confusion within the same family.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Within-family confusion rate
    """
    within_family_errors = 0
    total_errors = 0
    
    for true, pred in zip(y_true, y_pred):
        if true != pred:
            total_errors += 1
            true_family = get_license_family(true)
            pred_family = get_license_family(pred)
            if true_family == pred_family:
                within_family_errors += 1
    
    if total_errors == 0:
        return 0.0
    
    return within_family_errors / total_errors


# =============================================================================
# Per-Class Metrics Visualization
# =============================================================================

def plot_per_class_f1(
    per_class_metrics: List[Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (14, 8),
) -> plt.Figure:
    """
    Plot per-class F1 scores as a bar chart.
    
    Args:
        per_class_metrics: List of dicts with 'spdx_id' and 'f1'
        output_path: Path to save image
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    # Filter to classes with support
    metrics = [m for m in per_class_metrics if m.get('support', 0) > 0]
    
    # Sort by F1 score
    metrics = sorted(metrics, key=lambda x: x['f1'], reverse=True)
    
    labels = [m['spdx_id'] for m in metrics]
    f1_scores = [m['f1'] for m in metrics]
    
    # Color by family
    colors = []
    family_colors = {
        'permissive': '#2ecc71',      # Green
        'weak_copyleft': '#f39c12',   # Orange
        'strong_copyleft': '#e74c3c', # Red
        'other': '#3498db',           # Blue
        'unknown': '#95a5a6',         # Gray
    }
    for label in labels:
        family = get_license_family(label)
        colors.append(family_colors.get(family, '#95a5a6'))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    bars = ax.barh(range(len(labels)), f1_scores, color=colors, edgecolor='black', linewidth=0.5)
    
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('F1 Score', fontsize=12)
    ax.set_title('Per-Class F1 Scores by License', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.05)
    
    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, f1_scores)):
        ax.text(score + 0.02, i, f'{score:.2f}', va='center', fontsize=8)
    
    # Add legend
    legend_patches = [
        plt.Rectangle((0, 0), 1, 1, fc=color, edgecolor='black', linewidth=0.5)
        for family, color in family_colors.items() if family != 'unknown'
    ]
    ax.legend(legend_patches, [f.replace('_', ' ').title() for f in family_colors.keys() if f != 'unknown'],
              loc='lower right', fontsize=9)
    
    # Add threshold line at 0.80
    ax.axvline(x=0.80, color='red', linestyle='--', linewidth=1, label='Target (0.80)')
    
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved per-class F1 chart to {output_path}")
    
    return fig


# =============================================================================
# Confidence Distribution Visualization
# =============================================================================

def plot_confidence_distribution(
    confidences: List[float],
    correct_mask: Optional[List[bool]] = None,
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """
    Plot confidence score distribution.
    
    Args:
        confidences: List of confidence scores
        correct_mask: Optional mask for correct predictions
        output_path: Path to save image
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if correct_mask is not None:
        # Split by correct/incorrect
        correct_conf = [c for c, m in zip(confidences, correct_mask) if m]
        incorrect_conf = [c for c, m in zip(confidences, correct_mask) if not m]
        
        ax.hist(correct_conf, bins=20, alpha=0.7, label='Correct', color='#2ecc71', edgecolor='black')
        ax.hist(incorrect_conf, bins=20, alpha=0.7, label='Incorrect', color='#e74c3c', edgecolor='black')
        ax.legend()
    else:
        ax.hist(confidences, bins=20, alpha=0.7, color='#3498db', edgecolor='black')
    
    ax.set_xlabel('Confidence Score', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Distribution of Prediction Confidence', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    
    # Add statistics
    mean_conf = np.mean(confidences)
    median_conf = np.median(confidences)
    ax.axvline(x=mean_conf, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_conf:.2f}')
    ax.axvline(x=median_conf, color='orange', linestyle='--', linewidth=1.5, label=f'Median: {median_conf:.2f}')
    
    ax.legend(fontsize=9)
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved confidence distribution to {output_path}")
    
    return fig


# =============================================================================
# Main Visualization Function
# =============================================================================

def generate_all_visualizations(
    y_true: List[str],
    y_pred: List[str],
    confidences: List[float],
    per_class_metrics: List[Dict[str, Any]],
    output_dir: Union[str, Path] = REPORTS_DIR,
) -> Dict[str, Path]:
    """
    Generate all evaluation visualizations.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        confidences: Confidence scores
        per_class_metrics: Per-class metrics dicts
        output_dir: Output directory for images
        
    Returns:
        Dictionary of visualization paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    paths = {}
    
    # Filter out UNKNOWN predictions for confusion matrix
    known_mask = [p != 'UNKNOWN' for p in y_pred]
    y_true_known = [y for y, m in zip(y_true, known_mask) if m]
    y_pred_known = [y for y, m in zip(y_pred, known_mask) if m]
    
    # Get unique labels
    all_labels = sorted(set(y_true_known) | set(y_pred_known))
    
    # 1. Full confusion matrix
    logger.info("Generating confusion matrix...")
    cm = generate_confusion_matrix(y_true_known, y_pred_known, all_labels)
    cm_path = output_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, all_labels, f"Confusion Matrix ({len(all_labels)} Classes)", cm_path)
    paths['confusion_matrix'] = cm_path
    
    # 2. Normalized confusion matrix
    cm_norm = generate_confusion_matrix(y_true_known, y_pred_known, all_labels, normalize=True)
    cm_norm_path = output_dir / "confusion_matrix_normalized.png"
    plot_confusion_matrix(cm_norm, all_labels, "Normalized Confusion Matrix", cm_norm_path, normalize=True)
    paths['confusion_matrix_normalized'] = cm_norm_path
    
    # 3. Per-class F1 bar chart
    logger.info("Generating per-class F1 chart...")
    f1_path = output_dir / "per_class_f1.png"
    plot_per_class_f1(per_class_metrics, f1_path)
    paths['per_class_f1'] = f1_path
    
    # 4. Confidence distribution
    logger.info("Generating confidence distribution...")
    correct_mask = [t == p for t, p in zip(y_true, y_pred)]
    conf_path = output_dir / "confidence_dist.png"
    plot_confidence_distribution(confidences, correct_mask, conf_path)
    paths['confidence_dist'] = conf_path
    
    # 5. Family confusion analysis
    logger.info("Computing family confusion rates...")
    family_cm, families = compute_family_confusion_matrix(y_true_known, y_pred_known)
    cross_family_rate = compute_cross_family_confusion_rate(family_cm)
    within_family_rate = compute_within_family_confusion_rate(y_true_known, y_pred_known)
    
    logger.info(f"Cross-family confusion rate: {cross_family_rate:.2%}")
    logger.info(f"Within-family confusion rate: {within_family_rate:.2%}")
    
    # Save family confusion stats
    family_stats = {
        'cross_family_confusion_rate': cross_family_rate,
        'within_family_confusion_rate': within_family_rate,
        'family_confusion_matrix': family_cm.tolist(),
        'families': families,
    }
    family_stats_path = output_dir / "family_confusion_stats.json"
    with open(family_stats_path, 'w') as f:
        json.dump(family_stats, f, indent=2)
    paths['family_confusion_stats'] = family_stats_path
    
    # Close all figures to free memory
    plt.close('all')
    
    return paths


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """Generate visualizations from command line."""
    import argparse
    from src.config import TEST_FILE, MODEL_VERSION
    from src.evaluation.evaluate import load_test_data
    from src.models.model_loader import load_model
    
    parser = argparse.ArgumentParser(description="Generate evaluation visualizations")
    parser.add_argument('--model', '-m', default=MODEL_VERSION, help="Model version")
    parser.add_argument('--test', '-t', default=str(TEST_FILE), help="Test file path")
    parser.add_argument('--out', '-o', default=None, help="Output directory")
    args = parser.parse_args()
    
    # Determine output directory based on model version
    output_dir = args.out if args.out else str(REPORTS_DIR / args.model)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    args.out = output_dir
    
    # Load model and data
    model = load_model(args.model)
    test_df = load_test_data(args.test)
    
    texts = test_df['text'].tolist()
    y_true = test_df['spdx_id'].tolist()
    
    # Run predictions
    logger.info(f"Running predictions on {len(texts)} samples...")
    predictions = []
    confidences = []
    
    for text in texts:
        result = model.predict(text)
        predictions.append(result.spdx_id)
        confidences.append(result.confidence)
    
    # Load per-class metrics from evaluation
    reports_dir = REPORTS_DIR / args.model
    eval_path = reports_dir / f"evaluation_{args.model}.json"
    with open(eval_path) as f:
        eval_data = json.load(f)
    per_class_metrics = eval_data['per_class']
    
    # Generate visualizations
    paths = generate_all_visualizations(
        y_true, predictions, confidences,
        per_class_metrics, args.out
    )
    
    print("\nGenerated visualizations:")
    for name, path in paths.items():
        print(f"  - {name}: {path}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
