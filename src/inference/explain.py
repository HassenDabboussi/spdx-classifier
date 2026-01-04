"""
Feature Importance & Explainability Module for SPDX License Classifier.

Provides model interpretability by:
- Extracting LR coefficients per class
- Mapping coefficients to TF-IDF feature names
- Ranking top features per class
- Explaining individual predictions
"""
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, MODEL_VERSION, MODELS_DIR

# Setup logging
logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class FeatureImportance:
    """A single feature's importance for a class."""
    feature: str
    coefficient: float
    rank: int
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'feature': self.feature,
            'coefficient': float(self.coefficient),
            'rank': int(self.rank),
        }


@dataclass
class ClassFeatures:
    """Top features for a single class."""
    spdx_id: str
    top_positive: List[FeatureImportance]  # Features that indicate this license
    top_negative: List[FeatureImportance]  # Features that indicate NOT this license
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'spdx_id': self.spdx_id,
            'top_positive': [f.to_dict() for f in self.top_positive],
            'top_negative': [f.to_dict() for f in self.top_negative],
        }


@dataclass
class PredictionExplanation:
    """Explanation for a single prediction."""
    predicted_label: str
    confidence: float
    top_contributing_features: List[Tuple[str, float]]
    top_opposing_features: List[Tuple[str, float]]
    text_snippet: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'predicted_label': self.predicted_label,
            'confidence': self.confidence,
            'top_contributing_features': self.top_contributing_features,
            'top_opposing_features': self.top_opposing_features,
            'text_snippet': self.text_snippet,
        }


# =============================================================================
# Feature Extraction Functions
# =============================================================================

def extract_coefficients(pipeline_wrapper) -> Tuple[np.ndarray, List[str]]:
    """
    Extract LR coefficients from LicenseClassifierPipeline.
    
    Args:
        pipeline_wrapper: Trained LicenseClassifierPipeline object
        
    Returns:
        Tuple of (coefficient matrix [n_classes, n_features], class labels as SPDX IDs)
    """
    # Access the sklearn pipeline
    pipeline = pipeline_wrapper.pipeline
    
    # Access the classifier step
    clf = pipeline.named_steps.get('clf')
    if clf is None:
        for name, step in pipeline.named_steps.items():
            if hasattr(step, 'coef_'):
                clf = step
                break
    
    if clf is None:
        raise ValueError("Could not find classifier in pipeline")
    
    coefficients = clf.coef_
    
    # Get class names from label_encoder (SPDX IDs, not numeric indices)
    classes = list(pipeline_wrapper.classes_)
    
    return coefficients, classes


def extract_feature_names(pipeline_wrapper) -> List[str]:
    """
    Extract feature names from TF-IDF vectorizer.
    
    Args:
        pipeline_wrapper: Trained LicenseClassifierPipeline
        
    Returns:
        List of feature names (vocabulary terms)
    """
    pipeline = pipeline_wrapper.pipeline
    
    # Access the TF-IDF step in the pipeline
    tfidf = pipeline.named_steps.get('tfidf')
    if tfidf is None:
        # Try alternate names
        for name, step in pipeline.named_steps.items():
            if hasattr(step, 'get_feature_names_out'):
                tfidf = step
                break
    
    if tfidf is None:
        raise ValueError("Could not find TF-IDF vectorizer in pipeline")
    
    return list(tfidf.get_feature_names_out())


def get_top_features_for_class(
    class_idx: int,
    coefficients: np.ndarray,
    feature_names: List[str],
    top_k: int = 20,
) -> Tuple[List[FeatureImportance], List[FeatureImportance]]:
    """
    Get top positive and negative features for a class.
    
    Args:
        class_idx: Index of the class
        coefficients: Coefficient matrix
        feature_names: List of feature names
        top_k: Number of top features to return
        
    Returns:
        Tuple of (top_positive, top_negative) FeatureImportance lists
    """
    class_coefs = coefficients[class_idx]
    
    # Get indices sorted by coefficient value
    sorted_indices = np.argsort(class_coefs)
    
    # Top positive (highest coefficients)
    top_positive_idx = sorted_indices[-top_k:][::-1]
    top_positive = [
        FeatureImportance(
            feature=str(feature_names[int(i)]),
            coefficient=float(class_coefs[i]),
            rank=int(rank + 1),
        )
        for rank, i in enumerate(top_positive_idx)
    ]
    
    # Top negative (lowest/most negative coefficients)
    top_negative_idx = sorted_indices[:top_k]
    top_negative = [
        FeatureImportance(
            feature=str(feature_names[int(i)]),
            coefficient=float(class_coefs[i]),
            rank=int(rank + 1),
        )
        for rank, i in enumerate(top_negative_idx)
    ]
    
    return top_positive, top_negative


def extract_all_class_features(
    pipeline_wrapper,
    top_k: int = 20,
) -> Dict[str, ClassFeatures]:
    """
    Extract top features for all classes.
    
    Args:
        pipeline_wrapper: Trained LicenseClassifierPipeline
        top_k: Number of top features per class
        
    Returns:
        Dictionary mapping spdx_id to ClassFeatures
    """
    feature_names = extract_feature_names(pipeline_wrapper)
    coefficients, classes = extract_coefficients(pipeline_wrapper)
    
    logger.info(f"Extracting top-{top_k} features for {len(classes)} classes")
    logger.info(f"Total features in vocabulary: {len(feature_names)}")
    
    result = {}
    for idx, spdx_id in enumerate(classes):
        top_pos, top_neg = get_top_features_for_class(
            idx, coefficients, feature_names, top_k
        )
        result[spdx_id] = ClassFeatures(
            spdx_id=spdx_id,
            top_positive=top_pos,
            top_negative=top_neg,
        )
    
    return result


# =============================================================================
# Prediction Explanation
# =============================================================================

def explain_prediction(
    text: str,
    pipeline,
    top_k: int = 10,
) -> PredictionExplanation:
    """
    Explain a single prediction by showing which features contributed most.
    
    Args:
        text: Input license text
        pipeline: Trained sklearn pipeline
        top_k: Number of top features to show
        
    Returns:
        PredictionExplanation with contributing features
    """
    # Get prediction
    predicted_label = pipeline.predict([text])[0]
    probas = pipeline.predict_proba([text])[0]
    confidence = float(np.max(probas))
    
    # Get the class index
    classes = list(pipeline.named_steps['clf'].classes_)
    class_idx = classes.index(predicted_label)
    
    # Transform text to TF-IDF
    tfidf = pipeline.named_steps['tfidf']
    text_vector = tfidf.transform([text]).toarray()[0]
    
    # Get coefficients for predicted class
    coefficients = pipeline.named_steps['clf'].coef_[class_idx]
    feature_names = extract_feature_names(pipeline)
    
    # Compute feature contributions (coefficient * feature value)
    contributions = coefficients * text_vector
    
    # Get non-zero contributions
    nonzero_idx = np.where(text_vector > 0)[0]
    
    # Sort by contribution
    contrib_pairs = [(feature_names[i], contributions[i]) for i in nonzero_idx]
    contrib_pairs.sort(key=lambda x: x[1], reverse=True)
    
    # Top contributing (positive)
    top_contributing = contrib_pairs[:top_k]
    
    # Top opposing (negative)
    top_opposing = contrib_pairs[-top_k:][::-1]
    
    return PredictionExplanation(
        predicted_label=predicted_label,
        confidence=confidence,
        top_contributing_features=top_contributing,
        top_opposing_features=top_opposing,
        text_snippet=text[:200] + "..." if len(text) > 200 else text,
    )


# =============================================================================
# Report Generation
# =============================================================================

def generate_features_csv(
    class_features: Dict[str, ClassFeatures],
    output_path: Union[str, Path],
) -> None:
    """
    Generate CSV report of top features per class.
    
    Args:
        class_features: Dictionary of ClassFeatures
        output_path: Output CSV path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    rows = []
    for spdx_id, features in sorted(class_features.items()):
        for feat in features.top_positive:
            rows.append({
                'spdx_id': spdx_id,
                'feature': feat.feature,
                'coefficient': feat.coefficient,
                'rank': feat.rank,
                'type': 'positive',
            })
        for feat in features.top_negative:
            rows.append({
                'spdx_id': spdx_id,
                'feature': feat.feature,
                'coefficient': feat.coefficient,
                'rank': feat.rank,
                'type': 'negative',
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved top features to {output_path}")


def generate_distinguishing_features_report(
    class_features: Dict[str, ClassFeatures],
    confusable_pairs: List[Tuple[str, str]],
    output_path: Union[str, Path],
) -> None:
    """
    Generate report showing distinguishing features for commonly confused pairs.
    
    Args:
        class_features: Dictionary of ClassFeatures
        confusable_pairs: List of (license1, license2) pairs that are commonly confused
        output_path: Output markdown path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    lines = [
        "# Distinguishing Features for Confusable License Pairs",
        "",
        "This report shows the top features that distinguish commonly confused licenses.",
        "",
    ]
    
    for lic1, lic2 in confusable_pairs:
        if lic1 not in class_features or lic2 not in class_features:
            continue
        
        lines.extend([
            f"## {lic1} vs {lic2}",
            "",
            f"### Features that indicate {lic1} (not {lic2})",
            "",
            "| Rank | Feature | Coefficient |",
            "|------|---------|-------------|",
        ])
        
        # Get top features unique to lic1
        feat1_set = {f.feature for f in class_features[lic1].top_positive[:10]}
        feat2_set = {f.feature for f in class_features[lic2].top_positive[:10]}
        
        unique_to_1 = feat1_set - feat2_set
        for feat in class_features[lic1].top_positive[:10]:
            if feat.feature in unique_to_1:
                lines.append(f"| {feat.rank} | `{feat.feature}` | {feat.coefficient:.4f} |")
        
        lines.extend([
            "",
            f"### Features that indicate {lic2} (not {lic1})",
            "",
            "| Rank | Feature | Coefficient |",
            "|------|---------|-------------|",
        ])
        
        unique_to_2 = feat2_set - feat1_set
        for feat in class_features[lic2].top_positive[:10]:
            if feat.feature in unique_to_2:
                lines.append(f"| {feat.rank} | `{feat.feature}` | {feat.coefficient:.4f} |")
        
        lines.append("")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    logger.info(f"Saved distinguishing features report to {output_path}")


def print_class_features(class_features: ClassFeatures, top_k: int = 10) -> None:
    """Print top features for a class."""
    print(f"\n{'=' * 60}")
    print(f"TOP FEATURES FOR: {class_features.spdx_id}")
    print('=' * 60)
    
    print("\n--- Positive Indicators (features that suggest this license) ---")
    for feat in class_features.top_positive[:top_k]:
        print(f"  {feat.rank:2d}. {feat.feature:<30} {feat.coefficient:+.4f}")
    
    print("\n--- Negative Indicators (features that suggest NOT this license) ---")
    for feat in class_features.top_negative[:top_k]:
        print(f"  {feat.rank:2d}. {feat.feature:<30} {feat.coefficient:+.4f}")


def run_explainability_analysis(
    model_version: str = MODEL_VERSION,
    output_dir: Union[str, Path] = REPORTS_DIR,
    top_k: int = 20,
) -> Dict[str, ClassFeatures]:
    """
    Run full explainability analysis.
    
    Args:
        model_version: Model version to analyze
        output_dir: Output directory for reports
        top_k: Number of top features per class
        
    Returns:
        Dictionary of ClassFeatures
    """
    from src.models.model_loader import load_model
    
    output_dir = Path(output_dir)
    logger.info(f"Running explainability analysis for model {model_version}")
    
    # Load model
    model = load_model(model_version)
    pipeline_wrapper = model.pipeline  # ModelBundle.pipeline -> LicenseClassifierPipeline
    
    # Extract features (pass wrapper, not internal sklearn pipeline)
    class_features = extract_all_class_features(pipeline_wrapper, top_k)
    
    # Generate CSV report
    generate_features_csv(
        class_features,
        output_dir / "top_features_per_class.csv"
    )
    
    # Define confusable pairs based on common confusion patterns
    confusable_pairs = [
        ("GPL-2.0-only", "GPL-3.0-only"),
        ("GPL-2.0-only", "GPL-2.0-or-later"),
        ("GPL-3.0-only", "GPL-3.0-or-later"),
        ("LGPL-2.1-only", "LGPL-3.0-only"),
        ("LGPL-3.0-only", "LGPL-3.0-or-later"),
        ("AGPL-3.0-only", "GPL-3.0-only"),
        ("MIT", "ISC"),
        ("BSD-2-Clause", "BSD-3-Clause"),
    ]
    
    # Generate distinguishing features report
    generate_distinguishing_features_report(
        class_features,
        confusable_pairs,
        output_dir / "distinguishing_features.md"
    )
    
    # Save full analysis as JSON
    json_data = {
        str(spdx_id): cf.to_dict() for spdx_id, cf in class_features.items()
    }
    with open(output_dir / "feature_importance.json", 'w') as f:
        json.dump(json_data, f, indent=2, default=str)
    logger.info(f"Saved feature importance to {output_dir / 'feature_importance.json'}")
    
    return class_features


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """Run explainability analysis from command line."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run feature importance analysis")
    parser.add_argument('--model', '-m', default=MODEL_VERSION, help="Model version")
    parser.add_argument('--out', '-o', default=str(REPORTS_DIR), help="Output directory")
    parser.add_argument('--top-k', '-k', type=int, default=20, help="Top features per class")
    parser.add_argument('--show', '-s', nargs='*', help="Show features for specific classes")
    args = parser.parse_args()
    
    # Run analysis
    class_features = run_explainability_analysis(
        model_version=args.model,
        output_dir=args.out,
        top_k=args.top_k,
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("EXPLAINABILITY ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"\nAnalyzed {len(class_features)} classes")
    print(f"Top {args.top_k} positive and negative features extracted for each")
    print(f"\nReports saved to {args.out}:")
    print(f"  - top_features_per_class.csv")
    print(f"  - distinguishing_features.md")
    print(f"  - feature_importance.json")
    
    # Show specific classes if requested
    if args.show:
        for spdx_id in args.show:
            if spdx_id in class_features:
                print_class_features(class_features[spdx_id], top_k=10)
            else:
                print(f"\nClass {spdx_id} not found in model")


def get_top_features(
    model,
    text: str,
    predicted_class: str,
    top_n: int = 10
) -> List[Tuple[str, float]]:
    """
    Get top features that contributed to a specific prediction.
    
    Args:
        model: Loaded EnsembleClassifier model
        text: Input text that was classified
        predicted_class: The predicted SPDX ID
        top_n: Number of top features to return
        
    Returns:
        List of (feature_name, coefficient) tuples
    """
    # Get the ML pipeline from the ensemble
    # Handle both EnsembleClassifier and direct pipeline
    if hasattr(model, 'ensemble'):
        ml_pipeline = model.ensemble.ml_pipeline
    elif hasattr(model, 'ml_pipeline'):
        ml_pipeline = model.ml_pipeline
    else:
        logger.warning("Model does not have ml_pipeline attribute")
        return []
    
    # Transform the text to get feature vector
    text_vector = ml_pipeline.vectorizer.transform([text])
    
    # Get coefficients for the predicted class
    label_encoder = ml_pipeline.label_encoder
    try:
        class_idx = list(label_encoder.classes_).index(predicted_class)
    except ValueError:
        logger.warning(f"Class {predicted_class} not found in model")
        return []
    
    # Get feature names
    feature_names = ml_pipeline.vectorizer.get_feature_names_out()
    
    # Get coefficients for this class
    coefficients = ml_pipeline.classifier.coef_[class_idx]
    
    # Get non-zero features in the input text
    nonzero_indices = text_vector.nonzero()[1]
    
    # Calculate contribution of each feature (coefficient * feature_value)
    contributions = []
    for idx in nonzero_indices:
        feature_name = feature_names[idx]
        coef = coefficients[idx]
        value = text_vector[0, idx]
        contribution = coef * value
        contributions.append((feature_name, contribution))
    
    # Sort by absolute contribution
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    
    return contributions[:top_n]


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
