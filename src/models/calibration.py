"""
Confidence Calibration for SPDX License Classifier.

This module provides tools for measuring and improving the calibration
of prediction probabilities, ensuring that confidence scores are meaningful.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.base import BaseEstimator
from sklearn.frozen import FrozenEstimator

# Setup logging
logger = logging.getLogger(__name__)


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, Dict[str, Any]]:
    """
    Compute Expected Calibration Error (ECE).
    
    ECE measures the difference between predicted confidence and actual accuracy.
    Lower ECE indicates better calibration. Target: ECE < 0.05.
    
    Args:
        y_true: True binary labels (1 for correct, 0 for incorrect)
        y_prob: Predicted probabilities (confidence scores)
        n_bins: Number of bins for calibration
        
    Returns:
        Tuple of (ECE value, bin statistics dict)
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    bin_stats = {
        'bin_edges': bin_boundaries.tolist(),
        'bin_accuracies': [],
        'bin_confidences': [],
        'bin_counts': [],
    }
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            # Accuracy and confidence in this bin
            accuracy_in_bin = y_true[in_bin].mean()
            confidence_in_bin = y_prob[in_bin].mean()
            
            # Weighted contribution to ECE
            ece += np.abs(accuracy_in_bin - confidence_in_bin) * prop_in_bin
            
            bin_stats['bin_accuracies'].append(float(accuracy_in_bin))
            bin_stats['bin_confidences'].append(float(confidence_in_bin))
            bin_stats['bin_counts'].append(int(in_bin.sum()))
        else:
            bin_stats['bin_accuracies'].append(None)
            bin_stats['bin_confidences'].append(None)
            bin_stats['bin_counts'].append(0)
    
    return float(ece), bin_stats


def compute_multiclass_ece(
    y_true: List[str],
    y_pred: List[str],
    y_prob_max: List[float],
    n_bins: int = 10,
) -> Tuple[float, Dict[str, Any]]:
    """
    Compute ECE for multiclass classification.
    
    Uses the maximum predicted probability (confidence) and whether
    the prediction was correct.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob_max: Maximum probability for each prediction
        n_bins: Number of bins
        
    Returns:
        Tuple of (ECE value, bin statistics)
    """
    # Convert to binary: 1 if correct, 0 if incorrect
    correct = np.array([1 if t == p else 0 for t, p in zip(y_true, y_pred)])
    confidences = np.array(y_prob_max)
    
    return compute_expected_calibration_error(correct, confidences, n_bins)


def generate_reliability_diagram_data(
    y_true: List[str],
    y_pred: List[str],
    y_prob_max: List[float],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Generate data for a reliability diagram.
    
    A reliability diagram plots predicted confidence vs actual accuracy.
    A perfectly calibrated model would lie on the diagonal.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob_max: Maximum probability for each prediction
        n_bins: Number of bins
        
    Returns:
        Dictionary with data for plotting
    """
    ece, bin_stats = compute_multiclass_ece(y_true, y_pred, y_prob_max, n_bins)
    
    # Filter out empty bins
    valid_indices = [i for i, c in enumerate(bin_stats['bin_counts']) if c > 0]
    
    diagram_data = {
        'ece': ece,
        'n_bins': n_bins,
        'n_samples': len(y_true),
        'bin_midpoints': [],
        'bin_accuracies': [],
        'bin_confidences': [],
        'bin_counts': [],
        'gap_values': [],  # For gap bars in reliability diagram
    }
    
    bin_edges = bin_stats['bin_edges']
    for i in valid_indices:
        midpoint = (bin_edges[i] + bin_edges[i + 1]) / 2
        acc = bin_stats['bin_accuracies'][i]
        conf = bin_stats['bin_confidences'][i]
        
        diagram_data['bin_midpoints'].append(midpoint)
        diagram_data['bin_accuracies'].append(acc)
        diagram_data['bin_confidences'].append(conf)
        diagram_data['bin_counts'].append(bin_stats['bin_counts'][i])
        diagram_data['gap_values'].append(abs(acc - conf))
    
    return diagram_data


def save_reliability_diagram(
    diagram_data: Dict[str, Any],
    output_path: Union[str, Path],
    title: str = "Reliability Diagram",
) -> None:
    """
    Save reliability diagram as PNG image.
    
    Args:
        diagram_data: Data from generate_reliability_diagram_data()
        output_path: Path to save the image
        title: Plot title
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping diagram generation")
        return
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Reliability diagram
    midpoints = diagram_data['bin_midpoints']
    accuracies = diagram_data['bin_accuracies']
    gaps = diagram_data['gap_values']
    
    # Perfect calibration line
    ax1.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    
    # Bar chart showing accuracy per bin
    width = 0.8 / diagram_data['n_bins']
    ax1.bar(midpoints, accuracies, width=width, alpha=0.7, 
            color='steelblue', edgecolor='black', label='Accuracy')
    
    # Gap overlay
    ax1.bar(midpoints, gaps, width=width, bottom=[min(a, m) for a, m in zip(accuracies, midpoints)],
            alpha=0.3, color='red', edgecolor='red', label='Gap')
    
    ax1.set_xlabel('Confidence')
    ax1.set_ylabel('Accuracy')
    ax1.set_title(f'{title}\nECE = {diagram_data["ece"]:.4f}')
    ax1.legend(loc='upper left')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    
    # Histogram of confidences
    counts = diagram_data['bin_counts']
    ax2.bar(midpoints, counts, width=width, alpha=0.7,
            color='steelblue', edgecolor='black')
    ax2.set_xlabel('Confidence')
    ax2.set_ylabel('Count')
    ax2.set_title('Confidence Distribution')
    ax2.set_xlim(0, 1)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Reliability diagram saved to {output_path}")


class CalibratedPipeline:
    """
    Wrapper that adds calibration to a trained classifier pipeline.
    
    Uses sklearn's CalibratedClassifierCV to apply Platt scaling
    (sigmoid) or isotonic regression calibration.
    """
    
    def __init__(
        self,
        base_pipeline,
        method: str = 'sigmoid',  # 'sigmoid' (Platt) or 'isotonic'
    ):
        """
        Initialize calibrated pipeline.
        
        Args:
            base_pipeline: Trained LicenseClassifierPipeline
            method: Calibration method ('sigmoid' or 'isotonic')
        """
        self.base_pipeline = base_pipeline
        self.method = method
        self._calibrator: Optional[CalibratedClassifierCV] = None
        self._is_calibrated = False
    
    def calibrate(
        self,
        X_cal: List[str],
        y_cal: List[str],
        cv: Union[int, str, None] = None,
    ) -> 'CalibratedPipeline':
        """
        Fit calibration on a calibration dataset.
        
        Args:
            X_cal: Calibration texts
            y_cal: Calibration labels (string labels)
            cv: Number of cross-validation folds, or None to use 'prefit' mode with FrozenEstimator
            
        Returns:
            self
        """
        # Get the sklearn pipeline from base
        sklearn_pipeline = self.base_pipeline.pipeline
        
        # Encode labels using the same label encoder used during training
        y_cal_encoded = self.base_pipeline.label_encoder.transform(y_cal)
        
        if cv == 'prefit' or cv is None:
            # Use FrozenEstimator for pre-fitted models (sklearn 1.8+)
            # According to sklearn docs: wrap pre-fitted model in FrozenEstimator
            # Use cv=2 as minimum for small datasets
            logger.info(f"Calibrating with method='{self.method}' using FrozenEstimator (prefit mode)")
            frozen_pipeline = FrozenEstimator(sklearn_pipeline)
            self._calibrator = CalibratedClassifierCV(
                estimator=frozen_pipeline,
                method=self.method,
                cv=2,  # Minimum folds for small datasets
            )
        else:
            logger.info(f"Calibrating with method='{self.method}', cv={cv}")
            self._calibrator = CalibratedClassifierCV(
                estimator=sklearn_pipeline,
                method=self.method,
                cv=cv,
            )
        
        # Fit calibrator with encoded labels
        self._calibrator.fit(X_cal, y_cal_encoded)
        self._is_calibrated = True
        
        logger.info("Calibration complete")
        return self
    
    def predict(self, text: str) -> Tuple[str, float]:
        """
        Predict with calibrated probabilities.
        
        Args:
            text: License text to classify
            
        Returns:
            Tuple of (predicted label, calibrated confidence)
        """
        if not self._is_calibrated:
            raise RuntimeError("Pipeline has not been calibrated yet")
        
        proba = self._calibrator.predict_proba([text])[0]
        pred_idx = np.argmax(proba)
        # Decode the integer label back to string using the label encoder
        pred_label_encoded = self._calibrator.classes_[pred_idx]
        pred_label = self.base_pipeline.label_encoder.inverse_transform([pred_label_encoded])[0]
        confidence = proba[pred_idx]
        
        return pred_label, float(confidence)
    
    def predict_proba(self, text: str) -> Dict[str, float]:
        """
        Get calibrated probability distribution.
        
        Args:
            text: License text
            
        Returns:
            Dictionary mapping labels to calibrated probabilities
        """
        if not self._is_calibrated:
            raise RuntimeError("Pipeline has not been calibrated yet")
        
        proba = self._calibrator.predict_proba([text])[0]
        # Decode integer labels back to string labels
        string_labels = self.base_pipeline.label_encoder.inverse_transform(
            self._calibrator.classes_
        )
        return {
            label: float(prob) 
            for label, prob in zip(string_labels, proba)
        }


def evaluate_calibration(
    pipeline,
    X_test: List[str],
    y_test: List[str],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Evaluate calibration of a trained pipeline.
    
    Args:
        pipeline: Trained LicenseClassifierPipeline
        X_test: Test texts
        y_test: Test labels
        n_bins: Number of bins for ECE
        
    Returns:
        Dictionary with calibration metrics and diagram data
    """
    # Get predictions and confidences
    y_pred = []
    y_prob_max = []
    
    for text in X_test:
        result = pipeline.predict(text)
        y_pred.append(result.spdx_id)
        y_prob_max.append(result.confidence)
    
    # Compute ECE
    ece, bin_stats = compute_multiclass_ece(y_test, y_pred, y_prob_max, n_bins)
    
    # Generate diagram data
    diagram_data = generate_reliability_diagram_data(
        y_test, y_pred, y_prob_max, n_bins
    )
    
    # Accuracy
    accuracy = sum(1 for t, p in zip(y_test, y_pred) if t == p) / len(y_test)
    
    return {
        'ece': ece,
        'accuracy': accuracy,
        'calibration_needed': ece > 0.05,
        'diagram_data': diagram_data,
        'bin_stats': bin_stats,
        'n_samples': len(X_test),
    }


class TemperatureScaling:
    """
    Temperature scaling for probability calibration.
    
    Temperature scaling is a simple post-hoc calibration method that
    learns a single scalar temperature T to divide logits before softmax.
    It's more robust than Platt scaling for small datasets because it
    only has 1 parameter instead of 2*n_classes parameters.
    
    Reference: Guo et al. "On Calibration of Modern Neural Networks" (2017)
    
    Attributes:
        temperature: Learned temperature parameter (T >= 1 means overconfident)
        base_pipeline: The underlying classifier pipeline
    """
    
    def __init__(self, base_pipeline):
        """
        Initialize temperature scaling.
        
        Args:
            base_pipeline: Trained LicenseClassifierPipeline
        """
        self.base_pipeline = base_pipeline
        self.temperature = 1.0  # Default: no scaling
        self._is_calibrated = False
    
    @property
    def is_calibrated(self) -> bool:
        """Check if temperature has been calibrated."""
        return self._is_calibrated
    
    def calibrate(self, X_cal: List[str], y_cal: List[str]) -> 'TemperatureScaling':
        """
        Learn optimal temperature on calibration set.
        
        Uses grid search to find the temperature that minimizes ECE.
        
        Args:
            X_cal: Calibration texts
            y_cal: Calibration labels
            
        Returns:
            self
        """
        from scipy.optimize import minimize_scalar
        
        # Get raw probabilities from base model
        all_proba = []
        for text in X_cal:
            result = self.base_pipeline.predict(text)
            # Get full probability distribution
            proba_dict = self.base_pipeline.predict_proba(text)
            classes = self.base_pipeline.label_encoder.classes_
            proba = [proba_dict.get(c, 0.0) for c in classes]
            all_proba.append(proba)
        
        all_proba = np.array(all_proba)
        
        # Convert to logits (inverse of softmax)
        # Add small epsilon to avoid log(0)
        eps = 1e-10
        all_proba = np.clip(all_proba, eps, 1 - eps)
        logits = np.log(all_proba)
        
        # Encode labels
        y_cal_encoded = self.base_pipeline.label_encoder.transform(y_cal)
        
        def nll_loss(temperature):
            """Negative log likelihood with temperature scaling."""
            if temperature <= 0:
                return float('inf')
            scaled_logits = logits / temperature
            # Softmax
            exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # NLL
            nll = -np.log(probs[np.arange(len(y_cal_encoded)), y_cal_encoded] + eps).mean()
            return nll
        
        # Optimize temperature
        result = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method='bounded')
        self.temperature = result.x
        self._is_calibrated = True
        
        logger.info(f"Temperature scaling calibrated: T = {self.temperature:.4f}")
        return self
    
    def _apply_temperature(self, proba: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to probabilities."""
        eps = 1e-10
        proba = np.clip(proba, eps, 1 - eps)
        logits = np.log(proba)
        scaled_logits = logits / self.temperature
        # Softmax
        exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
        return exp_logits / exp_logits.sum()
    
    def predict(self, text: str) -> Tuple[str, float]:
        """
        Predict with temperature-scaled probabilities.
        
        Args:
            text: License text to classify
            
        Returns:
            Tuple of (predicted label, calibrated confidence)
        """
        if not self._is_calibrated:
            raise RuntimeError("Temperature scaling has not been calibrated yet")
        
        # Get raw probabilities
        proba_dict = self.base_pipeline.predict_proba(text)
        classes = self.base_pipeline.label_encoder.classes_
        proba = np.array([proba_dict.get(c, 0.0) for c in classes])
        
        # Apply temperature scaling
        scaled_proba = self._apply_temperature(proba)
        
        pred_idx = np.argmax(scaled_proba)
        pred_label = classes[pred_idx]
        confidence = scaled_proba[pred_idx]
        
        return pred_label, float(confidence)
    
    def predict_proba(self, text: str) -> Dict[str, float]:
        """
        Get temperature-scaled probability distribution.
        
        Args:
            text: License text
            
        Returns:
            Dictionary mapping labels to calibrated probabilities
        """
        if not self._is_calibrated:
            raise RuntimeError("Temperature scaling has not been calibrated yet")
        
        # Get raw probabilities
        proba_dict = self.base_pipeline.predict_proba(text)
        classes = self.base_pipeline.label_encoder.classes_
        proba = np.array([proba_dict.get(c, 0.0) for c in classes])
        
        # Apply temperature scaling
        scaled_proba = self._apply_temperature(proba)
        
        return {label: float(p) for label, p in zip(classes, scaled_proba)}
