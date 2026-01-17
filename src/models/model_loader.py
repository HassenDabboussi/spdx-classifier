"""
Model Loader Utility for SPDX License Classifier.

Provides convenient functions for loading trained models with all components
(pipeline, calibrator, ensemble config) and verifying integrity.
"""
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib

from src.config import MODELS_DIR, MODEL_VERSION
from src.models.ml_pipeline import LicenseClassifierPipeline
from src.models.calibration import TemperatureScaling, CalibratedPipeline
from src.models.ensemble import EnsembleClassifier
from src.models.rule_matcher import RuleMatcher

# Setup logging
logger = logging.getLogger(__name__)


class ModelBundle:
    """
    Bundle containing all model components.
    
    Attributes:
        pipeline: Trained ML pipeline
        calibrator: Calibration wrapper (if available)
        ensemble: Ensemble classifier (if available)
        config: Model configuration
        metrics: Training metrics
        classes: List of supported classes
        version: Model version string
    """
    
    def __init__(
        self,
        pipeline: LicenseClassifierPipeline,
        calibrator: Optional[Union[TemperatureScaling, CalibratedPipeline]] = None,
        ensemble: Optional[EnsembleClassifier] = None,
        config: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        classes: Optional[list] = None,
        version: str = MODEL_VERSION,
    ):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.ensemble = ensemble
        self.config = config or {}
        self.metrics = metrics or {}
        self.classes = classes or []
        self.version = version
    
    def predict(self, text: str):
        """
        Predict using the best available method.
        
        Uses ensemble if available, otherwise calibrator, otherwise raw pipeline.
        
        Args:
            text: License text to classify
            
        Returns:
            Prediction result
        """
        if self.ensemble is not None and self.ensemble.is_ready:
            return self.ensemble.predict(text)
        elif self.calibrator is not None:
            label, confidence = self.calibrator.predict(text)
            return type('PredictionResult', (), {
                'spdx_id': label, 
                'confidence': confidence
            })()
        else:
            return self.pipeline.predict(text)
    
    def predict_proba(self, text: str) -> Dict[str, float]:
        """
        Get probability distribution.
        
        Uses calibrator if available for calibrated probabilities.
        
        Args:
            text: License text
            
        Returns:
            Dictionary mapping labels to probabilities
        """
        if self.calibrator is not None:
            return self.calibrator.predict_proba(text)
        else:
            return self.pipeline.predict_proba(text)
    
    def predict_top_k(self, text: str, k: int = 3) -> list:
        """
        Get top-k predictions.
        
        Args:
            text: License text
            k: Number of top predictions
            
        Returns:
            List of (spdx_id, confidence) tuples sorted by confidence
        """
        # Get probability distribution
        proba_dict = self.predict_proba(text)
        
        # Sort by probability descending
        sorted_preds = sorted(proba_dict.items(), key=lambda x: x[1], reverse=True)
        
        # Return top-k as list of tuples
        return sorted_preds[:k]


def load_model(
    version: str = MODEL_VERSION,
    models_dir: Union[str, Path] = MODELS_DIR,
    include_ensemble: bool = True,
    verify_integrity: bool = True,
) -> ModelBundle:
    """
    Load a trained model by version.
    
    Loads the pipeline, calibrator (if available), and ensemble config.
    Optionally verifies file integrity using checksums.
    
    Args:
        version: Model version string (e.g., "v1.0.0")
        models_dir: Base models directory
        include_ensemble: Whether to create ensemble classifier
        verify_integrity: Whether to verify file checksums
        
    Returns:
        ModelBundle with all components
        
    Raises:
        FileNotFoundError: If model directory doesn't exist
        ValueError: If integrity check fails
    """
    models_dir = Path(models_dir)
    model_dir = models_dir / version
    
    if not model_dir.exists():
        raise FileNotFoundError(f"Model version not found: {model_dir}")
    
    logger.info(f"Loading model from {model_dir}")
    
    # Verify integrity if checksums exist
    if verify_integrity:
        checksums_file = model_dir / "checksums.sha256"
        if checksums_file.exists():
            verify_checksums(model_dir, checksums_file)
            logger.info("Integrity verification passed")
    
    # Load pipeline
    pipeline = LicenseClassifierPipeline.load(model_dir)
    logger.info("Loaded ML pipeline")
    
    # Load config
    config_file = model_dir / "config.json"
    config = {}
    if config_file.exists():
        with open(config_file, 'r') as f:
            config = json.load(f)
    
    # Load metrics
    metrics_file = model_dir / "metrics.json"
    metrics = {}
    if metrics_file.exists():
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
    
    # Load classes
    classes_file = model_dir / "classes.json"
    classes = []
    if classes_file.exists():
        with open(classes_file, 'r') as f:
            classes = json.load(f)
    
    # Load calibrator if available
    calibrator = None
    calibrator_file = model_dir / "calibrator.joblib"
    if calibrator_file.exists():
        cal_data = joblib.load(calibrator_file)
        
        if isinstance(cal_data, dict):
            if cal_data.get('type') == 'temperature_scaling':
                calibrator = TemperatureScaling(pipeline)
                calibrator.temperature = cal_data['temperature']
                calibrator._is_calibrated = True
                logger.info(f"Loaded temperature scaling calibrator (T={cal_data['temperature']:.4f})")
            elif cal_data.get('type') == 'platt_scaling':
                calibrator = CalibratedPipeline(pipeline)
                calibrator._calibrator = cal_data['calibrator']
                calibrator._is_calibrated = True
                logger.info("Loaded Platt scaling calibrator")
        else:
            # Legacy format - assume it's a sklearn calibrator
            calibrator = CalibratedPipeline(pipeline)
            calibrator._calibrator = cal_data
            calibrator._is_calibrated = True
            logger.info("Loaded legacy calibrator")
    
    # Load ensemble if requested
    ensemble = None
    if include_ensemble:
        ensemble_config_file = model_dir / "ensemble_config.json"
        if ensemble_config_file.exists():
            try:
                rule_matcher = RuleMatcher()
                ensemble = EnsembleClassifier.load(
                    model_dir,
                    rule_matcher=rule_matcher,
                    ml_pipeline=pipeline,
                )
                logger.info("Loaded ensemble classifier")
            except Exception as e:
                logger.warning(f"Could not load ensemble: {e}")
    
    return ModelBundle(
        pipeline=pipeline,
        calibrator=calibrator,
        ensemble=ensemble,
        config=config,
        metrics=metrics,
        classes=classes,
        version=version,
    )


def compute_file_hash(filepath: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def generate_checksums(model_dir: Union[str, Path]) -> Dict[str, str]:
    """
    Generate SHA256 checksums for all model files.
    
    Args:
        model_dir: Model directory
        
    Returns:
        Dictionary mapping filenames to checksums
    """
    model_dir = Path(model_dir)
    checksums = {}
    
    # Files to hash (excluding checksums file itself)
    files_to_hash = [
        "pipeline.joblib",
        "calibrator.joblib",
        "ensemble_config.json",
        "config.json",
        "metrics.json",
        "classes.json",
    ]
    
    for filename in files_to_hash:
        filepath = model_dir / filename
        if filepath.exists():
            checksums[filename] = compute_file_hash(filepath)
            logger.debug(f"Computed hash for {filename}")
    
    return checksums


def save_checksums(model_dir: Union[str, Path]) -> Path:
    """
    Generate and save checksums for model directory.
    
    Args:
        model_dir: Model directory
        
    Returns:
        Path to checksums file
    """
    model_dir = Path(model_dir)
    checksums = generate_checksums(model_dir)
    
    checksums_file = model_dir / "checksums.sha256"
    with open(checksums_file, 'w') as f:
        for filename, checksum in sorted(checksums.items()):
            f.write(f"{checksum}  {filename}\n")
    
    logger.info(f"Saved checksums to {checksums_file}")
    return checksums_file


def verify_checksums(
    model_dir: Union[str, Path],
    checksums_file: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Verify model file integrity using checksums.
    
    Args:
        model_dir: Model directory
        checksums_file: Path to checksums file (default: model_dir/checksums.sha256)
        
    Returns:
        True if all checksums match
        
    Raises:
        ValueError: If any checksum doesn't match
    """
    model_dir = Path(model_dir)
    
    if checksums_file is None:
        checksums_file = model_dir / "checksums.sha256"
    else:
        checksums_file = Path(checksums_file)
    
    if not checksums_file.exists():
        logger.warning("No checksums file found, skipping verification")
        return True
    
    # Parse checksums file
    expected_checksums = {}
    with open(checksums_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split('  ', 1)
                if len(parts) == 2:
                    checksum, filename = parts
                    expected_checksums[filename] = checksum
    
    # Verify each file
    for filename, expected_hash in expected_checksums.items():
        filepath = model_dir / filename
        if not filepath.exists():
            raise ValueError(f"Missing file: {filename}")
        
        actual_hash = compute_file_hash(filepath)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Integrity check failed for {filename}: "
                f"expected {expected_hash[:16]}..., got {actual_hash[:16]}..."
            )
    
    return True


def list_available_models(models_dir: Union[str, Path] = MODELS_DIR) -> list:
    """
    List all available model versions.
    
    Args:
        models_dir: Base models directory
        
    Returns:
        List of version strings
    """
    models_dir = Path(models_dir)
    versions = []
    
    if models_dir.exists():
        for item in models_dir.iterdir():
            if item.is_dir() and (item / "pipeline.joblib").exists():
                versions.append(item.name)
    
    return sorted(versions, reverse=True)


def get_latest_model(models_dir: Union[str, Path] = MODELS_DIR) -> Optional[str]:
    """
    Get the latest model version.
    
    Args:
        models_dir: Base models directory
        
    Returns:
        Latest version string, or None if no models found
    """
    versions = list_available_models(models_dir)
    return versions[0] if versions else None
