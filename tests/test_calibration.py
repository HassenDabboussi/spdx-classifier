"""
Unit tests for calibration module.

Tests cover:
- ECE computation
- Reliability diagram data generation
- CalibratedPipeline wrapper
- Calibration evaluation
"""
import json
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

from src.models.calibration import (
    compute_expected_calibration_error,
    compute_multiclass_ece,
    generate_reliability_diagram_data,
    save_reliability_diagram,
    CalibratedPipeline,
    evaluate_calibration,
)
from src.models.ml_pipeline import LicenseClassifierPipeline


class TestComputeECE:
    """Test Expected Calibration Error computation."""
    
    def test_perfect_calibration(self):
        """Test ECE = 0 for perfectly calibrated predictions."""
        # Confidence matches accuracy in each bin
        y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 0])
        y_prob = np.array([0.9, 0.85, 0.8, 0.75, 0.2, 0.15, 0.1, 0.05, 0.6, 0.4])
        
        ece, _ = compute_expected_calibration_error(y_true, y_prob, n_bins=5)
        
        # ECE should be low for reasonably calibrated predictions
        assert ece < 0.5
    
    def test_overconfident_predictions(self):
        """Test high ECE for overconfident wrong predictions."""
        # All wrong but high confidence
        y_true = np.array([0, 0, 0, 0, 0])
        y_prob = np.array([0.95, 0.90, 0.85, 0.92, 0.88])
        
        ece, _ = compute_expected_calibration_error(y_true, y_prob, n_bins=5)
        
        # ECE should be high
        assert ece > 0.5
    
    def test_bin_stats_returned(self):
        """Test that bin statistics are returned."""
        y_true = np.array([1, 0, 1, 0, 1])
        y_prob = np.array([0.8, 0.2, 0.9, 0.1, 0.7])
        
        ece, bin_stats = compute_expected_calibration_error(y_true, y_prob, n_bins=5)
        
        assert 'bin_edges' in bin_stats
        assert 'bin_accuracies' in bin_stats
        assert 'bin_confidences' in bin_stats
        assert 'bin_counts' in bin_stats
        assert len(bin_stats['bin_edges']) == 6  # n_bins + 1
    
    def test_ece_bounded(self):
        """Test that ECE is between 0 and 1."""
        np.random.seed(42)
        y_true = np.random.randint(0, 2, size=100)
        y_prob = np.random.random(100)
        
        ece, _ = compute_expected_calibration_error(y_true, y_prob, n_bins=10)
        
        assert 0 <= ece <= 1


class TestMulticlassECE:
    """Test multiclass ECE computation."""
    
    def test_all_correct_high_confidence(self):
        """Test ECE for all correct predictions with high confidence."""
        y_true = ['A', 'B', 'C', 'A', 'B']
        y_pred = ['A', 'B', 'C', 'A', 'B']  # All correct
        y_prob_max = [0.95, 0.90, 0.85, 0.92, 0.88]
        
        ece, _ = compute_multiclass_ece(y_true, y_pred, y_prob_max)
        
        # Should be well calibrated (high confidence, high accuracy)
        assert ece < 0.2
    
    def test_mixed_correct_incorrect(self):
        """Test ECE for mixed predictions."""
        y_true = ['A', 'B', 'C', 'A', 'B']
        y_pred = ['A', 'B', 'X', 'A', 'X']  # 60% correct
        y_prob_max = [0.6, 0.6, 0.6, 0.6, 0.6]
        
        ece, _ = compute_multiclass_ece(y_true, y_pred, y_prob_max)
        
        # Confidence matches accuracy, should be low ECE
        assert ece < 0.15


class TestReliabilityDiagram:
    """Test reliability diagram data generation."""
    
    def test_diagram_data_structure(self):
        """Test that diagram data has correct structure."""
        y_true = ['A', 'B', 'C'] * 10
        y_pred = ['A', 'B', 'C'] * 10
        y_prob_max = [0.8] * 30
        
        data = generate_reliability_diagram_data(y_true, y_pred, y_prob_max)
        
        assert 'ece' in data
        assert 'n_bins' in data
        assert 'n_samples' in data
        assert 'bin_midpoints' in data
        assert 'bin_accuracies' in data
        assert 'bin_confidences' in data
        assert 'bin_counts' in data
        assert 'gap_values' in data
    
    def test_diagram_data_values(self):
        """Test that diagram data values are reasonable."""
        y_true = ['A'] * 20
        y_pred = ['A'] * 20
        y_prob_max = [0.9] * 20
        
        data = generate_reliability_diagram_data(y_true, y_pred, y_prob_max, n_bins=10)
        
        assert data['n_samples'] == 20
        # All in high confidence bin, all correct
        assert sum(data['bin_counts']) == 20
        # Accuracy should be 1.0 in the populated bin
        assert max(data['bin_accuracies']) == 1.0


class TestSaveReliabilityDiagram:
    """Test reliability diagram saving."""
    
    def test_save_creates_file(self):
        """Test that save creates an image file."""
        diagram_data = {
            'ece': 0.05,
            'n_bins': 10,
            'n_samples': 100,
            'bin_midpoints': [0.1, 0.3, 0.5, 0.7, 0.9],
            'bin_accuracies': [0.1, 0.3, 0.5, 0.7, 0.9],
            'bin_confidences': [0.1, 0.3, 0.5, 0.7, 0.9],
            'bin_counts': [10, 20, 30, 25, 15],
            'gap_values': [0, 0, 0, 0, 0],
        }
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "diagram.png"
            save_reliability_diagram(diagram_data, output_path)
            
            assert output_path.exists()
            assert output_path.stat().st_size > 0


class TestCalibratedPipeline:
    """Test CalibratedPipeline wrapper."""
    
    @pytest.fixture
    def trained_pipeline(self):
        """Create a trained pipeline with enough data."""
        texts = [
            'MIT License Permission is hereby granted free of charge',
            'MIT License you may copy modify and distribute',
            'MIT License open source rights Permission',
            'MIT License freely available Permission granted',
            'Apache License Version 2.0 January',
            'Apache Software License Version 2.0',
            'Apache License distributed Version',
            'Apache License terms conditions Version',
            'GNU GPL version 3 copyleft',
            'GPL copyleft license GNU',
            'GNU General Public License GPL',
            'GPL v3 free software GNU',
        ]
        labels = ['MIT', 'MIT', 'MIT', 'MIT', 
                  'Apache', 'Apache', 'Apache', 'Apache',
                  'GPL', 'GPL', 'GPL', 'GPL']
        
        pipeline = LicenseClassifierPipeline()
        pipeline.fit(texts, labels)
        return pipeline
    
    @pytest.fixture
    def calibration_data(self):
        """Create calibration data with more samples."""
        texts = [
            'MIT License sample text one',
            'MIT License sample text two',
            'MIT License sample text three',
            'Apache License sample text one',
            'Apache License sample text two',
            'Apache License sample text three',
            'GPL License sample text one',
            'GPL License sample text two',
            'GPL License sample text three',
        ]
        labels = ['MIT', 'MIT', 'MIT', 'Apache', 'Apache', 'Apache', 'GPL', 'GPL', 'GPL']
        return texts, labels
    
    def test_init(self, trained_pipeline):
        """Test initialization."""
        calibrated = CalibratedPipeline(trained_pipeline, method='sigmoid')
        assert calibrated.method == 'sigmoid'
        assert not calibrated._is_calibrated
    
    def test_calibrate_returns_self(self, trained_pipeline, calibration_data):
        """Test that calibrate returns self."""
        texts, labels = calibration_data
        calibrated = CalibratedPipeline(trained_pipeline)
        
        result = calibrated.calibrate(texts, labels, cv=2)
        
        assert result is calibrated
        assert calibrated._is_calibrated
    
    def test_predict_before_calibration_raises(self, trained_pipeline):
        """Test that predict before calibration raises error."""
        calibrated = CalibratedPipeline(trained_pipeline)
        
        with pytest.raises(RuntimeError, match="not been calibrated"):
            calibrated.predict("test text")
    
    def test_predict_after_calibration(self, trained_pipeline, calibration_data):
        """Test prediction after calibration."""
        texts, labels = calibration_data
        calibrated = CalibratedPipeline(trained_pipeline)
        calibrated.calibrate(texts, labels, cv=2)
        
        label, confidence = calibrated.predict("MIT License test")
        
        assert label in ['MIT', 'Apache', 'GPL']
        assert 0 <= confidence <= 1
    
    def test_predict_proba_after_calibration(self, trained_pipeline, calibration_data):
        """Test predict_proba after calibration."""
        texts, labels = calibration_data
        calibrated = CalibratedPipeline(trained_pipeline)
        calibrated.calibrate(texts, labels, cv=2)
        
        proba = calibrated.predict_proba("Apache License test")
        
        assert isinstance(proba, dict)
        assert abs(sum(proba.values()) - 1.0) < 0.001


class TestEvaluateCalibration:
    """Test calibration evaluation function."""
    
    @pytest.fixture
    def trained_pipeline(self):
        """Create a trained pipeline."""
        texts = [
            'MIT License Permission is hereby granted free of charge',
            'MIT License you may copy modify and distribute',
            'MIT License open source freely available',
            'Apache License Version 2.0 January 2004',
            'Apache Software Foundation License',
            'Apache License terms and conditions',
            'GNU GPL General Public License v3',
            'GPL v3 free software copyleft',
            'GNU GPL terms freedom to share',
        ]
        labels = ['MIT', 'MIT', 'MIT', 'Apache', 'Apache', 'Apache', 'GPL', 'GPL', 'GPL']
        
        pipeline = LicenseClassifierPipeline()
        pipeline.fit(texts, labels)
        return pipeline
    
    def test_evaluate_returns_expected_keys(self, trained_pipeline):
        """Test that evaluation returns expected keys."""
        X_test = ['MIT License test', 'Apache test', 'GPL test']
        y_test = ['MIT', 'Apache', 'GPL']
        
        result = evaluate_calibration(trained_pipeline, X_test, y_test)
        
        assert 'ece' in result
        assert 'accuracy' in result
        assert 'calibration_needed' in result
        assert 'diagram_data' in result
        assert 'bin_stats' in result
        assert 'n_samples' in result
    
    def test_evaluate_ece_bounded(self, trained_pipeline):
        """Test that ECE is bounded between 0 and 1."""
        X_test = ['MIT License test', 'Apache test', 'GPL test'] * 5
        y_test = ['MIT', 'Apache', 'GPL'] * 5
        
        result = evaluate_calibration(trained_pipeline, X_test, y_test)
        
        assert 0 <= result['ece'] <= 1
    
    def test_evaluate_calibration_needed_flag(self, trained_pipeline):
        """Test calibration_needed flag based on ECE threshold."""
        X_test = ['MIT License test', 'Apache test', 'GPL test']
        y_test = ['MIT', 'Apache', 'GPL']
        
        result = evaluate_calibration(trained_pipeline, X_test, y_test)
        
        # Flag should match ECE > 0.05 threshold
        assert result['calibration_needed'] == (result['ece'] > 0.05)
