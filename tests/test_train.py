"""
Unit tests for training script.

Tests cover:
- Data loading
- Metrics computation
- Training workflow
- CLI arguments
- Artifact saving
"""
import json
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pandas as pd

from src.training.train import (
    load_data,
    compute_metrics,
    generate_classification_report,
    train_with_defaults,
    save_training_artifacts,
    parse_args,
    setup_logging,
)
from src.models.ml_pipeline import LicenseClassifierPipeline


class TestLoadData:
    """Test data loading functions."""
    
    @pytest.fixture
    def sample_csv_files(self):
        """Create sample CSV files for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = Path(tmpdir) / "train.csv"
            val_path = Path(tmpdir) / "val.csv"
            
            train_data = {
                'text': ['MIT License text 1', 'MIT License text 2', 
                         'Apache License text 1', 'Apache License text 2'],
                'spdx_id': ['MIT', 'MIT', 'Apache-2.0', 'Apache-2.0'],
            }
            val_data = {
                'text': ['MIT test', 'Apache test'],
                'spdx_id': ['MIT', 'Apache-2.0'],
            }
            
            pd.DataFrame(train_data).to_csv(train_path, index=False)
            pd.DataFrame(val_data).to_csv(val_path, index=False)
            
            yield train_path, val_path
    
    def test_load_data_returns_lists(self, sample_csv_files):
        """Test that load_data returns lists."""
        train_path, val_path = sample_csv_files
        X_train, y_train, X_val, y_val = load_data(train_path, val_path)
        
        assert isinstance(X_train, list)
        assert isinstance(y_train, list)
        assert isinstance(X_val, list)
        assert isinstance(y_val, list)
    
    def test_load_data_correct_lengths(self, sample_csv_files):
        """Test that data has correct lengths."""
        train_path, val_path = sample_csv_files
        X_train, y_train, X_val, y_val = load_data(train_path, val_path)
        
        assert len(X_train) == 4
        assert len(y_train) == 4
        assert len(X_val) == 2
        assert len(y_val) == 2
    
    def test_load_data_content(self, sample_csv_files):
        """Test that data content is correct."""
        train_path, val_path = sample_csv_files
        X_train, y_train, X_val, y_val = load_data(train_path, val_path)
        
        assert 'MIT License text 1' in X_train
        assert 'MIT' in y_train
        assert 'Apache-2.0' in y_val


class TestComputeMetrics:
    """Test metrics computation."""
    
    def test_compute_metrics_perfect(self):
        """Test metrics with perfect predictions."""
        y_true = ['A', 'A', 'B', 'B']
        y_pred = ['A', 'A', 'B', 'B']
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 1.0
        assert metrics['f1_macro'] == 1.0
        assert metrics['f1_weighted'] == 1.0
    
    def test_compute_metrics_partial(self):
        """Test metrics with partial correctness."""
        y_true = ['A', 'A', 'B', 'B']
        y_pred = ['A', 'B', 'B', 'B']  # 75% accuracy
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 0.75
        assert 'f1_macro' in metrics
        assert 'f1_per_class' in metrics
    
    def test_compute_metrics_per_class(self):
        """Test per-class F1 scores."""
        y_true = ['A', 'A', 'B', 'B', 'C', 'C']
        y_pred = ['A', 'A', 'B', 'B', 'C', 'C']
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert 'A' in metrics['f1_per_class']
        assert 'B' in metrics['f1_per_class']
        assert 'C' in metrics['f1_per_class']
        assert all(v == 1.0 for v in metrics['f1_per_class'].values())


class TestGenerateClassificationReport:
    """Test classification report generation."""
    
    def test_generate_report_structure(self):
        """Test that report has correct structure."""
        y_true = ['A', 'A', 'B', 'B']
        y_pred = ['A', 'A', 'B', 'B']
        
        report = generate_classification_report(y_true, y_pred)
        
        assert isinstance(report, dict)
        assert 'A' in report
        assert 'B' in report
        assert 'accuracy' in report
        assert 'macro avg' in report
    
    def test_generate_report_metrics(self):
        """Test that report contains expected metrics."""
        y_true = ['A', 'A', 'B', 'B']
        y_pred = ['A', 'A', 'B', 'B']
        
        report = generate_classification_report(y_true, y_pred)
        
        assert 'precision' in report['A']
        assert 'recall' in report['A']
        assert 'f1-score' in report['A']
        assert 'support' in report['A']


class TestTrainWithDefaults:
    """Test training with default hyperparameters."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        X_train = [
            'MIT License Permission is hereby granted',
            'MIT License freely available',
            'MIT open source permission',
            'Apache License Version 2.0',
            'Apache Software License',
            'Apache License terms',
            'GPL General Public License',
            'GPL v3 copyleft',
            'GNU GPL terms',
        ]
        y_train = ['MIT', 'MIT', 'MIT', 'Apache-2.0', 'Apache-2.0', 
                   'Apache-2.0', 'GPL-3.0', 'GPL-3.0', 'GPL-3.0']
        
        X_val = ['MIT License test', 'Apache test', 'GPL test']
        y_val = ['MIT', 'Apache-2.0', 'GPL-3.0']
        
        return X_train, y_train, X_val, y_val
    
    def test_train_returns_pipeline_and_metrics(self, sample_data):
        """Test that training returns pipeline and metrics."""
        X_train, y_train, X_val, y_val = sample_data
        
        pipeline, metrics = train_with_defaults(
            X_train, y_train, X_val, y_val
        )
        
        assert isinstance(pipeline, LicenseClassifierPipeline)
        assert isinstance(metrics, dict)
        assert 'accuracy' in metrics
        assert 'f1_macro' in metrics
    
    def test_trained_pipeline_can_predict(self, sample_data):
        """Test that trained pipeline can make predictions."""
        X_train, y_train, X_val, y_val = sample_data
        
        pipeline, _ = train_with_defaults(
            X_train, y_train, X_val, y_val
        )
        
        result = pipeline.predict("MIT License")
        assert result.spdx_id in ['MIT', 'Apache-2.0', 'GPL-3.0']


class TestSaveTrainingArtifacts:
    """Test artifact saving."""
    
    @pytest.fixture
    def trained_pipeline(self):
        """Create a trained pipeline."""
        texts = ['MIT ' * 20] * 3 + ['Apache ' * 20] * 3
        labels = ['MIT'] * 3 + ['Apache'] * 3
        
        pipeline = LicenseClassifierPipeline()
        pipeline.fit(texts, labels)
        return pipeline
    
    def test_save_creates_files(self, trained_pipeline):
        """Test that save creates expected files."""
        metrics = {'accuracy': 0.9, 'f1_macro': 0.85}
        
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "model"
            reports_dir = Path(tmpdir) / "reports"
            
            save_training_artifacts(
                trained_pipeline,
                metrics,
                model_dir=model_dir,
                reports_dir=reports_dir,
            )
            
            # Check model files
            assert (model_dir / "pipeline.joblib").exists()
            assert (model_dir / "classes.json").exists()
            assert (model_dir / "config.json").exists()
            assert (model_dir / "metrics.json").exists()
    
    def test_save_metrics_content(self, trained_pipeline):
        """Test that saved metrics are correct."""
        metrics = {'accuracy': 0.9, 'f1_macro': 0.85}
        
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "model"
            reports_dir = Path(tmpdir) / "reports"
            
            save_training_artifacts(
                trained_pipeline,
                metrics,
                model_dir=model_dir,
                reports_dir=reports_dir,
            )
            
            with open(model_dir / "metrics.json") as f:
                saved_metrics = json.load(f)
            
            assert saved_metrics['accuracy'] == 0.9
            assert saved_metrics['f1_macro'] == 0.85


class TestParseArgs:
    """Test CLI argument parsing."""
    
    def test_parse_default_args(self):
        """Test parsing with no arguments."""
        with patch('sys.argv', ['train.py']):
            args = parse_args()
            
            assert args.train is not None
            assert args.val is not None
            assert args.skip_hyperopt is False
    
    def test_parse_skip_hyperopt(self):
        """Test --skip-hyperopt flag."""
        with patch('sys.argv', ['train.py', '--skip-hyperopt']):
            args = parse_args()
            assert args.skip_hyperopt is True
    
    def test_parse_n_iter(self):
        """Test --n-iter argument."""
        with patch('sys.argv', ['train.py', '--n-iter', '10']):
            args = parse_args()
            assert args.n_iter == 10
    
    def test_parse_cv_folds(self):
        """Test --cv-folds argument."""
        with patch('sys.argv', ['train.py', '--cv-folds', '3']):
            args = parse_args()
            assert args.cv_folds == 3


class TestSetupLogging:
    """Test logging setup."""
    
    def test_setup_logging_returns_logger(self):
        """Test that setup_logging returns a logger."""
        logger = setup_logging()
        assert logger is not None
        assert logger.name == 'spdx_trainer'
    
    def test_setup_logging_creates_file(self):
        """Test that log file is created."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "test.log"
            logger = setup_logging(log_file)
            
            logger.info("Test message")
            
            assert log_file.exists()
            
            # Close handlers to release file on Windows
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)


class TestIntegration:
    """Integration tests for full training workflow."""
    
    @pytest.fixture
    def sample_csv_files(self):
        """Create sample CSV files for full training test."""
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = Path(tmpdir) / "train.csv"
            val_path = Path(tmpdir) / "val.csv"
            model_dir = Path(tmpdir) / "model"
            reports_dir = Path(tmpdir) / "reports"
            
            # Create training data with enough samples
            train_data = {
                'text': [
                    'MIT License Permission is hereby granted free of charge',
                    'MIT License you may copy modify and distribute',
                    'MIT License open source freely available',
                    'Apache License Version 2.0 January 2004',
                    'Apache Software Foundation License',
                    'Apache License terms and conditions',
                    'GNU General Public License version 3',
                    'GPL v3 free software copyleft',
                    'GNU GPL terms freedom to share',
                ],
                'spdx_id': ['MIT', 'MIT', 'MIT', 
                            'Apache-2.0', 'Apache-2.0', 'Apache-2.0',
                            'GPL-3.0', 'GPL-3.0', 'GPL-3.0'],
            }
            val_data = {
                'text': ['MIT test license', 'Apache test license', 'GPL test license'],
                'spdx_id': ['MIT', 'Apache-2.0', 'GPL-3.0'],
            }
            
            pd.DataFrame(train_data).to_csv(train_path, index=False)
            pd.DataFrame(val_data).to_csv(val_path, index=False)
            
            yield {
                'train_path': train_path,
                'val_path': val_path,
                'model_dir': model_dir,
                'reports_dir': reports_dir,
            }
    
    def test_full_training_workflow(self, sample_csv_files):
        """Test complete training workflow."""
        paths = sample_csv_files
        
        # Load data
        X_train, y_train, X_val, y_val = load_data(
            paths['train_path'], paths['val_path']
        )
        
        # Train
        pipeline, metrics = train_with_defaults(
            X_train, y_train, X_val, y_val
        )
        
        # Save
        save_training_artifacts(
            pipeline, metrics,
            model_dir=paths['model_dir'],
            reports_dir=paths['reports_dir'],
        )
        
        # Verify
        assert (paths['model_dir'] / "pipeline.joblib").exists()
        assert 'accuracy' in metrics
        
        # Load and predict
        loaded = LicenseClassifierPipeline.load(paths['model_dir'])
        result = loaded.predict("MIT License")
        assert result.spdx_id in ['MIT', 'Apache-2.0', 'GPL-3.0']
