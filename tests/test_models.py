"""
Unit tests for RansomGuard AI models
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.ml.random_forest_model import RansomwareRandomForest, generate_synthetic_data
from src.ml.lstm_model import RansomwareLSTM, generate_synthetic_sequences
from src.ml.ensemble_detector import EnsembleDetector
from src.ml.feature_extraction import FeatureExtractor


class TestRandomForestModel:
    """Test Random Forest classifier"""
    
    def test_model_initialization(self):
        """Test model can be initialized"""
        model = RansomwareRandomForest(n_estimators=10, max_depth=5)
        assert model is not None
        assert model.model is not None
    
    def test_model_training(self):
        """Test model training"""
        X, y = generate_synthetic_data(n_samples=100, n_features=24)
        model = RansomwareRandomForest(n_estimators=10)
        metrics = model.train(X, y)
        
        assert 'train_accuracy' in metrics
        assert 'val_accuracy' in metrics
        assert metrics['train_accuracy'] > 0.5
        assert metrics['val_accuracy'] > 0.5
    
    def test_model_prediction(self):
        """Test model prediction"""
        X, y = generate_synthetic_data(n_samples=100, n_features=24)
        model = RansomwareRandomForest(n_estimators=10)
        model.train(X, y)
        
        predictions = model.predict(X[:10])
        assert len(predictions) == 10
        assert all(p in [0, 1] for p in predictions)
    
    def test_threat_score(self):
        """Test threat score calculation"""
        X, y = generate_synthetic_data(n_samples=100, n_features=24)
        model = RansomwareRandomForest(n_estimators=10)
        model.train(X, y)
        
        threat_score = model.get_threat_score(X[0])
        assert 0 <= threat_score <= 100
    
    def test_feature_importance(self):
        """Test feature importance extraction"""
        X, y = generate_synthetic_data(n_samples=100, n_features=24)
        model = RansomwareRandomForest(n_estimators=10)
        model.train(X, y)
        
        importances = model.get_feature_importance()
        assert len(importances) > 0


class TestLSTMModel:
    """Test LSTM neural network"""
    
    def test_model_initialization(self):
        """Test LSTM can be initialized"""
        model = RansomwareLSTM(sequence_length=50, n_features=10, lstm_units=32)
        assert model is not None
        assert model.model is not None
    
    def test_model_structure(self):
        """Test model has correct structure"""
        model = RansomwareLSTM(sequence_length=50, n_features=10)
        assert model.sequence_length == 50
        assert model.n_features == 10
    
    def test_model_prediction(self):
        """Test LSTM prediction"""
        X, y = generate_synthetic_sequences(n_samples=50, sequence_length=50, n_features=10)
        model = RansomwareLSTM(sequence_length=50, n_features=10, lstm_units=32)
        model.train(X, y, epochs=2, batch_size=16)
        
        predictions = model.predict(X[:5])
        assert len(predictions) == 5
        assert all(0 <= p <= 1 for p in predictions)
    
    def test_threat_score(self):
        """Test LSTM threat score"""
        X, y = generate_synthetic_sequences(n_samples=50, sequence_length=50, n_features=10)
        model = RansomwareLSTM(sequence_length=50, n_features=10, lstm_units=32)
        model.train(X, y, epochs=2, batch_size=16)
        
        threat_score = model.get_threat_score(X[0])
        assert 0 <= threat_score <= 100


class TestEnsembleDetector:
    """Test ensemble detection system"""
    
    def test_detector_initialization(self):
        """Test ensemble detector initialization"""
        detector = EnsembleDetector(rf_weight=0.4, lstm_weight=0.6)
        assert detector is not None
        assert abs(detector.rf_weight + detector.lstm_weight - 1.0) < 0.001
    
    def test_weight_normalization(self):
        """Test weights are normalized"""
        detector = EnsembleDetector(rf_weight=0.3, lstm_weight=0.5)
        assert abs(detector.rf_weight + detector.lstm_weight - 1.0) < 0.001
    
    def test_threat_level_assignment(self):
        """Test threat level assignment"""
        detector = EnsembleDetector()
        
        assert detector._get_threat_level(95) == "CRITICAL"
        assert detector._get_threat_level(80) == "HIGH"
        assert detector._get_threat_level(60) == "MEDIUM"
        assert detector._get_threat_level(30) == "LOW"
        assert detector._get_threat_level(10) == "MINIMAL"


class TestFeatureExtractor:
    """Test feature extraction"""
    
    def test_extractor_initialization(self):
        """Test feature extractor initialization"""
        extractor = FeatureExtractor()
        assert extractor is not None
        assert extractor.feature_count == 24
        assert len(extractor.FEATURE_NAMES) == 24
    
    def test_feature_extraction_from_events(self):
        """Test feature extraction from events"""
        extractor = FeatureExtractor()
        
        events = [
            {
                "type": "file_operation",
                "event_type": "created",
                "path": "/test/file.txt",
                "size": 1024,
                "timestamp": "2025-01-29T10:00:00"
            },
            {
                "type": "process",
                "pid": 1234,
                "cpu_percent": 50.0,
                "memory_mb": 100.0,
                "timestamp": "2025-01-29T10:00:01"
            }
        ]
        
        features = extractor.extract_from_events(events)
        assert features.shape == (24,)
        assert not np.isnan(features).any()
    
    def test_suspicious_extension_detection(self):
        """Test suspicious extension counting"""
        extractor = FeatureExtractor()
        
        events = [
            {
                "type": "file_operation",
                "event_type": "created",
                "path": "/test/file.encrypted",
                "extension": ".encrypted",
                "timestamp": "2025-01-29T10:00:00"
            }
        ]
        
        features = extractor.extract_from_events(events)
        # Check suspicious_extensions_count feature (index 6)
        assert features[6] > 0


def test_synthetic_data_generation():
    """Test synthetic data generation"""
    X, y = generate_synthetic_data(n_samples=100, n_features=24)
    
    assert X.shape == (100, 24)
    assert y.shape == (100,)
    assert len(np.unique(y)) == 2
    assert sum(y == 0) > 0
    assert sum(y == 1) > 0


def test_synthetic_sequence_generation():
    """Test synthetic sequence generation"""
    X, y = generate_synthetic_sequences(n_samples=50, sequence_length=100, n_features=10)
    
    assert X.shape == (50, 100, 10)
    assert y.shape == (50,)
    assert len(np.unique(y)) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
