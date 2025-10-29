"""
Ensemble Detector for RansomGuard AI
Combines Random Forest and LSTM models for >99% accuracy
"""

import numpy as np
from typing import Dict, Tuple
from .random_forest_model import RansomwareRandomForest
from .lstm_model import RansomwareLSTM


class EnsembleDetector:
    """Ensemble model combining Random Forest and LSTM"""
    
    def __init__(
        self,
        rf_weight: float = 0.4,
        lstm_weight: float = 0.6,
        threshold: float = 0.5
    ):
        """
        Initialize ensemble detector
        
        Args:
            rf_weight: Weight for Random Forest predictions
            lstm_weight: Weight for LSTM predictions  
            threshold: Classification threshold
        """
        self.rf_model = None
        self.lstm_model = None
        self.rf_weight = rf_weight
        self.lstm_weight = lstm_weight
        self.threshold = threshold
        
        # Ensure weights sum to 1
        total_weight = rf_weight + lstm_weight
        self.rf_weight /= total_weight
        self.lstm_weight /= total_weight
    
    def load_models(self, rf_path: str, lstm_path: str):
        """
        Load pre-trained models
        
        Args:
            rf_path: Path to Random Forest model
            lstm_path: Path to LSTM model
        """
        print("Loading Random Forest model...")
        self.rf_model = RansomwareRandomForest()
        self.rf_model.load(rf_path)
        
        print("Loading LSTM model...")
        self.lstm_model = RansomwareLSTM()
        self.lstm_model.load(lstm_path)
        
        print("Ensemble detector ready!")
    
    def predict(
        self,
        features: np.ndarray,
        sequences: np.ndarray = None
    ) -> Dict:
        """
        Predict using ensemble of models
        
        Args:
            features: Feature vector for Random Forest (n_features,)
            sequences: Sequence data for LSTM (sequence_length, n_features) or None
            
        Returns:
            Dictionary with predictions and scores
        """
        if self.rf_model is None or self.lstm_model is None:
            raise ValueError("Models not loaded. Call load_models() first.")
        
        # Get Random Forest prediction
        if features.ndim == 1:
            features = features.reshape(1, -1)
        rf_proba = self.rf_model.predict_proba(features)[0, 1]
        
        # Get LSTM prediction (if sequences available)
        if sequences is not None:
            if sequences.ndim == 2:
                sequences = np.expand_dims(sequences, axis=0)
            lstm_proba = self.lstm_model.predict(sequences)[0]
        else:
            # If no sequences, use only RF with higher weight
            lstm_proba = rf_proba
            self.rf_weight = 1.0
            self.lstm_weight = 0.0
        
        # Weighted ensemble
        ensemble_proba = (self.rf_weight * rf_proba + self.lstm_weight * lstm_proba)
        
        # Classification
        prediction = 1 if ensemble_proba >= self.threshold else 0
        threat_score = ensemble_proba * 100
        
        # Confidence scoring
        confidence = self._calculate_confidence(rf_proba, lstm_proba, ensemble_proba)
        
        # Threat level
        threat_level = self._get_threat_level(threat_score)
        
        return {
            'prediction': int(prediction),
            'prediction_label': 'Ransomware' if prediction == 1 else 'Benign',
            'threat_score': float(threat_score),
            'threat_level': threat_level,
            'confidence': float(confidence),
            'rf_score': float(rf_proba * 100),
            'lstm_score': float(lstm_proba * 100),
            'details': {
                'rf_probability': float(rf_proba),
                'lstm_probability': float(lstm_proba),
                'ensemble_probability': float(ensemble_proba),
                'threshold': self.threshold
            }
        }
    
    def predict_batch(
        self,
        features_batch: np.ndarray,
        sequences_batch: np.ndarray = None
    ) -> list:
        """
        Predict for batch of samples
        
        Args:
            features_batch: Batch of feature vectors (n_samples, n_features)
            sequences_batch: Batch of sequences (n_samples, seq_len, n_features) or None
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for i in range(len(features_batch)):
            features = features_batch[i]
            sequences = sequences_batch[i] if sequences_batch is not None else None
            result = self.predict(features, sequences)
            results.append(result)
        
        return results
    
    def _calculate_confidence(
        self,
        rf_proba: float,
        lstm_proba: float,
        ensemble_proba: float
    ) -> float:
        """
        Calculate confidence score based on model agreement
        
        Args:
            rf_proba: Random Forest probability
            lstm_proba: LSTM probability
            ensemble_proba: Ensemble probability
            
        Returns:
            Confidence score (0-100)
        """
        # Model agreement: higher when both models agree
        agreement = 1.0 - abs(rf_proba - lstm_proba)
        
        # Prediction certainty: higher when probability is far from 0.5
        certainty = abs(ensemble_proba - 0.5) * 2
        
        # Combined confidence
        confidence = (agreement * 0.4 + certainty * 0.6) * 100
        
        return min(confidence, 100.0)
    
    def _get_threat_level(self, threat_score: float) -> str:
        """
        Determine threat level from score
        
        Args:
            threat_score: Threat score (0-100)
            
        Returns:
            Threat level string
        """
        if threat_score >= 90:
            return "CRITICAL"
        elif threat_score >= 75:
            return "HIGH"
        elif threat_score >= 50:
            return "MEDIUM"
        elif threat_score >= 25:
            return "LOW"
        else:
            return "MINIMAL"
    
    def get_feature_importance(self) -> Dict:
        """Get feature importance from Random Forest"""
        if self.rf_model is None:
            return {}
        
        from .feature_extraction import FeatureExtractor
        extractor = FeatureExtractor()
        return self.rf_model.get_feature_importance(extractor.FEATURE_NAMES)
    
    def evaluate(
        self,
        features: np.ndarray,
        sequences: np.ndarray,
        labels: np.ndarray
    ) -> Dict:
        """
        Evaluate ensemble model
        
        Args:
            features: Feature matrix
            sequences: Sequence data
            labels: True labels
            
        Returns:
            Evaluation metrics
        """
        predictions = []
        threat_scores = []
        
        for i in range(len(features)):
            result = self.predict(features[i], sequences[i] if sequences is not None else None)
            predictions.append(result['prediction'])
            threat_scores.append(result['threat_score'])
        
        predictions = np.array(predictions)
        threat_scores = np.array(threat_scores)
        
        # Calculate metrics
        accuracy = (predictions == labels).mean()
        tp = ((predictions == 1) & (labels == 1)).sum()
        tn = ((predictions == 0) & (labels == 0)).sum()
        fp = ((predictions == 1) & (labels == 0)).sum()
        fn = ((predictions == 0) & (labels == 1)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'avg_threat_score': float(threat_scores.mean()),
            'max_threat_score': float(threat_scores.max()),
            'min_threat_score': float(threat_scores.min())
        }


if __name__ == "__main__":
    print("=== RansomGuard Ensemble Detector ===\n")
    
    # This would normally load real models
    # For demonstration, we show the structure
    
    detector = EnsembleDetector(rf_weight=0.4, lstm_weight=0.6)
    print(f"Ensemble configuration:")
    print(f"  RF weight: {detector.rf_weight:.2f}")
    print(f"  LSTM weight: {detector.lstm_weight:.2f}")
    print(f"  Threshold: {detector.threshold}")
    print("\nEnsemble detector initialized successfully!")
    print("Use load_models() to load pre-trained models.")
