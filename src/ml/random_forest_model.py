"""
Random Forest Classifier for RansomGuard AI
Detects ransomware based on behavioral features
"""

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from typing import Tuple, Dict
from pathlib import Path


class RansomwareRandomForest:
    """Random Forest model for ransomware detection"""
    
    def __init__(self, n_estimators: int = 200, max_depth: int = 20, random_state: int = 42):
        """
        Initialize Random Forest classifier
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            random_state: Random seed for reproducibility
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=random_state,
            n_jobs=-1,
            class_weight='balanced'  # Handle imbalanced data
        )
        self.feature_importances_ = None
        self.threshold = 0.5
    
    def train(self, X: np.ndarray, y: np.ndarray, validation_split: float = 0.2) -> Dict:
        """
        Train the Random Forest model
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (n_samples,) - 0: benign, 1: ransomware
            validation_split: Fraction of data for validation
            
        Returns:
            Dictionary with training metrics
        """
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Ransomware samples in training: {sum(y_train)}")
        print(f"Benign samples in training: {len(y_train) - sum(y_train)}")
        
        # Train model
        print("\nTraining Random Forest...")
        self.model.fit(X_train, y_train)
        
        # Get feature importances
        self.feature_importances_ = self.model.feature_importances_
        
        # Evaluate
        train_score = self.model.score(X_train, y_train)
        val_score = self.model.score(X_val, y_val)
        
        # Predictions
        y_pred = self.model.predict(X_val)
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        metrics = {
            'train_accuracy': train_score,
            'val_accuracy': val_score,
            'roc_auc': roc_auc_score(y_val, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_val, y_pred).tolist(),
            'classification_report': classification_report(y_val, y_pred, output_dict=True)
        }
        
        print(f"\nTraining Accuracy: {train_score:.4f}")
        print(f"Validation Accuracy: {val_score:.4f}")
        print(f"ROC-AUC Score: {metrics['roc_auc']:.4f}")
        print("\nConfusion Matrix:")
        print(metrics['confusion_matrix'])
        print("\nClassification Report:")
        print(classification_report(y_val, y_pred))
        
        return metrics
    
    def tune_hyperparameters(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Tune hyperparameters using GridSearchCV
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Best parameters and scores
        """
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
        
        print("Performing hyperparameter tuning...")
        grid_search = GridSearchCV(
            RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced'),
            param_grid,
            cv=5,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=2
        )
        
        grid_search.fit(X, y)
        
        print(f"\nBest parameters: {grid_search.best_params_}")
        print(f"Best ROC-AUC score: {grid_search.best_score_:.4f}")
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        self.feature_importances_ = self.model.feature_importances_
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict ransomware vs benign
        
        Args:
            X: Feature matrix
            
        Returns:
            Binary predictions (0: benign, 1: ransomware)
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of ransomware
        
        Args:
            X: Feature matrix
            
        Returns:
            Probability scores for each class
        """
        return self.model.predict_proba(X)
    
    def get_threat_score(self, X: np.ndarray) -> float:
        """
        Get threat score (0-100) for given features
        
        Args:
            X: Feature vector (single sample)
            
        Returns:
            Threat score between 0-100
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        proba = self.predict_proba(X)[0, 1]  # Probability of ransomware
        return float(proba * 100)
    
    def get_feature_importance(self, feature_names: list = None) -> Dict:
        """
        Get feature importances
        
        Args:
            feature_names: List of feature names
            
        Returns:
            Dictionary mapping feature names to importances
        """
        if self.feature_importances_ is None:
            return {}
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(self.feature_importances_))]
        
        importances = dict(zip(feature_names, self.feature_importances_))
        # Sort by importance
        importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))
        
        return importances
    
    def save(self, filepath: str):
        """Save model to disk"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model': self.model,
            'feature_importances': self.feature_importances_,
            'threshold': self.threshold
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model from disk"""
        data = joblib.load(filepath)
        self.model = data['model']
        self.feature_importances_ = data['feature_importances']
        self.threshold = data.get('threshold', 0.5)
        print(f"Model loaded from {filepath}")


def generate_synthetic_data(n_samples: int = 1000, n_features: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic training data for testing
    
    Args:
        n_samples: Number of samples to generate
        n_features: Number of features
        
    Returns:
        X, y arrays
    """
    np.random.seed(42)
    
    # Generate benign samples (70%)
    n_benign = int(n_samples * 0.7)
    X_benign = np.random.randn(n_benign, n_features) * 0.5
    y_benign = np.zeros(n_benign)
    
    # Generate ransomware samples (30%)
    n_ransomware = n_samples - n_benign
    X_ransomware = np.random.randn(n_ransomware, n_features)
    
    # Make ransomware samples more distinctive
    # High file deletion/modification rates
    X_ransomware[:, 1:3] += 3.0  # file_deletion_rate, file_modification_rate
    # Suspicious extensions
    X_ransomware[:, 6] += 5.0  # suspicious_extensions_count
    # High CPU usage
    X_ransomware[:, 8:10] += 2.0  # avg_cpu_usage, max_cpu_usage
    # Registry modifications
    X_ransomware[:, 13:15] += 4.0  # registry_modifications, suspicious_registry_mods
    # Burst activity
    X_ransomware[:, 20] += 3.0  # burst_activity_score
    
    y_ransomware = np.ones(n_ransomware)
    
    # Combine and shuffle
    X = np.vstack([X_benign, X_ransomware])
    y = np.concatenate([y_benign, y_ransomware])
    
    # Shuffle
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    # Ensure non-negative values for rate features
    X = np.abs(X)
    
    return X, y


if __name__ == "__main__":
    # Test the model with synthetic data
    print("=== RansomGuard Random Forest Model ===\n")
    
    # Generate synthetic data
    X, y = generate_synthetic_data(n_samples=2000, n_features=24)
    print(f"Generated {len(X)} samples with {X.shape[1]} features")
    print(f"Ransomware samples: {sum(y)}")
    print(f"Benign samples: {len(y) - sum(y)}\n")
    
    # Create and train model
    rf_model = RansomwareRandomForest(n_estimators=200, max_depth=20)
    metrics = rf_model.train(X, y)
    
    # Test prediction
    test_sample = X[0].reshape(1, -1)
    prediction = rf_model.predict(test_sample)
    threat_score = rf_model.get_threat_score(test_sample)
    
    print(f"\nTest Prediction:")
    print(f"  Predicted class: {'Ransomware' if prediction[0] == 1 else 'Benign'}")
    print(f"  Threat score: {threat_score:.2f}/100")
    
    # Feature importance
    feature_names = [
        "file_creation_rate", "file_deletion_rate", "file_modification_rate",
        "file_rename_rate", "avg_file_size", "file_entropy_change",
        "suspicious_extensions_count", "avg_cpu_usage", "max_cpu_usage",
        "avg_memory_mb", "max_memory_mb", "unique_processes",
        "process_creation_rate", "registry_modifications",
        "suspicious_registry_mods", "network_connections",
        "unique_remote_ips", "outbound_traffic_rate", "event_rate",
        "burst_activity_score", "time_variance", "api_call_diversity",
        "critical_api_calls", "api_call_rate"
    ]
    
    print("\nTop 10 Most Important Features:")
    importances = rf_model.get_feature_importance(feature_names)
    for i, (feature, importance) in enumerate(list(importances.items())[:10], 1):
        print(f"  {i}. {feature}: {importance:.4f}")
    
    # Save model
    rf_model.save("models/trained/random_forest_model.pkl")
