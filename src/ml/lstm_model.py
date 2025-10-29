"""
LSTM Neural Network for RansomGuard AI
Detects ransomware based on temporal patterns and API call sequences
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict
from pathlib import Path


class RansomwareLSTM:
    """LSTM model for sequential ransomware detection"""
    
    def __init__(
        self,
        sequence_length: int = 100,
        n_features: int = 10,
        lstm_units: int = 128,
        dropout_rate: float = 0.3
    ):
        """
        Initialize LSTM model
        
        Args:
            sequence_length: Length of input sequences
            n_features: Number of features per timestep
            lstm_units: Number of LSTM units in each layer
            dropout_rate: Dropout rate for regularization
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.model = None
        self.history = None
        
        self._build_model()
    
    def _build_model(self):
        """Build LSTM architecture"""
        self.model = keras.Sequential([
            # Input layer
            layers.Input(shape=(self.sequence_length, self.n_features)),
            
            # First LSTM layer with return sequences
            layers.LSTM(
                self.lstm_units,
                return_sequences=True,
                kernel_regularizer=keras.regularizers.l2(0.01)
            ),
            layers.Dropout(self.dropout_rate),
            layers.BatchNormalization(),
            
            # Second LSTM layer
            layers.LSTM(
                self.lstm_units // 2,
                return_sequences=False,
                kernel_regularizer=keras.regularizers.l2(0.01)
            ),
            layers.Dropout(self.dropout_rate),
            layers.BatchNormalization(),
            
            # Dense layers
            layers.Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01)),
            layers.Dropout(self.dropout_rate),
            layers.Dense(32, activation='relu'),
            layers.Dropout(self.dropout_rate / 2),
            
            # Output layer
            layers.Dense(1, activation='sigmoid')
        ])
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc')
            ]
        )
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_split: float = 0.2,
        epochs: int = 50,
        batch_size: int = 32
    ) -> Dict:
        """
        Train the LSTM model
        
        Args:
            X: Sequence data (n_samples, sequence_length, n_features)
            y: Target labels (n_samples,)
            validation_split: Fraction of data for validation
            epochs: Maximum number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Dictionary with training history
        """
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )
        
        print(f"Training sequences: {len(X_train)}")
        print(f"Validation sequences: {len(X_val)}")
        print(f"Sequence shape: {X_train.shape}")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'models/checkpoints/lstm_best.h5',
                monitor='val_auc',
                save_best_only=True,
                mode='max',
                verbose=1
            )
        ]
        
        # Train model
        print("\nTraining LSTM model...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        train_metrics = self.model.evaluate(X_train, y_train, verbose=0)
        val_metrics = self.model.evaluate(X_val, y_val, verbose=0)
        
        print(f"\nFinal Training Metrics:")
        print(f"  Loss: {train_metrics[0]:.4f}")
        print(f"  Accuracy: {train_metrics[1]:.4f}")
        print(f"  Precision: {train_metrics[2]:.4f}")
        print(f"  Recall: {train_metrics[3]:.4f}")
        print(f"  AUC: {train_metrics[4]:.4f}")
        
        print(f"\nFinal Validation Metrics:")
        print(f"  Loss: {val_metrics[0]:.4f}")
        print(f"  Accuracy: {val_metrics[1]:.4f}")
        print(f"  Precision: {val_metrics[2]:.4f}")
        print(f"  Recall: {val_metrics[3]:.4f}")
        print(f"  AUC: {val_metrics[4]:.4f}")
        
        return {
            'history': self.history.history,
            'train_metrics': dict(zip(self.model.metrics_names, train_metrics)),
            'val_metrics': dict(zip(self.model.metrics_names, val_metrics))
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict ransomware probability
        
        Args:
            X: Sequence data (n_samples, sequence_length, n_features)
            
        Returns:
            Probability predictions (n_samples,)
        """
        predictions = self.model.predict(X, verbose=0)
        return predictions.flatten()
    
    def predict_binary(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary class
        
        Args:
            X: Sequence data
            threshold: Classification threshold
            
        Returns:
            Binary predictions (0: benign, 1: ransomware)
        """
        probabilities = self.predict(X)
        return (probabilities >= threshold).astype(int)
    
    def get_threat_score(self, X: np.ndarray) -> float:
        """
        Get threat score (0-100) for given sequence
        
        Args:
            X: Single sequence (sequence_length, n_features)
            
        Returns:
            Threat score between 0-100
        """
        if X.ndim == 2:
            X = np.expand_dims(X, axis=0)
        
        proba = self.predict(X)[0]
        return float(proba * 100)
    
    def save(self, filepath: str):
        """Save model to disk"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(filepath)
        print(f"LSTM model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model from disk"""
        self.model = keras.models.load_model(filepath)
        print(f"LSTM model loaded from {filepath}")
    
    def get_summary(self):
        """Print model summary"""
        return self.model.summary()


def generate_synthetic_sequences(
    n_samples: int = 1000,
    sequence_length: int = 100,
    n_features: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic sequence data for testing
    
    Args:
        n_samples: Number of sequences to generate
        sequence_length: Length of each sequence
        n_features: Number of features per timestep
        
    Returns:
        X, y arrays
    """
    np.random.seed(42)
    
    # Generate benign sequences (70%)
    n_benign = int(n_samples * 0.7)
    X_benign = np.random.randn(n_benign, sequence_length, n_features) * 0.5
    y_benign = np.zeros(n_benign)
    
    # Generate ransomware sequences (30%)
    n_ransomware = n_samples - n_benign
    X_ransomware = np.random.randn(n_ransomware, sequence_length, n_features)
    
    # Add distinctive patterns to ransomware sequences
    for i in range(n_ransomware):
        # Add burst pattern (sudden spike in activity)
        burst_start = np.random.randint(0, sequence_length - 20)
        X_ransomware[i, burst_start:burst_start+20, :] += 2.0
        
        # Add periodic pattern (encryption cycles)
        period = 10
        for j in range(0, sequence_length, period):
            X_ransomware[i, j:min(j+5, sequence_length), :] += 1.5
        
        # Add trend (escalating activity)
        trend = np.linspace(0, 2, sequence_length).reshape(-1, 1)
        X_ransomware[i] += trend
    
    y_ransomware = np.ones(n_ransomware)
    
    # Combine and shuffle
    X = np.vstack([X_benign, X_ransomware])
    y = np.concatenate([y_benign, y_ransomware])
    
    # Shuffle
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    return X, y


if __name__ == "__main__":
    # Test the model with synthetic data
    print("=== RansomGuard LSTM Model ===\n")
    
    # Generate synthetic sequences
    X, y = generate_synthetic_sequences(n_samples=1000, sequence_length=100, n_features=10)
    print(f"Generated {len(X)} sequences")
    print(f"Sequence shape: {X.shape}")
    print(f"Ransomware sequences: {sum(y)}")
    print(f"Benign sequences: {len(y) - sum(y)}\n")
    
    # Create and train model
    lstm_model = RansomwareLSTM(sequence_length=100, n_features=10, lstm_units=128)
    
    print("Model Architecture:")
    lstm_model.get_summary()
    print()
    
    # Train
    results = lstm_model.train(X, y, epochs=30, batch_size=32)
    
    # Test prediction
    test_sample = X[0]
    prediction = lstm_model.predict_binary(np.expand_dims(test_sample, 0))
    threat_score = lstm_model.get_threat_score(test_sample)
    
    print(f"\nTest Prediction:")
    print(f"  Predicted class: {'Ransomware' if prediction[0] == 1 else 'Benign'}")
    print(f"  Threat score: {threat_score:.2f}/100")
    print(f"  Actual class: {'Ransomware' if y[0] == 1 else 'Benign'}")
    
    # Save model
    lstm_model.save("models/trained/lstm_model.h5")
