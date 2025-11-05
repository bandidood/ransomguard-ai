# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

RansomGuard AI is an ML-based ransomware detection system that uses ensemble learning (Random Forest + LSTM) to identify zero-day ransomware through behavioral analysis. The system monitors file operations, API calls, registry modifications, and process behavior in real-time.

## Essential Commands

### Setup & Installation
```bash
# Create and activate virtual environment
python -m venv venv
venv\\Scripts\\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies and package
pip install -r requirements.txt
pip install -e .
```

### Model Training
```bash
# Train Random Forest model (generates synthetic data, ~30 sec)
python src/ml/random_forest_model.py

# Train LSTM model (generates synthetic sequences, ~5 min)
python src/ml/lstm_model.py

# Models are saved to: models/trained/
```

### Running the System
```bash
# Start the API server (requires trained models)
python src/api/app.py
# Default: http://localhost:5000

# Start monitoring agent (in separate terminal)
python src/agents/monitor.py

# Using Docker
docker-compose up --build  # Build and run both services
docker-compose logs -f     # View logs
docker-compose down        # Stop services
```

### Testing
```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_models.py

# Run single test
pytest tests/test_models.py::TestRandomForestModel::test_model_training
```

### Code Quality
```bash
# Format code
black src/

# Sort imports
isort src/

# Lint code
flake8 src/
```

## Architecture Overview

### Core Components

**Three-Layer Detection System:**
1. **System Monitoring** (`src/agents/`) - Captures file, process, registry, and network events
2. **Feature Extraction** (`src/ml/feature_extraction.py`) - Converts raw events into 24 behavioral features
3. **Ensemble Detection** (`src/ml/ensemble_detector.py`) - Combines Random Forest (0.4 weight) and LSTM (0.6 weight) predictions

### ML Pipeline

**Feature Extraction → Dual Model Prediction → Ensemble Scoring**

- **Random Forest**: Static behavioral analysis on 24 features (e.g., file creation rate, CPU usage, registry mods)
- **LSTM**: Temporal pattern analysis on sequential data (API call sequences, 100 timesteps)
- **Ensemble**: Weighted combination produces final threat score (0-100) and classification

### Key Design Patterns

**Model Loading Strategy:** Models are loaded once at API initialization and reused across requests (singleton pattern). Check `src/api/app.py:initialize_detector()`.

**Feature Vector Consistency:** All features must match `FeatureExtractor.FEATURE_NAMES` order (24 features). The extractor handles missing data by returning zeros for undefined events.

**Confidence Calculation:** Confidence score combines model agreement (40%) and prediction certainty (60%). High confidence requires both models to agree and predict far from decision boundary (0.5).

## Development Workflows

### Adding New Behavioral Features

1. Add feature name to `FeatureExtractor.FEATURE_NAMES` list
2. Implement extraction logic in `extract_from_events()` method
3. Update `feature_count` property (automatically derived from list length)
4. Retrain both models with new feature dimension
5. Update tests to verify new feature extraction

### Modifying Model Weights

Ensemble weights are configurable in two places:
- **API**: `src/api/app.py:initialize_detector()` - Set `rf_weight` and `lstm_weight`
- **Environment**: Use `.env` file with `RF_WEIGHT=0.4` and `LSTM_WEIGHT=0.6`

Weights are automatically normalized to sum to 1.0.

### Working with Synthetic Data

The system generates synthetic training data since real ransomware samples are dangerous:
- **RF data**: `random_forest_model.py:generate_synthetic_data()` - Creates feature vectors
- **LSTM data**: `lstm_model.py:generate_synthetic_sequences()` - Creates sequential patterns

For real-world deployment, replace synthetic data generation with actual event logs.

## Critical Files

- **`src/ml/ensemble_detector.py`** - Main detection logic, threat scoring, and confidence calculation
- **`src/ml/feature_extraction.py`** - Behavioral feature engineering (24 features + sequences)
- **`src/api/app.py`** - REST API with `/detect`, `/batch-detect`, `/metrics`, `/feature-importance` endpoints
- **`requirements.txt`** - TensorFlow 2.15, Scikit-learn 1.4, Flask 3.0 (Python 3.9+)

## API Usage Examples

### Single Detection
```bash
curl -X POST http://localhost:5000/detect \
  -H "Content-Type: application/json" \
  -d '{
    "events": [
      {
        "type": "file_operation",
        "event_type": "modified",
        "path": "/path/to/file.txt",
        "size": 1024,
        "timestamp": "2025-01-29T10:00:00"
      }
    ]
  }'
```

Response includes: `prediction`, `threat_score`, `threat_level`, `confidence`, `rf_score`, `lstm_score`

### Feature Importance Analysis
```bash
curl http://localhost:5000/feature-importance
```

Returns ranked feature importance from Random Forest model.

## Testing Strategy

**Test Structure:** `tests/test_models.py` contains unit tests for all ML components.

**Key Test Categories:**
- Model initialization and training
- Prediction accuracy and threat scoring
- Feature extraction from events
- Ensemble weight normalization
- Threat level classification

**Fast Testing:** Use small models (10 estimators, 32 LSTM units, 2 epochs) in tests to keep runtime under 30 seconds.

## Environment Configuration

Create `.env` file for customization:
```env
API_HOST=0.0.0.0
API_PORT=5000
DEBUG=false
RF_WEIGHT=0.4
LSTM_WEIGHT=0.6
DETECTION_THRESHOLD=0.5
WATCH_PATHS=/path/to/monitor
LOG_LEVEL=INFO
```

## Common Pitfalls

**Models Not Loaded:** If `/detect` returns 503, train models first with `python src/ml/random_forest_model.py` and `python src/ml/lstm_model.py`.

**Feature Dimension Mismatch:** Ensure input features have exactly 24 dimensions matching `FeatureExtractor.FEATURE_NAMES`.

**Windows Path Issues:** Use forward slashes in paths or raw strings (e.g., `r"C:\path\to\file"`) to avoid escape character issues.

**TensorFlow Warnings:** GPU-related warnings are normal if no GPU is available. Models run on CPU by default.

## Dependencies Notes

- **TensorFlow 2.15**: Requires Python 3.9-3.11, uses Keras 2.15 (legacy API)
- **Scikit-learn 1.4**: Random Forest, metrics, and preprocessing
- **Flask 3.0**: REST API with CORS support
- **Watchdog 3.0**: File system monitoring (used by monitor agent)
- **psutil**: System and process monitoring

## Performance Expectations

- **Detection latency**: <100ms per sample
- **Model accuracy**: RF ~96%, LSTM ~98%, Ensemble ~99%
- **False positive rate**: <1% with default threshold (0.5)
- **Training time**: RF ~30s, LSTM ~5min on CPU
