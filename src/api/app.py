"""
Flask API for RansomGuard AI
Real-time ransomware detection REST API
"""

import os
import json
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.ml.ensemble_detector import EnsembleDetector
from src.ml.feature_extraction import FeatureExtractor

app = Flask(__name__)
CORS(app)

# Global detector instance
detector = None
feature_extractor = FeatureExtractor()

# Metrics storage
metrics = {
    'total_requests': 0,
    'ransomware_detected': 0,
    'benign_detected': 0,
    'avg_threat_score': 0.0,
    'start_time': datetime.now().isoformat()
}


def initialize_detector():
    """Initialize the ensemble detector with pre-trained models"""
    global detector
    try:
        detector = EnsembleDetector(rf_weight=0.4, lstm_weight=0.6)
        
        # Check if models exist
        rf_path = "models/trained/random_forest_model.pkl"
        lstm_path = "models/trained/lstm_model.h5"
        
        if os.path.exists(rf_path) and os.path.exists(lstm_path):
            detector.load_models(rf_path, lstm_path)
            print("✓ Models loaded successfully")
        else:
            print("⚠ Models not found. Train models first.")
            detector = None
    except Exception as e:
        print(f"✗ Error initializing detector: {e}")
        detector = None


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if detector is not None else 'unhealthy',
        'service': 'RansomGuard AI Detection API',
        'version': '0.1.0',
        'models_loaded': detector is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/detect', methods=['POST'])
def detect():
    """
    Main detection endpoint
    
    Expected JSON input:
    {
        "events": [...],  # List of system events
        "features": [...]  # Optional: pre-computed features
    }
    
    Returns detection result with threat score
    """
    global metrics
    
    if detector is None:
        return jsonify({
            'error': 'Detector not initialized',
            'message': 'Models not loaded. Please train models first.'
        }), 503
    
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Extract features from events or use provided features
        if 'features' in data and data['features']:
            features = np.array(data['features'])
        elif 'events' in data and data['events']:
            features = feature_extractor.extract_from_events(data['events'])
        else:
            return jsonify({
                'error': 'Invalid input',
                'message': 'Provide either "events" or "features"'
            }), 400
        
        # Get sequences if available
        sequences = None
        if 'sequences' in data and data['sequences']:
            sequences = np.array(data['sequences'])
        
        # Detect
        result = detector.predict(features, sequences)
        
        # Update metrics
        metrics['total_requests'] += 1
        if result['prediction'] == 1:
            metrics['ransomware_detected'] += 1
        else:
            metrics['benign_detected'] += 1
        
        # Update average threat score
        metrics['avg_threat_score'] = (
            (metrics['avg_threat_score'] * (metrics['total_requests'] - 1) + 
             result['threat_score']) / metrics['total_requests']
        )
        
        # Add metadata
        result['timestamp'] = datetime.now().isoformat()
        result['request_id'] = metrics['total_requests']
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({
            'error': 'Detection failed',
            'message': str(e)
        }), 500


@app.route('/alert', methods=['POST'])
def create_alert():
    """
    Create security alert for detected threats
    
    Expected JSON:
    {
        "threat_score": 95.5,
        "details": {...}
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'threat_score' not in data:
            return jsonify({'error': 'Invalid alert data'}), 400
        
        alert = {
            'alert_id': f"ALERT-{int(datetime.now().timestamp())}",
            'timestamp': datetime.now().isoformat(),
            'severity': 'HIGH' if data['threat_score'] > 75 else 'MEDIUM',
            'threat_score': data['threat_score'],
            'details': data.get('details', {}),
            'status': 'open'
        }
        
        # Save alert to file
        alert_dir = Path('logs/alerts')
        alert_dir.mkdir(parents=True, exist_ok=True)
        
        alert_file = alert_dir / f"{alert['alert_id']}.json"
        with open(alert_file, 'w') as f:
            json.dump(alert, f, indent=2)
        
        return jsonify(alert), 201
    
    except Exception as e:
        return jsonify({
            'error': 'Failed to create alert',
            'message': str(e)
        }), 500


@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Get API metrics and statistics"""
    return jsonify({
        'metrics': metrics,
        'uptime_hours': (
            datetime.now() - datetime.fromisoformat(metrics['start_time'])
        ).total_seconds() / 3600,
        'detection_rate': {
            'ransomware_percentage': (
                metrics['ransomware_detected'] / max(metrics['total_requests'], 1) * 100
            ),
            'benign_percentage': (
                metrics['benign_detected'] / max(metrics['total_requests'], 1) * 100
            )
        }
    })


@app.route('/feature-importance', methods=['GET'])
def get_feature_importance():
    """Get feature importance from models"""
    if detector is None:
        return jsonify({'error': 'Detector not initialized'}), 503
    
    try:
        importance = detector.get_feature_importance()
        return jsonify({
            'feature_importance': importance,
            'top_10': dict(list(importance.items())[:10])
        })
    except Exception as e:
        return jsonify({
            'error': 'Failed to get feature importance',
            'message': str(e)
        }), 500


@app.route('/batch-detect', methods=['POST'])
def batch_detect():
    """
    Batch detection endpoint
    
    Expected JSON:
    {
        "samples": [
            {"features": [...], "sequences": [...]},
            ...
        ]
    }
    """
    if detector is None:
        return jsonify({'error': 'Detector not initialized'}), 503
    
    try:
        data = request.get_json()
        
        if not data or 'samples' not in data:
            return jsonify({'error': 'Invalid batch data'}), 400
        
        results = []
        for sample in data['samples']:
            features = np.array(sample['features'])
            sequences = np.array(sample['sequences']) if 'sequences' in sample else None
            result = detector.predict(features, sequences)
            results.append(result)
        
        return jsonify({
            'results': results,
            'count': len(results),
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({
            'error': 'Batch detection failed',
            'message': str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


def main():
    """Main entry point"""
    print("=" * 60)
    print("RansomGuard AI - Detection API")
    print("=" * 60)
    
    # Initialize detector
    initialize_detector()
    
    # Get configuration
    host = os.getenv('API_HOST', '0.0.0.0')
    port = int(os.getenv('API_PORT', 5000))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    
    print(f"\nStarting API server on {host}:{port}")
    print(f"Debug mode: {debug}")
    print("\nAvailable endpoints:")
    print("  GET  /health              - Health check")
    print("  POST /detect              - Single detection")
    print("  POST /batch-detect        - Batch detection")
    print("  POST /alert               - Create alert")
    print("  GET  /metrics             - Get metrics")
    print("  GET  /feature-importance  - Get feature importance")
    print("\n" + "=" * 60)
    
    # Run server
    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    main()
