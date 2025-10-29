"""
Feature Extraction Module for RansomGuard AI
Extracts behavioral features from system events for ML models
"""

import json
import numpy as np
import pandas as pd
from typing import List, Dict, Any
from pathlib import Path
from collections import Counter


class FeatureExtractor:
    """Extract ML features from system event logs"""
    
    # Define feature names for consistency
    FEATURE_NAMES = [
        # File operation features
        "file_creation_rate",
        "file_deletion_rate",
        "file_modification_rate",
        "file_rename_rate",
        "avg_file_size",
        "file_entropy_change",
        "suspicious_extensions_count",
        
        # Process features
        "avg_cpu_usage",
        "max_cpu_usage",
        "avg_memory_mb",
        "max_memory_mb",
        "unique_processes",
        "process_creation_rate",
        
        # Registry features
        "registry_modifications",
        "suspicious_registry_mods",
        
        # Network features
        "network_connections",
        "unique_remote_ips",
        "outbound_traffic_rate",
        
        # Temporal features
        "event_rate",
        "burst_activity_score",
        "time_variance",
        
        # API call sequence features
        "api_call_diversity",
        "critical_api_calls",
        "api_call_rate",
    ]
    
    SUSPICIOUS_EXTENSIONS = [
        ".encrypted", ".locked", ".crypto", ".crypt", ".crypted",
        ".enc", ".locky", ".zepto", ".cerber", ".vault"
    ]
    
    CRITICAL_REGISTRY_KEYS = [
        "Run", "RunOnce", "Services", "Startup"
    ]
    
    def __init__(self):
        self.feature_count = len(self.FEATURE_NAMES)
    
    def extract_from_events(self, events: List[Dict]) -> np.ndarray:
        """
        Extract feature vector from list of events
        
        Args:
            events: List of event dictionaries
            
        Returns:
            numpy array of features
        """
        if not events:
            return np.zeros(self.feature_count)
        
        df = pd.DataFrame(events)
        features = {}
        
        # Time window for rate calculations (seconds)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            time_window = (df["timestamp"].max() - df["timestamp"].min()).total_seconds()
            time_window = max(time_window, 1)  # Avoid division by zero
        else:
            time_window = 60
        
        # File operation features
        file_events = df[df["type"] == "file_operation"] if "type" in df.columns else pd.DataFrame()
        
        features["file_creation_rate"] = self._calculate_rate(
            file_events, "event_type", "created", time_window
        )
        features["file_deletion_rate"] = self._calculate_rate(
            file_events, "event_type", "deleted", time_window
        )
        features["file_modification_rate"] = self._calculate_rate(
            file_events, "event_type", "modified", time_window
        )
        features["file_rename_rate"] = self._calculate_rate(
            file_events, "event_type", "moved", time_window
        )
        
        features["avg_file_size"] = file_events["size"].mean() if "size" in file_events.columns else 0
        features["file_entropy_change"] = self._calculate_entropy_change(file_events)
        features["suspicious_extensions_count"] = self._count_suspicious_extensions(file_events)
        
        # Process features
        process_events = df[df["type"] == "process"] if "type" in df.columns else pd.DataFrame()
        
        features["avg_cpu_usage"] = process_events["cpu_percent"].mean() if "cpu_percent" in process_events.columns else 0
        features["max_cpu_usage"] = process_events["cpu_percent"].max() if "cpu_percent" in process_events.columns else 0
        features["avg_memory_mb"] = process_events["memory_mb"].mean() if "memory_mb" in process_events.columns else 0
        features["max_memory_mb"] = process_events["memory_mb"].max() if "memory_mb" in process_events.columns else 0
        features["unique_processes"] = process_events["pid"].nunique() if "pid" in process_events.columns else 0
        features["process_creation_rate"] = len(process_events) / time_window
        
        # Registry features
        registry_events = df[df["type"] == "registry"] if "type" in df.columns else pd.DataFrame()
        
        features["registry_modifications"] = len(registry_events)
        features["suspicious_registry_mods"] = self._count_suspicious_registry(registry_events)
        
        # Network features
        network_events = df[df["type"] == "network"] if "type" in df.columns else pd.DataFrame()
        
        features["network_connections"] = len(network_events)
        features["unique_remote_ips"] = network_events["remote_addr"].nunique() if "remote_addr" in network_events.columns else 0
        features["outbound_traffic_rate"] = len(network_events) / time_window
        
        # Temporal features
        features["event_rate"] = len(df) / time_window
        features["burst_activity_score"] = self._calculate_burst_score(df)
        features["time_variance"] = self._calculate_time_variance(df)
        
        # API call features (if available)
        features["api_call_diversity"] = self._calculate_api_diversity(df)
        features["critical_api_calls"] = self._count_critical_api_calls(df)
        features["api_call_rate"] = self._calculate_rate(df, "type", "api_call", time_window)
        
        # Convert to numpy array in correct order
        feature_vector = np.array([features.get(name, 0) for name in self.FEATURE_NAMES])
        
        # Replace NaN with 0
        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)
        
        return feature_vector
    
    def _calculate_rate(self, df: pd.DataFrame, column: str, value: Any, time_window: float) -> float:
        """Calculate event rate per second"""
        if df.empty or column not in df.columns:
            return 0.0
        count = (df[column] == value).sum()
        return count / time_window
    
    def _calculate_entropy_change(self, file_events: pd.DataFrame) -> float:
        """Estimate file entropy change (simplified)"""
        if file_events.empty or "size" not in file_events.columns:
            return 0.0
        
        # High variance in file sizes can indicate encryption
        size_variance = file_events["size"].var()
        return min(size_variance / 1e6, 100)  # Normalize
    
    def _count_suspicious_extensions(self, file_events: pd.DataFrame) -> int:
        """Count files with suspicious extensions"""
        if file_events.empty or "extension" not in file_events.columns:
            return 0
        
        return file_events["extension"].isin(self.SUSPICIOUS_EXTENSIONS).sum()
    
    def _count_suspicious_registry(self, registry_events: pd.DataFrame) -> int:
        """Count suspicious registry modifications"""
        if registry_events.empty or "key_path" not in registry_events.columns:
            return 0
        
        count = 0
        for key_path in registry_events["key_path"]:
            if any(critical in str(key_path) for critical in self.CRITICAL_REGISTRY_KEYS):
                count += 1
        return count
    
    def _calculate_burst_score(self, df: pd.DataFrame) -> float:
        """Calculate burst activity score"""
        if df.empty or "timestamp" not in df.columns:
            return 0.0
        
        # Count events in 1-second windows
        df_sorted = df.sort_values("timestamp")
        df_sorted["second"] = df_sorted["timestamp"].dt.floor("s")
        events_per_second = df_sorted.groupby("second").size()
        
        # High burst score if many events in short time
        return events_per_second.max() if not events_per_second.empty else 0.0
    
    def _calculate_time_variance(self, df: pd.DataFrame) -> float:
        """Calculate variance in event timing"""
        if df.empty or "timestamp" not in df.columns or len(df) < 2:
            return 0.0
        
        df_sorted = df.sort_values("timestamp")
        time_diffs = df_sorted["timestamp"].diff().dt.total_seconds().dropna()
        return time_diffs.var() if not time_diffs.empty else 0.0
    
    def _calculate_api_diversity(self, df: pd.DataFrame) -> float:
        """Calculate diversity of API calls"""
        api_calls = df[df["type"] == "api_call"] if "type" in df.columns else pd.DataFrame()
        
        if api_calls.empty or "name" not in api_calls.columns:
            return 0.0
        
        unique_apis = api_calls["name"].nunique()
        total_apis = len(api_calls)
        
        return unique_apis / max(total_apis, 1)
    
    def _count_critical_api_calls(self, df: pd.DataFrame) -> int:
        """Count critical/suspicious API calls"""
        critical_apis = [
            "CryptEncrypt", "CryptDecrypt", "CreateFile", "DeleteFile",
            "WriteFile", "SetFilePointer", "CryptAcquireContext"
        ]
        
        api_calls = df[df["type"] == "api_call"] if "type" in df.columns else pd.DataFrame()
        
        if api_calls.empty or "name" not in api_calls.columns:
            return 0
        
        return api_calls["name"].isin(critical_apis).sum()
    
    def extract_from_file(self, filepath: str) -> np.ndarray:
        """
        Extract features from JSON event file
        
        Args:
            filepath: Path to JSON file containing events
            
        Returns:
            numpy array of features
        """
        with open(filepath, "r") as f:
            events = json.load(f)
        
        return self.extract_from_events(events)
    
    def extract_batch(self, filepaths: List[str]) -> np.ndarray:
        """
        Extract features from multiple files
        
        Args:
            filepaths: List of paths to JSON event files
            
        Returns:
            2D numpy array where each row is a feature vector
        """
        features = []
        for filepath in filepaths:
            try:
                feature_vector = self.extract_from_file(filepath)
                features.append(feature_vector)
            except Exception as e:
                print(f"Error processing {filepath}: {e}")
        
        return np.array(features) if features else np.empty((0, self.feature_count))


class SequenceExtractor:
    """Extract sequential features for LSTM model"""
    
    def __init__(self, sequence_length: int = 100):
        self.sequence_length = sequence_length
    
    def extract_api_sequences(self, events: List[Dict]) -> np.ndarray:
        """
        Extract API call sequences for LSTM
        
        Args:
            events: List of event dictionaries
            
        Returns:
            3D numpy array (samples, timesteps, features)
        """
        api_events = [e for e in events if e.get("type") == "api_call"]
        
        if not api_events:
            return np.zeros((1, self.sequence_length, 10))
        
        # Create sequences of API calls
        sequences = []
        for i in range(len(api_events) - self.sequence_length + 1):
            sequence = api_events[i:i + self.sequence_length]
            sequence_features = self._encode_sequence(sequence)
            sequences.append(sequence_features)
        
        return np.array(sequences) if sequences else np.zeros((1, self.sequence_length, 10))
    
    def _encode_sequence(self, sequence: List[Dict]) -> np.ndarray:
        """Encode sequence of events as numerical features"""
        # Simple encoding: each event becomes a feature vector
        encoded = []
        for event in sequence:
            features = [
                hash(event.get("name", "")) % 1000,  # API name hash
                event.get("pid", 0),
                event.get("tid", 0),
                len(event.get("args", [])),
                1 if event.get("success", True) else 0,
                event.get("elapsed_time", 0),
                event.get("return_value", 0),
                event.get("cpu_percent", 0),
                event.get("memory_delta", 0),
                1 if self._is_suspicious_api(event.get("name", "")) else 0,
            ]
            encoded.append(features)
        
        return np.array(encoded)
    
    def _is_suspicious_api(self, api_name: str) -> bool:
        """Check if API call is suspicious"""
        suspicious = [
            "Crypt", "Delete", "Write", "Modify", "Registry", "Network"
        ]
        return any(s in api_name for s in suspicious)


if __name__ == "__main__":
    # Test feature extraction
    extractor = FeatureExtractor()
    print(f"Feature count: {extractor.feature_count}")
    print(f"Features: {extractor.FEATURE_NAMES}")
