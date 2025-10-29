"""
System Monitoring Agent for RansomGuard AI
Monitors file operations, API calls, registry modifications, and process behavior
"""

import os
import sys
import time
import json
import psutil
from datetime import datetime
from typing import Dict, List, Any
from pathlib import Path
from loguru import logger
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

try:
    import winreg
    WINDOWS_AVAILABLE = True
except ImportError:
    WINDOWS_AVAILABLE = False


class BehaviorCollector:
    """Collects behavioral features from system events"""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.events = []
        self.start_time = time.time()
        
        logger.add(
            self.log_dir / "monitor_{time}.log",
            rotation="100 MB",
            retention="7 days",
            level="INFO"
        )
    
    def collect_file_event(self, event_type: str, path: str, size: int = 0):
        """Collect file operation events"""
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": "file_operation",
            "event_type": event_type,
            "path": path,
            "size": size,
            "extension": Path(path).suffix,
            "elapsed_time": time.time() - self.start_time
        }
        self.events.append(event)
        logger.info(f"File event: {event_type} - {path}")
        
        # Detect suspicious patterns
        if self._is_suspicious_file_activity(event):
            self._trigger_alert(event)
    
    def _is_suspicious_file_activity(self, event: Dict) -> bool:
        """Detect suspicious file patterns"""
        suspicious_patterns = [
            # Mass file modifications
            len([e for e in self.events[-100:] 
                 if e.get("type") == "file_operation"]) > 50,
            
            # Files with ransomware extensions
            event.get("extension") in [".encrypted", ".locked", ".crypto"],
            
            # Rapid file creation/deletion
            len([e for e in self.events[-20:] 
                 if e.get("event_type") in ["created", "deleted"]]) > 15,
        ]
        return any(suspicious_patterns)
    
    def collect_process_event(self, pid: int, name: str, action: str):
        """Collect process behavior events"""
        try:
            process = psutil.Process(pid)
            event = {
                "timestamp": datetime.now().isoformat(),
                "type": "process",
                "pid": pid,
                "name": name,
                "action": action,
                "cpu_percent": process.cpu_percent(),
                "memory_mb": process.memory_info().rss / 1024 / 1024,
                "num_threads": process.num_threads(),
                "connections": len(process.connections()),
            }
            self.events.append(event)
            logger.info(f"Process event: {name} ({pid}) - {action}")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    
    def collect_registry_event(self, key_path: str, action: str):
        """Collect Windows registry modification events"""
        if not WINDOWS_AVAILABLE:
            return
            
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": "registry",
            "key_path": key_path,
            "action": action,
        }
        self.events.append(event)
        logger.warning(f"Registry event: {action} - {key_path}")
        
        # Registry modifications are highly suspicious
        if self._is_suspicious_registry_activity(key_path):
            self._trigger_alert(event)
    
    def _is_suspicious_registry_activity(self, key_path: str) -> bool:
        """Detect suspicious registry modifications"""
        suspicious_keys = [
            "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Run",
            "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\RunOnce",
            "SYSTEM\\CurrentControlSet\\Services",
        ]
        return any(key in key_path for key in suspicious_keys)
    
    def collect_network_event(self, pid: int, local_addr: str, remote_addr: str):
        """Collect network activity events"""
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": "network",
            "pid": pid,
            "local_addr": local_addr,
            "remote_addr": remote_addr,
        }
        self.events.append(event)
        logger.info(f"Network event: {local_addr} -> {remote_addr}")
    
    def _trigger_alert(self, event: Dict):
        """Trigger security alert for suspicious activity"""
        alert = {
            "timestamp": datetime.now().isoformat(),
            "severity": "HIGH",
            "event": event,
            "message": "Suspicious ransomware-like behavior detected"
        }
        logger.critical(f"ALERT: {alert['message']}")
        
        # Save alert to file
        alert_file = self.log_dir / f"alert_{int(time.time())}.json"
        with open(alert_file, "w") as f:
            json.dump(alert, f, indent=2)
    
    def get_features(self) -> Dict[str, Any]:
        """Extract features from collected events for ML model"""
        recent_events = self.events[-1000:]  # Last 1000 events
        
        features = {
            # File operation features
            "file_creation_rate": sum(1 for e in recent_events 
                                     if e.get("event_type") == "created") / 60,
            "file_deletion_rate": sum(1 for e in recent_events 
                                     if e.get("event_type") == "deleted") / 60,
            "file_modification_rate": sum(1 for e in recent_events 
                                         if e.get("event_type") == "modified") / 60,
            
            # Process features
            "avg_cpu_usage": sum(e.get("cpu_percent", 0) for e in recent_events 
                                if e.get("type") == "process") / max(1, len(recent_events)),
            "avg_memory_mb": sum(e.get("memory_mb", 0) for e in recent_events 
                               if e.get("type") == "process") / max(1, len(recent_events)),
            
            # Registry features
            "registry_modifications": sum(1 for e in recent_events 
                                         if e.get("type") == "registry"),
            
            # Network features
            "network_connections": sum(1 for e in recent_events 
                                      if e.get("type") == "network"),
            
            # Temporal features
            "event_rate": len(recent_events) / 60,
            "unique_processes": len(set(e.get("pid") for e in recent_events 
                                       if e.get("pid"))),
        }
        
        return features
    
    def save_events(self, filepath: str):
        """Save collected events to file"""
        with open(filepath, "w") as f:
            json.dump(self.events, f, indent=2)
        logger.info(f"Saved {len(self.events)} events to {filepath}")


class FileSystemMonitor(FileSystemEventHandler):
    """Monitor file system changes"""
    
    def __init__(self, collector: BehaviorCollector):
        self.collector = collector
        super().__init__()
    
    def on_created(self, event):
        if not event.is_directory:
            size = os.path.getsize(event.src_path) if os.path.exists(event.src_path) else 0
            self.collector.collect_file_event("created", event.src_path, size)
    
    def on_deleted(self, event):
        if not event.is_directory:
            self.collector.collect_file_event("deleted", event.src_path)
    
    def on_modified(self, event):
        if not event.is_directory:
            size = os.path.getsize(event.src_path) if os.path.exists(event.src_path) else 0
            self.collector.collect_file_event("modified", event.src_path, size)


class SystemMonitor:
    """Main monitoring system"""
    
    def __init__(self, watch_paths: List[str] = None):
        self.collector = BehaviorCollector()
        self.watch_paths = watch_paths or [str(Path.home() / "Documents")]
        self.observers = []
        self.running = False
    
    def start(self):
        """Start monitoring system"""
        logger.info("Starting RansomGuard monitoring agent...")
        self.running = True
        
        # Start file system monitoring
        for path in self.watch_paths:
            if os.path.exists(path):
                observer = Observer()
                event_handler = FileSystemMonitor(self.collector)
                observer.schedule(event_handler, path, recursive=True)
                observer.start()
                self.observers.append(observer)
                logger.info(f"Monitoring: {path}")
        
        # Monitor processes and system
        try:
            while self.running:
                self._monitor_processes()
                self._monitor_system()
                time.sleep(5)  # Check every 5 seconds
        except KeyboardInterrupt:
            self.stop()
    
    def _monitor_processes(self):
        """Monitor running processes"""
        for proc in psutil.process_iter(['pid', 'name', 'cpu_percent']):
            try:
                if proc.info['cpu_percent'] > 50:  # High CPU usage
                    self.collector.collect_process_event(
                        proc.info['pid'],
                        proc.info['name'],
                        "high_cpu"
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    
    def _monitor_system(self):
        """Monitor system resources"""
        pass
    
    def stop(self):
        """Stop monitoring"""
        logger.info("Stopping monitoring agent...")
        self.running = False
        
        for observer in self.observers:
            observer.stop()
            observer.join()
        
        # Save collected data
        output_file = f"data/raw/events_{int(time.time())}.json"
        self.collector.save_events(output_file)
        logger.info("Monitoring stopped")


def main():
    """Main entry point"""
    logger.info("RansomGuard AI - System Monitoring Agent")
    
    # Configure paths to monitor
    watch_paths = [
        str(Path.home() / "Documents"),
        str(Path.home() / "Desktop"),
    ]
    
    monitor = SystemMonitor(watch_paths)
    monitor.start()


if __name__ == "__main__":
    main()
