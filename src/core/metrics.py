"""Metrics collection infrastructure (Prometheus-compatible).

Implements the Observer pattern for metrics collection with time-series support.
"""

import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import threading


@dataclass
class MetricPoint:
    """Single metric observation.
    
    Attributes:
        name: Metric name
        value: Metric value
        timestamp: Observation timestamp
        labels: Metric labels (dimensions)
    """
    name: str
    value: float
    timestamp: datetime
    labels: Dict[str, str] = field(default_factory=dict)
    
    def to_prometheus(self) -> str:
        """Convert to Prometheus exposition format.
        
        Returns:
            Prometheus-formatted metric string
        """
        labels_str = ','.join(f'{k}="{v}"' for k, v in sorted(self.labels.items()))
        metric_name = self.name.replace('.', '_').replace('-', '_')
        
        if labels_str:
            return f'{metric_name}{{{labels_str}}} {self.value} {int(self.timestamp.timestamp() * 1000)}'
        return f'{metric_name} {self.value} {int(self.timestamp.timestamp() * 1000)}'


class MetricsCollector:
    """Thread-safe metrics collector.
    
    Collects and aggregates metrics for monitoring and observability.
    Supports counters, gauges, histograms, and summaries.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        """Singleton implementation."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self) -> None:
        """Initialize metrics storage."""
        if self._initialized:
            return
        
        self._metrics: Dict[str, List[MetricPoint]] = defaultdict(list)
        self._counters: Dict[str, float] = defaultdict(float)
        self._gauges: Dict[str, float] = {}
        self._histograms: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.Lock()
        self._initialized = True
    
    def counter_inc(
        self,
        name: str,
        value: float = 1.0,
        labels: Optional[Dict[str, str]] = None
    ) -> None:
        """Increment counter metric.
        
        Args:
            name: Counter name
            value: Increment value
            labels: Optional labels
        """
        with self._lock:
            key = self._make_key(name, labels)
            self._counters[key] += value
            self._record_point(name, self._counters[key], labels)
    
    def gauge_set(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None
    ) -> None:
        """Set gauge metric.
        
        Args:
            name: Gauge name
            value: Gauge value
            labels: Optional labels
        """
        with self._lock:
            key = self._make_key(name, labels)
            self._gauges[key] = value
            self._record_point(name, value, labels)
    
    def histogram_observe(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None
    ) -> None:
        """Record histogram observation.
        
        Args:
            name: Histogram name
            value: Observed value
            labels: Optional labels
        """
        with self._lock:
            key = self._make_key(name, labels)
            self._histograms[key].append(value)
            self._record_point(name, value, labels)
    
    def timing(
        self,
        name: str,
        labels: Optional[Dict[str, str]] = None
    ) -> 'TimingContext':
        """Create timing context manager.
        
        Args:
            name: Timing metric name
            labels: Optional labels
            
        Returns:
            Timing context manager
        """
        return TimingContext(self, name, labels)
    
    def _record_point(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None
    ) -> None:
        """Record metric point (internal).
        
        Args:
            name: Metric name
            value: Metric value
            labels: Optional labels
        """
        point = MetricPoint(
            name=name,
            value=value,
            timestamp=datetime.utcnow(),
            labels=labels or {}
        )
        self._metrics[name].append(point)
    
    @staticmethod
    def _make_key(name: str, labels: Optional[Dict[str, str]]) -> str:
        """Create unique key for labeled metric.
        
        Args:
            name: Metric name
            labels: Optional labels
            
        Returns:
            Unique key string
        """
        if not labels:
            return name
        labels_str = ','.join(f'{k}={v}' for k, v in sorted(labels.items()))
        return f'{name}{{{labels_str}}}'
    
    def get_metrics(self, name: Optional[str] = None) -> Dict[str, List[MetricPoint]]:
        """Get collected metrics.
        
        Args:
            name: Optional metric name filter
            
        Returns:
            Dictionary of metric points
        """
        with self._lock:
            if name:
                return {name: self._metrics.get(name, [])}
            return dict(self._metrics)
    
    def export_prometheus(self) -> str:
        """Export all metrics in Prometheus format.
        
        Returns:
            Prometheus exposition format string
        """
        lines = []
        
        with self._lock:
            for name, points in self._metrics.items():
                # Use latest value for each labeled metric
                latest = {}
                for point in points:
                    key = self._make_key(name, point.labels)
                    if key not in latest or point.timestamp > latest[key].timestamp:
                        latest[key] = point
                
                # Add metric type comment
                lines.append(f'# TYPE {name.replace(".", "_")} gauge')
                
                # Add metric points
                for point in latest.values():
                    lines.append(point.to_prometheus())
        
        return '\n'.join(lines)
    
    def reset(self) -> None:
        """Reset all metrics (useful for testing)."""
        with self._lock:
            self._metrics.clear()
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


class TimingContext:
    """Context manager for timing operations.
    
    Usage:
        with metrics.timing("model.inference", {"model": "chronos"}):
            model.predict(data)
    """
    
    def __init__(
        self,
        collector: MetricsCollector,
        name: str,
        labels: Optional[Dict[str, str]] = None
    ) -> None:
        """Initialize timing context.
        
        Args:
            collector: Metrics collector instance
            name: Timing metric name
            labels: Optional labels
        """
        self.collector = collector
        self.name = name
        self.labels = labels
        self.start_time: Optional[float] = None
    
    def __enter__(self) -> 'TimingContext':
        """Start timing."""
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Stop timing and record duration."""
        if self.start_time is not None:
            duration = time.perf_counter() - self.start_time
            self.collector.histogram_observe(
                f"{self.name}.duration_seconds",
                duration,
                self.labels
            )
