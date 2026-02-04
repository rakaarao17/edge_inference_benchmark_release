"""
Efficiency metrics: latency, throughput, VRAM measurement.
"""

import gc
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LatencyResult:
    """Container for latency measurement results."""
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    num_samples: int
    total_time_s: float
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "mean_ms": self.mean_ms,
            "std_ms": self.std_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "num_samples": self.num_samples,
            "total_time_s": self.total_time_s
        }


class LatencyProfiler:
    """
    Profile inference latency for models.
    Handles warmup, multiple runs, and statistics.
    """
    
    def __init__(
        self,
        warmup_runs: int = 3,
        num_runs: int = 10,
        use_cuda_events: bool = True
    ):
        """
        Initialize profiler.
        
        Args:
            warmup_runs: Number of warmup iterations to discard
            num_runs: Number of timed iterations
            use_cuda_events: Use CUDA events for GPU timing (more accurate)
        """
        self.warmup_runs = warmup_runs
        self.num_runs = num_runs
        self.use_cuda_events = use_cuda_events
        
    def profile(
        self,
        func: Callable,
        *args,
        **kwargs
    ) -> LatencyResult:
        """
        Profile the execution time of a function.
        
        Args:
            func: Function to profile
            *args: Arguments to pass to function
            **kwargs: Keyword arguments to pass to function
            
        Returns:
            LatencyResult with timing statistics
        """
        import torch
        
        use_cuda = self.use_cuda_events and torch.cuda.is_available()
        
        # Warmup
        logger.debug(f"Running {self.warmup_runs} warmup iterations...")
        for _ in range(self.warmup_runs):
            _ = func(*args, **kwargs)
            if use_cuda:
                torch.cuda.synchronize()
        
        # Timed runs
        latencies = []
        
        if use_cuda:
            # Use CUDA events for accurate GPU timing
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            
            for i in range(self.num_runs):
                start_event.record()
                _ = func(*args, **kwargs)
                end_event.record()
                
                torch.cuda.synchronize()
                latency_ms = start_event.elapsed_time(end_event)
                latencies.append(latency_ms)
                
        else:
            # CPU timing
            for i in range(self.num_runs):
                start = time.perf_counter()
                _ = func(*args, **kwargs)
                end = time.perf_counter()
                
                latency_ms = (end - start) * 1000
                latencies.append(latency_ms)
        
        latencies = np.array(latencies)
        
        return LatencyResult(
            mean_ms=float(np.mean(latencies)),
            std_ms=float(np.std(latencies)),
            min_ms=float(np.min(latencies)),
            max_ms=float(np.max(latencies)),
            median_ms=float(np.median(latencies)),
            p95_ms=float(np.percentile(latencies, 95)),
            p99_ms=float(np.percentile(latencies, 99)),
            num_samples=len(latencies),
            total_time_s=float(np.sum(latencies) / 1000)
        )


def measure_inference_time(
    model,
    context: np.ndarray,
    prediction_length: int,
    warmup_runs: int = 3,
    num_runs: int = 10
) -> LatencyResult:
    """
    Convenience function to measure inference time for a forecaster.
    
    Args:
        model: Forecaster with predict() method
        context: Input context array
        prediction_length: Forecast horizon
        warmup_runs: Number of warmup runs
        num_runs: Number of timed runs
        
    Returns:
        LatencyResult with timing statistics
    """
    profiler = LatencyProfiler(
        warmup_runs=warmup_runs,
        num_runs=num_runs
    )
    
    def predict_fn():
        return model.predict(context, prediction_length)
    
    return profiler.profile(predict_fn)


class ThroughputProfiler:
    """Measure throughput in samples per second."""
    
    def __init__(self, duration_seconds: float = 10.0):
        """
        Initialize throughput profiler.
        
        Args:
            duration_seconds: How long to run the benchmark
        """
        self.duration_seconds = duration_seconds
        
    def profile(
        self,
        func: Callable,
        *args,
        **kwargs
    ) -> Dict[str, float]:
        """
        Profile throughput.
        
        Args:
            func: Function to profile
            *args: Arguments to pass to function
            **kwargs: Keyword arguments to pass to function
            
        Returns:
            Dictionary with throughput metrics
        """
        import torch
        
        use_cuda = torch.cuda.is_available()
        
        sample_count = 0
        start_time = time.perf_counter()
        
        while (time.perf_counter() - start_time) < self.duration_seconds:
            _ = func(*args, **kwargs)
            if use_cuda:
                torch.cuda.synchronize()
            sample_count += 1
        
        elapsed = time.perf_counter() - start_time
        
        return {
            "samples": sample_count,
            "elapsed_s": elapsed,
            "samples_per_sec": sample_count / elapsed,
            "ms_per_sample": (elapsed / sample_count) * 1000
        }


@dataclass
class VRAMUsage:
    """Container for VRAM usage measurements."""
    allocated_gb: float
    reserved_gb: float
    peak_allocated_gb: float
    peak_reserved_gb: float
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "allocated_gb": self.allocated_gb,
            "reserved_gb": self.reserved_gb,
            "peak_allocated_gb": self.peak_allocated_gb,
            "peak_reserved_gb": self.peak_reserved_gb
        }


def measure_vram_usage() -> Optional[VRAMUsage]:
    """
    Get current VRAM usage.
    
    Returns:
        VRAMUsage or None if CUDA not available
    """
    try:
        import torch
        
        if not torch.cuda.is_available():
            return None
        
        return VRAMUsage(
            allocated_gb=torch.cuda.memory_allocated() / (1024**3),
            reserved_gb=torch.cuda.memory_reserved() / (1024**3),
            peak_allocated_gb=torch.cuda.max_memory_allocated() / (1024**3),
            peak_reserved_gb=torch.cuda.max_memory_reserved() / (1024**3)
        )
    except Exception as e:
        logger.error(f"Error measuring VRAM: {e}")
        return None


@contextmanager
def vram_measurement():
    """
    Context manager to measure VRAM usage during operation.
    
    Yields:
        Dictionary that gets populated with VRAM stats on exit
    """
    import torch
    
    results = {}
    
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        gc.collect()
        torch.cuda.empty_cache()
        
        before = measure_vram_usage()
        results["before"] = before.to_dict() if before else {}
    
    yield results
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        after = measure_vram_usage()
        results["after"] = after.to_dict() if after else {}
        results["peak_allocated_gb"] = after.peak_allocated_gb if after else 0.0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test latency profiler
    print("=== Latency Profiler Test ===")
    
    def dummy_predict():
        time.sleep(0.01)  # Simulate 10ms operation
        return np.random.randn(24)
    
    profiler = LatencyProfiler(warmup_runs=2, num_runs=5, use_cuda_events=False)
    result = profiler.profile(dummy_predict)
    
    print(f"Mean latency: {result.mean_ms:.2f} ± {result.std_ms:.2f} ms")
    print(f"P95 latency: {result.p95_ms:.2f} ms")
    
    # Test VRAM measurement
    print("\n=== VRAM Measurement Test ===")
    vram = measure_vram_usage()
    if vram:
        print(f"Current VRAM: {vram.allocated_gb:.4f} GB")
        print(f"Peak VRAM: {vram.peak_allocated_gb:.4f} GB")
    else:
        print("CUDA not available")
