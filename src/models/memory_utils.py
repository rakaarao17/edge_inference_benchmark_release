"""
Memory utilities for GPU memory tracking and cleanup.
Essential for running large models on constrained hardware.
"""

import gc
import logging
from contextlib import contextmanager
from typing import Optional

logger = logging.getLogger(__name__)


def get_gpu_memory_info() -> dict:
    """
    Get current GPU memory usage.
    
    Returns:
        Dictionary with memory info in GB
    """
    try:
        import torch
        
        if not torch.cuda.is_available():
            return {"available": False}
        
        device = torch.cuda.current_device()
        
        return {
            "available": True,
            "device_name": torch.cuda.get_device_name(device),
            "total_gb": torch.cuda.get_device_properties(device).total_memory / (1024**3),
            "allocated_gb": torch.cuda.memory_allocated(device) / (1024**3),
            "reserved_gb": torch.cuda.memory_reserved(device) / (1024**3),
            "free_gb": (torch.cuda.get_device_properties(device).total_memory - 
                       torch.cuda.memory_allocated(device)) / (1024**3)
        }
    except Exception as e:
        logger.error(f"Error getting GPU memory: {e}")
        return {"available": False, "error": str(e)}


def clear_gpu_memory():
    """
    Aggressively clear GPU memory.
    Call this between model runs to prevent OOM.
    """
    try:
        import torch
        
        # Python garbage collection
        gc.collect()
        
        if torch.cuda.is_available():
            # Clear CUDA cache
            torch.cuda.empty_cache()
            
            # Synchronize to ensure cleanup is complete
            torch.cuda.synchronize()
            
            # Additional IPC cleanup
            torch.cuda.ipc_collect()
            
        logger.debug("GPU memory cleared")
        
    except Exception as e:
        logger.warning(f"Error clearing GPU memory: {e}")


class MemoryTracker:
    """
    Context manager for tracking GPU memory usage during operations.
    
    Usage:
        with MemoryTracker() as tracker:
            # Load model, run inference, etc.
            pass
        print(f"Peak memory: {tracker.peak_gpu_memory_gb} GB")
    """
    
    def __init__(self, name: str = "operation"):
        """
        Initialize memory tracker.
        
        Args:
            name: Name of the operation being tracked
        """
        self.name = name
        self.start_allocated = 0.0
        self.start_reserved = 0.0
        self.peak_allocated = 0.0
        self.peak_reserved = 0.0
        self.end_allocated = 0.0
        self.end_reserved = 0.0
        
    @property
    def peak_gpu_memory_gb(self) -> float:
        """Peak GPU memory allocated during operation in GB."""
        return self.peak_allocated
    
    @property
    def memory_delta_gb(self) -> float:
        """Net change in GPU memory after operation in GB."""
        return self.end_allocated - self.start_allocated
    
    def __enter__(self):
        """Start tracking memory."""
        try:
            import torch
            
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                self.start_allocated = torch.cuda.memory_allocated() / (1024**3)
                self.start_reserved = torch.cuda.memory_reserved() / (1024**3)
                
                logger.debug(f"[{self.name}] Start memory: {self.start_allocated:.3f} GB")
                
        except Exception as e:
            logger.warning(f"Error starting memory tracking: {e}")
            
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop tracking and record peak memory."""
        try:
            import torch
            
            if torch.cuda.is_available():
                self.peak_allocated = torch.cuda.max_memory_allocated() / (1024**3)
                self.peak_reserved = torch.cuda.max_memory_reserved() / (1024**3)
                self.end_allocated = torch.cuda.memory_allocated() / (1024**3)
                self.end_reserved = torch.cuda.memory_reserved() / (1024**3)
                
                logger.debug(
                    f"[{self.name}] Peak: {self.peak_allocated:.3f} GB, "
                    f"Delta: {self.memory_delta_gb:.3f} GB"
                )
                
        except Exception as e:
            logger.warning(f"Error stopping memory tracking: {e}")
            
        return False  # Don't suppress exceptions


class CUDAMemoryMonitor:
    """
    Continuous memory monitoring during inference.
    Useful for profiling memory usage patterns.
    """
    
    def __init__(self, interval_ms: int = 100):
        """
        Initialize continuous monitor.
        
        Args:
            interval_ms: Sampling interval in milliseconds
        """
        self.interval_ms = interval_ms
        self.samples = []
        self._running = False
        
    def start(self):
        """Start background monitoring."""
        import threading
        import time
        
        self._running = True
        self.samples = []
        
        def _monitor():
            import torch
            while self._running and torch.cuda.is_available():
                sample = {
                    "timestamp": time.time(),
                    "allocated_gb": torch.cuda.memory_allocated() / (1024**3),
                    "reserved_gb": torch.cuda.memory_reserved() / (1024**3)
                }
                self.samples.append(sample)
                time.sleep(self.interval_ms / 1000)
        
        self._thread = threading.Thread(target=_monitor, daemon=True)
        self._thread.start()
        
    def stop(self) -> list:
        """
        Stop monitoring and return samples.
        
        Returns:
            List of memory samples
        """
        self._running = False
        if hasattr(self, '_thread'):
            self._thread.join(timeout=1.0)
        return self.samples
    
    def get_peak(self) -> float:
        """Get peak allocated memory from samples."""
        if not self.samples:
            return 0.0
        return max(s["allocated_gb"] for s in self.samples)


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    
    # Test memory utilities
    print("\n--- GPU Memory Info ---")
    info = get_gpu_memory_info()
    for k, v in info.items():
        print(f"  {k}: {v}")
    
    print("\n--- Memory Tracker Test ---")
    with MemoryTracker("test_operation") as tracker:
        try:
            import torch
            if torch.cuda.is_available():
                # Allocate some memory
                x = torch.randn(1000, 1000, device="cuda")
                y = torch.mm(x, x)
                del x, y
        except:
            pass
    
    print(f"Peak memory: {tracker.peak_gpu_memory_gb:.4f} GB")
    print(f"Memory delta: {tracker.memory_delta_gb:.4f} GB")
    
    print("\n--- Clearing GPU Memory ---")
    clear_gpu_memory()
    
    info = get_gpu_memory_info()
    if info.get("available"):
        print(f"After cleanup - Allocated: {info['allocated_gb']:.4f} GB")
