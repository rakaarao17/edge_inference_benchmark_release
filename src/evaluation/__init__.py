"""
Evaluation module initialization.
Contains metrics, efficiency measurement, and statistical analysis.
"""

from .metrics import (
    mae, mse, rmse, mape, smape,
    calculate_all_metrics,
    MetricsCalculator
)
from .efficiency import LatencyProfiler, measure_inference_time, measure_vram_usage
from .statistical import (
    confidence_interval,
    statistical_significance,
    aggregate_over_runs
)

__all__ = [
    "mae", "mse", "rmse", "mape", "smape",
    "calculate_all_metrics",
    "MetricsCalculator",
    "LatencyProfiler",
    "measure_inference_time",
    "measure_vram_usage",
    "confidence_interval",
    "statistical_significance",
    "aggregate_over_runs"
]
