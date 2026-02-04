"""
Forecasting metrics: MAE, MSE, RMSE, MAPE, SMAPE.
"""

import logging
from typing import Dict, List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        MAE score
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Squared Error.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        MSE score
    """
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        RMSE score
    """
    return float(np.sqrt(mse(y_true, y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    """
    Mean Absolute Percentage Error.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero
        
    Returns:
        MAPE score (as percentage, 0-100 scale)
    """
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    """
    Symmetric Mean Absolute Percentage Error.
    More robust to near-zero values than MAPE.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero
        
    Returns:
        SMAPE score (as percentage, 0-100 scale)
    """
    denominator = np.abs(y_true) + np.abs(y_pred) + epsilon
    return float(np.mean(2 * np.abs(y_true - y_pred) / denominator) * 100)


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Calculate all metrics at once.
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        
    Returns:
        Dictionary of metric names to values
    """
    return {
        "MAE": mae(y_true, y_pred),
        "MSE": mse(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "SMAPE": smape(y_true, y_pred)
    }


class MetricsCalculator:
    """
    Stateful metrics calculator that accumulates results over multiple predictions.
    """
    
    def __init__(self):
        """Initialize calculator."""
        self.predictions = []
        self.actuals = []
        self.sample_metrics = []
        
    def add(self, y_true: np.ndarray, y_pred: np.ndarray):
        """
        Add a prediction-actual pair.
        
        Args:
            y_true: Ground truth values
            y_pred: Predicted values
        """
        self.predictions.append(y_pred.flatten())
        self.actuals.append(y_true.flatten())
        self.sample_metrics.append(calculate_all_metrics(y_true, y_pred))
        
    def calculate(self) -> Dict[str, float]:
        """
        Calculate overall metrics from all samples.
        
        Returns:
            Dictionary of metric names to values
        """
        if not self.predictions:
            logger.warning("No predictions added. Returning zeros.")
            return {m: 0.0 for m in ["MAE", "MSE", "RMSE", "MAPE", "SMAPE"]}
        
        # Concatenate all predictions
        all_pred = np.concatenate(self.predictions)
        all_true = np.concatenate(self.actuals)
        
        return calculate_all_metrics(all_true, all_pred)
    
    def calculate_per_sample(self) -> Dict[str, List[float]]:
        """
        Get metrics for each sample (useful for statistical analysis).
        
        Returns:
            Dictionary of metric names to lists of per-sample values
        """
        if not self.sample_metrics:
            return {}
        
        metric_names = self.sample_metrics[0].keys()
        return {
            name: [m[name] for m in self.sample_metrics]
            for name in metric_names
        }
    
    def reset(self):
        """Clear all accumulated data."""
        self.predictions = []
        self.actuals = []
        self.sample_metrics = []


if __name__ == "__main__":
    # Test metrics
    np.random.seed(42)
    y_true = np.random.randn(100) * 10 + 50
    y_pred = y_true + np.random.randn(100) * 2
    
    print("=== Individual Metrics ===")
    print(f"MAE:   {mae(y_true, y_pred):.4f}")
    print(f"MSE:   {mse(y_true, y_pred):.4f}")
    print(f"RMSE:  {rmse(y_true, y_pred):.4f}")
    print(f"MAPE:  {mape(y_true, y_pred):.4f}%")
    print(f"SMAPE: {smape(y_true, y_pred):.4f}%")
    
    print("\n=== All Metrics ===")
    metrics = calculate_all_metrics(y_true, y_pred)
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    
    print("\n=== MetricsCalculator ===")
    calc = MetricsCalculator()
    for i in range(5):
        y_t = np.random.randn(20) * 10 + 50
        y_p = y_t + np.random.randn(20) * 2
        calc.add(y_t, y_p)
    
    overall = calc.calculate()
    print("Overall:", {k: f"{v:.4f}" for k, v in overall.items()})
