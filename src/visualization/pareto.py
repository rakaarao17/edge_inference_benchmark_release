"""
Pareto frontier visualization.
Plots accuracy vs efficiency tradeoffs.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

logger = logging.getLogger(__name__)

# Color palette for models
MODEL_COLORS = {
    "XGBoost": "#2ecc71",      # Green
    "ARIMA": "#27ae60",        # Dark green
    "Chronos-Tiny": "#3498db", # Blue
    "Chronos-Mini": "#2980b9", # Dark blue
    "Chronos-Small": "#1f618d",# Darker blue
    "Moirai-Small": "#9b59b6", # Purple
    "TimesFM": "#e74c3c",      # Red
}

# Marker styles
MODEL_MARKERS = {
    "XGBoost": "s",       # Square
    "ARIMA": "^",         # Triangle
    "Chronos-Tiny": "o",  # Circle
    "Chronos-Mini": "D",  # Diamond
    "Chronos-Small": "p", # Pentagon
    "Moirai-Small": "h",  # Hexagon
    "TimesFM": "*",       # Star
}


def is_pareto_optimal(
    costs: np.ndarray,
    return_mask: bool = True
) -> np.ndarray:
    """
    Find Pareto-optimal points.
    
    Args:
        costs: Array of shape (n_points, n_objectives)
        return_mask: If True, return boolean mask. Else return indices.
        
    Returns:
        Boolean mask or indices of Pareto-optimal points
    """
    n_points = costs.shape[0]
    is_optimal = np.ones(n_points, dtype=bool)
    
    for i in range(n_points):
        if is_optimal[i]:
            # Keep any point with a lower cost in at least one objective
            is_optimal[is_optimal] = np.any(
                costs[is_optimal] < costs[i], axis=1
            ) | np.all(
                costs[is_optimal] == costs[i], axis=1
            )
            is_optimal[i] = True  # Keep self
    
    if return_mask:
        return is_optimal
    else:
        return np.where(is_optimal)[0]


class ParetoPlotter:
    """
    Create Pareto frontier plots for accuracy vs efficiency.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (10, 8), style: str = "seaborn-v0_8-whitegrid"):
        """
        Initialize plotter.
        
        Args:
            figsize: Figure size (width, height)
            style: Matplotlib style
        """
        self.figsize = figsize
        self.style = style
        
    def plot_accuracy_vs_latency(
        self,
        results: Dict[str, Dict[str, float]],
        accuracy_metric: str = "MAE",
        save_path: Optional[str] = None,
        title: str = "Accuracy vs Latency Pareto Frontier",
        log_scale_x: bool = True,
        annotate: bool = True
    ) -> plt.Figure:
        """
        Plot accuracy (y) vs latency (x) with Pareto frontier.
        
        Args:
            results: Dict of model_name -> {accuracy_metric: value, "latency_ms": value}
            accuracy_metric: Name of accuracy metric (e.g., "MAE")
            save_path: Path to save figure (optional)
            title: Plot title
            log_scale_x: Use log scale for x-axis (latency)
            annotate: Add model name annotations
            
        Returns:
            Matplotlib figure
        """
        plt.style.use(self.style)
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Extract data
        models = list(results.keys())
        latencies = [results[m]["latency_ms"] for m in models]
        accuracies = [results[m][accuracy_metric] for m in models]
        
        # Find Pareto frontier
        costs = np.array([[l, a] for l, a in zip(latencies, accuracies)])
        pareto_mask = is_pareto_optimal(costs)
        
        # Plot all points
        for i, model in enumerate(models):
            color = MODEL_COLORS.get(model, "#7f8c8d")
            marker = MODEL_MARKERS.get(model, "o")
            
            ax.scatter(
                latencies[i], accuracies[i],
                c=color, marker=marker,
                s=200 if pareto_mask[i] else 100,
                label=model,
                edgecolors='white' if pareto_mask[i] else 'none',
                linewidths=2 if pareto_mask[i] else 0,
                zorder=10 if pareto_mask[i] else 5
            )
            
            if annotate:
                ax.annotate(
                    model,
                    (latencies[i], accuracies[i]),
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=9,
                    alpha=0.8
                )
        
        # Draw Pareto frontier line
        pareto_points = costs[pareto_mask]
        sorted_idx = np.argsort(pareto_points[:, 0])
        pareto_sorted = pareto_points[sorted_idx]
        
        ax.plot(
            pareto_sorted[:, 0], pareto_sorted[:, 1],
            'k--', alpha=0.5, linewidth=2,
            label='Pareto Frontier'
        )
        
        # Styling
        if log_scale_x:
            ax.set_xscale('log')
        
        ax.set_xlabel('Latency (ms)', fontsize=12)
        ax.set_ylabel(f'{accuracy_metric} (lower is better)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Add "ideal" zone indicator
        ax.annotate(
            '← Faster\n↓ More Accurate',
            xy=(0.05, 0.05),
            xycoords='axes fraction',
            fontsize=10,
            color='gray',
            alpha=0.7
        )
        
        ax.legend(loc='upper right', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved Pareto plot to {save_path}")
        
        return fig
    
    def plot_accuracy_vs_vram(
        self,
        results: Dict[str, Dict[str, float]],
        accuracy_metric: str = "MAE",
        save_path: Optional[str] = None,
        title: str = "Accuracy vs VRAM Usage",
        vram_limit_gb: float = 6.0
    ) -> plt.Figure:
        """
        Plot accuracy vs VRAM usage with constraint line.
        
        Args:
            results: Dict of model_name -> {accuracy_metric: value, "vram_gb": value}
            accuracy_metric: Name of accuracy metric
            save_path: Path to save figure
            title: Plot title
            vram_limit_gb: VRAM limit to show as vertical line
            
        Returns:
            Matplotlib figure
        """
        plt.style.use(self.style)
        fig, ax = plt.subplots(figsize=self.figsize)
        
        models = list(results.keys())
        vrams = [results[m].get("vram_gb", 0) for m in models]
        accuracies = [results[m][accuracy_metric] for m in models]
        
        # Find Pareto frontier
        costs = np.array([[v, a] for v, a in zip(vrams, accuracies)])
        pareto_mask = is_pareto_optimal(costs)
        
        # Plot all points
        for i, model in enumerate(models):
            color = MODEL_COLORS.get(model, "#7f8c8d")
            marker = MODEL_MARKERS.get(model, "o")
            
            ax.scatter(
                vrams[i], accuracies[i],
                c=color, marker=marker,
                s=200 if pareto_mask[i] else 100,
                label=model,
                edgecolors='white' if pareto_mask[i] else 'none',
                linewidths=2 if pareto_mask[i] else 0,
                zorder=10 if pareto_mask[i] else 5
            )
        
        # Add VRAM limit line
        ax.axvline(
            x=vram_limit_gb,
            color='red',
            linestyle='--',
            linewidth=2,
            alpha=0.7,
            label=f'VRAM Limit ({vram_limit_gb} GB)'
        )
        
        # Shade infeasible region
        ax.axvspan(vram_limit_gb, ax.get_xlim()[1], alpha=0.1, color='red')
        
        ax.set_xlabel('VRAM Usage (GB)', fontsize=12)
        ax.set_ylabel(f'{accuracy_metric} (lower is better)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        ax.legend(loc='upper right', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved VRAM plot to {save_path}")
        
        return fig


def plot_pareto_frontier(
    results: Dict[str, Dict[str, float]],
    x_metric: str = "latency_ms",
    y_metric: str = "MAE",
    save_path: Optional[str] = None,
    **kwargs
) -> plt.Figure:
    """
    Convenience function to plot Pareto frontier.
    
    Args:
        results: Dict of model_name -> {x_metric: value, y_metric: value}
        x_metric: Metric for x-axis
        y_metric: Metric for y-axis
        save_path: Path to save figure
        **kwargs: Additional arguments to ParetoPlotter
        
    Returns:
        Matplotlib figure
    """
    plotter = ParetoPlotter(**kwargs)
    return plotter.plot_accuracy_vs_latency(
        results,
        accuracy_metric=y_metric,
        save_path=save_path
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example data
    example_results = {
        "XGBoost": {"MAE": 0.45, "latency_ms": 5, "vram_gb": 0},
        "ARIMA": {"MAE": 0.55, "latency_ms": 10, "vram_gb": 0},
        "Chronos-Tiny": {"MAE": 0.48, "latency_ms": 50, "vram_gb": 1.0},
        "Chronos-Mini": {"MAE": 0.44, "latency_ms": 100, "vram_gb": 2.0},
        "Chronos-Small": {"MAE": 0.42, "latency_ms": 200, "vram_gb": 3.0},
        "Moirai-Small": {"MAE": 0.43, "latency_ms": 150, "vram_gb": 1.5},
        "TimesFM": {"MAE": 0.40, "latency_ms": 1000, "vram_gb": 4.5}
    }
    
    plotter = ParetoPlotter()
    
    # Test accuracy vs latency
    fig1 = plotter.plot_accuracy_vs_latency(
        example_results,
        save_path=None,
        title="Example: Accuracy vs Latency"
    )
    
    # Test accuracy vs VRAM
    fig2 = plotter.plot_accuracy_vs_vram(
        example_results,
        save_path=None,
        title="Example: Accuracy vs VRAM"
    )
    
    plt.show()
