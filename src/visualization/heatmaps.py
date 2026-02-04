"""
Heatmap visualizations for model × dataset performance.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


def plot_performance_heatmap(
    results: Dict[str, Dict[str, float]],
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
    metric: str = "MAE",
    save_path: Optional[str] = None,
    title: str = "Model Performance Across Datasets",
    cmap: str = "RdYlGn_r",
    annotate: bool = True,
    figsize: Tuple[int, int] = (12, 8)
) -> plt.Figure:
    """
    Create heatmap of model performance across datasets.
    
    Args:
        results: Nested dict of model -> dataset -> metric_value
        models: List of model names (optional, derived from results if not provided)
        datasets: List of dataset names
        metric: Which metric to visualize
        save_path: Path to save figure
        title: Plot title
        cmap: Colormap (RdYlGn_r = red bad, green good for MAE)
        annotate: Show values in cells
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    # Extract model and dataset names
    if models is None:
        models = list(results.keys())
    if datasets is None:
        datasets = list(results[models[0]].keys())
    
    # Build matrix
    data = np.zeros((len(models), len(datasets)))
    
    for i, model in enumerate(models):
        for j, dataset in enumerate(datasets):
            if model in results and dataset in results[model]:
                data[i, j] = results[model][dataset]
            else:
                data[i, j] = np.nan
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    sns.heatmap(
        data,
        annot=annotate,
        fmt=".3f",
        cmap=cmap,
        xticklabels=datasets,
        yticklabels=models,
        ax=ax,
        cbar_kws={'label': metric}
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Dataset', fontsize=12)
    ax.set_ylabel('Model', fontsize=12)
    
    # Rotate x labels for readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved heatmap to {save_path}")
    
    return fig


def plot_efficiency_heatmap(
    results: Dict[str, Dict[str, float]],
    models: Optional[List[str]] = None,
    metrics: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = "Model Efficiency Comparison",
    normalize: bool = True,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Create heatmap of efficiency metrics across models.
    
    Args:
        results: Dict of model -> {metric: value}
        models: List of model names
        metrics: List of metric names (e.g., ["latency_ms", "vram_gb", "params_m"])
        save_path: Path to save figure
        title: Plot title
        normalize: Normalize each metric to 0-1 range
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    if models is None:
        models = list(results.keys())
    if metrics is None:
        metrics = list(results[models[0]].keys())
    
    # Build matrix
    data = np.zeros((len(models), len(metrics)))
    
    for i, model in enumerate(models):
        for j, metric in enumerate(metrics):
            if model in results and metric in results[model]:
                data[i, j] = results[model][metric]
            else:
                data[i, j] = np.nan
    
    # Normalize if requested
    display_data = data.copy()
    if normalize:
        for j in range(len(metrics)):
            col = data[:, j]
            valid = ~np.isnan(col)
            if valid.any():
                col_min, col_max = col[valid].min(), col[valid].max()
                if col_max > col_min:
                    display_data[:, j] = (col - col_min) / (col_max - col_min)
                else:
                    display_data[:, j] = 0.5
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Custom annotations with original values
    annot = np.empty_like(data, dtype=object)
    for i in range(len(models)):
        for j in range(len(metrics)):
            if np.isnan(data[i, j]):
                annot[i, j] = "N/A"
            elif data[i, j] >= 1000:
                annot[i, j] = f"{data[i, j]:.0f}"
            elif data[i, j] >= 10:
                annot[i, j] = f"{data[i, j]:.1f}"
            else:
                annot[i, j] = f"{data[i, j]:.2f}"
    
    sns.heatmap(
        display_data,
        annot=annot,
        fmt="",
        cmap="YlOrRd",  # Yellow to red (higher = worse for efficiency)
        xticklabels=metrics,
        yticklabels=models,
        ax=ax,
        cbar_kws={'label': 'Normalized Value' if normalize else 'Value'}
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Model', fontsize=12)
    
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved efficiency heatmap to {save_path}")
    
    return fig


def plot_cold_start_comparison(
    results: Dict[str, Dict[str, float]],
    scenarios: List[str] = ["full_history", "limited_10pct", "zero_shot"],
    metric: str = "MAE",
    save_path: Optional[str] = None,
    title: str = "Cold-Start Comparison",
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """
    Create grouped bar chart for cold-start experiment.
    
    Args:
        results: Dict of model -> scenario -> metric_value
        scenarios: List of scenario names
        metric: Which metric to visualize
        save_path: Path to save figure
        title: Plot title
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    models = list(results.keys())
    n_models = len(models)
    n_scenarios = len(scenarios)
    
    # Set up grouped bar positions
    x = np.arange(n_models)
    width = 0.8 / n_scenarios
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color palette
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, n_scenarios))
    
    for i, scenario in enumerate(scenarios):
        values = []
        for model in models:
            if model in results and scenario in results[model]:
                values.append(results[model][scenario])
            else:
                values.append(np.nan)
        
        offset = (i - n_scenarios / 2 + 0.5) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=scenario.replace("_", " ").title(),
            color=colors[i]
        )
        
        # Add value labels
        for bar, val in zip(bars, values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f'{val:.3f}',
                    ha='center',
                    va='bottom',
                    fontsize=8,
                    rotation=45
                )
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel(metric, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend(title='Scenario')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved cold-start plot to {save_path}")
    
    return fig


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example data
    performance_results = {
        "XGBoost": {"ETTh1": 0.45, "Traffic": 0.52, "Weather": 0.48, "Exchange": 0.55},
        "Chronos-Tiny": {"ETTh1": 0.48, "Traffic": 0.50, "Weather": 0.46, "Exchange": 0.52},
        "Chronos-Mini": {"ETTh1": 0.44, "Traffic": 0.48, "Weather": 0.44, "Exchange": 0.50},
        "TimesFM": {"ETTh1": 0.40, "Traffic": 0.45, "Weather": 0.42, "Exchange": 0.48}
    }
    
    efficiency_results = {
        "XGBoost": {"latency_ms": 5, "vram_gb": 0, "params_m": 1},
        "Chronos-Tiny": {"latency_ms": 50, "vram_gb": 1.0, "params_m": 8},
        "Chronos-Mini": {"latency_ms": 100, "vram_gb": 2.0, "params_m": 20},
        "TimesFM": {"latency_ms": 1000, "vram_gb": 4.5, "params_m": 200}
    }
    
    cold_start_results = {
        "XGBoost": {"full_history": 0.45, "limited_10pct": 0.65, "zero_shot": float('nan')},
        "Chronos-Mini": {"full_history": 0.44, "limited_10pct": 0.48, "zero_shot": 0.52},
        "TimesFM": {"full_history": 0.40, "limited_10pct": 0.44, "zero_shot": 0.48}
    }
    
    # Test plots
    fig1 = plot_performance_heatmap(performance_results)
    fig2 = plot_efficiency_heatmap(efficiency_results, metrics=["latency_ms", "vram_gb", "params_m"])
    fig3 = plot_cold_start_comparison(cold_start_results)
    
    plt.show()
