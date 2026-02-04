"""
Statistical analysis utilities.
Confidence intervals, significance tests, aggregation over runs.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# Make scipy optional to avoid broken import issues
try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    stats = None

logger = logging.getLogger(__name__)


def confidence_interval(
    data: np.ndarray,
    confidence: float = 0.95
) -> Tuple[float, float, float]:
    """
    Calculate confidence interval for sample mean.
    
    Args:
        data: Array of samples
        confidence: Confidence level (default 95%)
        
    Returns:
        Tuple of (mean, ci_lower, ci_upper)
    """
    n = len(data)
    mean = np.mean(data)
    
    if n < 2:
        return mean, mean, mean
    
    # Use t-distribution for small samples
    se = stats.sem(data)
    h = se * stats.t.ppf((1 + confidence) / 2, n - 1)
    
    return mean, mean - h, mean + h


def aggregate_over_runs(
    results: List[Dict[str, float]],
    confidence: float = 0.95
) -> Dict[str, Dict[str, float]]:
    """
    Aggregate metrics over multiple runs with confidence intervals.
    
    Args:
        results: List of dictionaries, each containing metric -> value mappings
        confidence: Confidence level for intervals
        
    Returns:
        Dictionary of metric -> {mean, std, ci_lower, ci_upper}
    """
    if not results:
        return {}
    
    # Get all metric names
    metric_names = results[0].keys()
    
    aggregated = {}
    
    for metric in metric_names:
        values = np.array([r[metric] for r in results])
        mean, ci_lower, ci_upper = confidence_interval(values, confidence)
        
        aggregated[metric] = {
            "mean": mean,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "n_runs": len(values)
        }
    
    return aggregated


def statistical_significance(
    group1: np.ndarray,
    group2: np.ndarray,
    alpha: float = 0.05,
    test: str = "welch"
) -> Dict[str, Union[float, bool, str]]:
    """
    Test statistical significance between two groups.
    
    Args:
        group1: First group of samples
        group2: Second group of samples
        alpha: Significance level
        test: Type of test ("welch", "student", "mann_whitney")
        
    Returns:
        Dictionary with test results
    """
    n1, n2 = len(group1), len(group2)
    mean_diff = np.mean(group1) - np.mean(group2)
    
    result = {
        "group1_mean": float(np.mean(group1)),
        "group2_mean": float(np.mean(group2)),
        "mean_difference": mean_diff,
        "n1": n1,
        "n2": n2,
        "alpha": alpha,
        "test_type": test
    }
    
    if n1 < 2 or n2 < 2:
        logger.warning("Insufficient samples for significance test")
        result["p_value"] = 1.0
        result["is_significant"] = False
        result["warning"] = "Insufficient samples"
        return result
    
    if test == "welch":
        # Welch's t-test (unequal variances)
        statistic, p_value = stats.ttest_ind(group1, group2, equal_var=False)
        
    elif test == "student":
        # Student's t-test (equal variances)
        statistic, p_value = stats.ttest_ind(group1, group2, equal_var=True)
        
    elif test == "mann_whitney":
        # Non-parametric test
        statistic, p_value = stats.mannwhitneyu(group1, group2, alternative='two-sided')
        
    else:
        raise ValueError(f"Unknown test type: {test}")
    
    result["statistic"] = float(statistic)
    result["p_value"] = float(p_value)
    result["is_significant"] = p_value < alpha
    
    # Effect size (Cohen's d)
    pooled_std = np.sqrt(((n1 - 1) * np.var(group1, ddof=1) + 
                          (n2 - 1) * np.var(group2, ddof=1)) / (n1 + n2 - 2))
    
    if pooled_std > 0:
        cohens_d = mean_diff / pooled_std
        result["cohens_d"] = float(cohens_d)
        
        # Interpret effect size
        abs_d = abs(cohens_d)
        if abs_d < 0.2:
            result["effect_size"] = "negligible"
        elif abs_d < 0.5:
            result["effect_size"] = "small"
        elif abs_d < 0.8:
            result["effect_size"] = "medium"
        else:
            result["effect_size"] = "large"
    else:
        result["cohens_d"] = 0.0
        result["effect_size"] = "undefined"
    
    return result


def compute_ranking(
    results_dict: Dict[str, Dict[str, float]],
    metric: str = "MAE",
    lower_is_better: bool = True
) -> Dict[str, int]:
    """
    Compute ranking of models based on a metric.
    
    Args:
        results_dict: Dict of model_name -> {metric -> value}
        metric: Which metric to rank by
        lower_is_better: If True, lower values get better (lower) ranks
        
    Returns:
        Dictionary of model_name -> rank (1 = best)
    """
    # Extract metric values
    model_values = [(name, results[metric]) for name, results in results_dict.items()]
    
    # Sort
    reverse = not lower_is_better
    sorted_models = sorted(model_values, key=lambda x: x[1], reverse=reverse)
    
    # Assign ranks
    rankings = {}
    for rank, (model_name, _) in enumerate(sorted_models, start=1):
        rankings[model_name] = rank
    
    return rankings


def critical_difference_diagram_data(
    results: Dict[str, Dict[str, List[float]]],
    metric: str = "MAE"
) -> Dict[str, float]:
    """
    Prepare data for critical difference diagram.
    
    Args:
        results: Dict of model_name -> {metric -> [values across datasets]}
        metric: Which metric to use
        
    Returns:
        Dictionary of model_name -> average rank
    """
    dataset_ranks = []
    model_names = list(results.keys())
    
    # For each dataset (column in results)
    num_datasets = len(list(results.values())[0][metric])
    
    for i in range(num_datasets):
        # Get values for this dataset
        dataset_values = {
            model: results[model][metric][i] 
            for model in model_names
        }
        
        # Rank models for this dataset
        ranks = compute_ranking(
            {m: {metric: v} for m, v in dataset_values.items()},
            metric=metric
        )
        dataset_ranks.append(ranks)
    
    # Average ranks across datasets
    avg_ranks = {}
    for model in model_names:
        model_ranks = [dr[model] for dr in dataset_ranks]
        avg_ranks[model] = np.mean(model_ranks)
    
    return avg_ranks


def format_result_table(
    aggregated: Dict[str, Dict[str, Dict[str, float]]],
    metric: str = "MAE",
    format_type: str = "latex"
) -> str:
    """
    Format aggregated results as a table.
    
    Args:
        aggregated: Dict of model -> {metric -> {mean, std, ...}}
        metric: Which metric to display
        format_type: "latex" or "markdown"
        
    Returns:
        Formatted table string
    """
    rows = []
    
    for model_name, metrics in aggregated.items():
        if metric in metrics:
            mean = metrics[metric]["mean"]
            std = metrics[metric].get("std", 0)
            
            if format_type == "latex":
                rows.append(f"{model_name} & ${mean:.4f} \\pm {std:.4f}$ \\\\")
            else:  # markdown
                rows.append(f"| {model_name} | {mean:.4f} ± {std:.4f} |")
    
    if format_type == "latex":
        header = "\\begin{tabular}{l c}\n\\hline\nModel & " + metric + " \\\\\n\\hline"
        footer = "\\hline\n\\end{tabular}"
    else:
        header = f"| Model | {metric} |\n|-------|------|"
        footer = ""
    
    return "\n".join([header] + rows + [footer])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test confidence interval
    print("=== Confidence Interval Test ===")
    data = np.random.randn(10) + 5
    mean, ci_low, ci_high = confidence_interval(data)
    print(f"Mean: {mean:.4f}")
    print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    
    # Test aggregation
    print("\n=== Aggregation Test ===")
    results = [
        {"MAE": 0.45, "MSE": 0.32},
        {"MAE": 0.48, "MSE": 0.35},
        {"MAE": 0.42, "MSE": 0.30},
        {"MAE": 0.46, "MSE": 0.33},
        {"MAE": 0.44, "MSE": 0.31}
    ]
    agg = aggregate_over_runs(results)
    print("MAE:", agg["MAE"])
    
    # Test significance
    print("\n=== Significance Test ===")
    group1 = np.random.randn(10) + 0.5
    group2 = np.random.randn(10)
    sig_result = statistical_significance(group1, group2)
    print(f"p-value: {sig_result['p_value']:.4f}")
    print(f"Significant: {sig_result['is_significant']}")
    print(f"Effect size: {sig_result['effect_size']}")
    
    # Test ranking
    print("\n=== Ranking Test ===")
    model_results = {
        "XGBoost": {"MAE": 0.45},
        "Chronos": {"MAE": 0.52},
        "TimesFM": {"MAE": 0.48}
    }
    ranks = compute_ranking(model_results)
    print("Rankings:", ranks)
