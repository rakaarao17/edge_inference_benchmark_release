"""
Run baseline experiments (XGBoost, ARIMA).
"""

import argparse
import gc
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

# Add parent to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import TimeSeriesDataLoader
from src.models import XGBoostForecaster, ARIMAForecaster, clear_gpu_memory
from src.evaluation import (
    calculate_all_metrics,
    measure_inference_time,
    aggregate_over_runs
)

logger = logging.getLogger(__name__)


def run_baseline_experiment(
    model_name: str,
    dataset_name: str,
    config: Dict,
    num_runs: int = 5,
    prediction_length: int = 96,
    output_dir: str = "results/raw"
) -> Dict:
    """
    Run baseline experiment for a single model-dataset pair.
    
    Args:
        model_name: "xgboost" or "arima"
        dataset_name: Dataset name (e.g., "etth1")
        config: Configuration dictionary
        num_runs: Number of evaluation runs
        prediction_length: Forecast horizon
        output_dir: Directory to save results
        
    Returns:
        Dictionary of results
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Running {model_name.upper()} on {dataset_name.upper()}")
    logger.info(f"{'='*60}")
    
    # Load data
    loader = TimeSeriesDataLoader()
    
    if dataset_name == "etth1":
        df, metadata = loader.load_etth1()
    elif dataset_name == "exchange":
        df, metadata = loader.load_exchange()
    elif dataset_name == "weather":
        df, metadata = loader.load_weather()
    elif dataset_name == "traffic":
        df, metadata = loader.load_traffic()
    else:
        raise ValueError(f"Dataset {dataset_name} not supported yet")
    
    # Split data
    train_df, val_df, test_df = loader.train_test_split(df)
    
    # Get target column
    target_col = metadata.get("target_column")
    if target_col:
        train_data = train_df[target_col].values
        val_data = val_df[target_col].values
        test_data = test_df[target_col].values
    elif model_name == "arima":
        # Multivariate dataset: aggregate to 1D for ARIMA baseline
        train_data = train_df.values.mean(axis=1)
        val_data = val_df.values.mean(axis=1)
        test_data = test_df.values.mean(axis=1)
    else:
        # Use first column for other models if target missing
        train_data = train_df.iloc[:, 0].values
        val_data = val_df.iloc[:, 0].values
        test_data = test_df.iloc[:, 0].values
    
    # Initialize model
    if model_name == "xgboost":
        model = XGBoostForecaster(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            n_lags=24
        )
    elif model_name == "arima":
        model = ARIMAForecaster(auto_arima=True)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Fit model
    logger.info("Fitting model...")
    fit_start = time.time()
    model.fit(train_data, val_data if model_name == "xgboost" else None)
    fit_time = time.time() - fit_start
    logger.info(f"Fitting complete in {fit_time:.2f}s")
    
    # Run multiple evaluation runs
    all_run_results = []
    
    for run_idx in range(num_runs):
        logger.info(f"\nRun {run_idx + 1}/{num_runs}")
        
        run_results = {
            "run_id": run_idx,
            "predictions": [],
            "actuals": [],
            "latencies_ms": []
        }
        
        # Create test samples
        context_length = 24 if model_name == "arima" else model.n_lags
        n_test_samples = min(20, len(test_data) // prediction_length)
        
        for i in range(n_test_samples):
            start_idx = i * prediction_length
            
            if start_idx + prediction_length > len(test_data):
                break
            
            # Get context (use all available history)
            history = np.concatenate([train_data, val_data, test_data[:start_idx]])
            context = history[-max(context_length, 100):]
            
            # Predict (timed)
            pred_start = time.perf_counter()
            predictions = model.predict(context, prediction_length)
            pred_time = (time.perf_counter() - pred_start) * 1000  # ms
            
            # Get actual values
            actuals = test_data[start_idx:start_idx + prediction_length]
            
            run_results["predictions"].append(predictions.tolist())
            run_results["actuals"].append(actuals.tolist())
            run_results["latencies_ms"].append(pred_time)
        
        # Calculate metrics for this run
        all_preds = np.concatenate([np.array(p) for p in run_results["predictions"]])
        all_actuals = np.concatenate([np.array(a) for a in run_results["actuals"]])
        
        run_metrics = calculate_all_metrics(all_actuals, all_preds)
        run_metrics["mean_latency_ms"] = np.mean(run_results["latencies_ms"])
        run_metrics["std_latency_ms"] = np.std(run_results["latencies_ms"])
        
        run_results["metrics"] = run_metrics
        all_run_results.append(run_results)
        
        logger.info(f"  MAE: {run_metrics['MAE']:.4f}, Latency: {run_metrics['mean_latency_ms']:.2f}ms")
    
    # Aggregate results
    aggregated = aggregate_over_runs([r["metrics"] for r in all_run_results])
    
    # Compile final results
    results = {
        "model": model_name,
        "dataset": dataset_name,
        "timestamp": datetime.now().isoformat(),
        "config": {
            "num_runs": num_runs,
            "prediction_length": prediction_length,
            "train_samples": len(train_data),
            "test_samples": len(test_data)
        },
        "fit_time_s": fit_time,
        "aggregated_metrics": aggregated,
        "run_details": all_run_results
    }
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    result_file = output_path / f"{model_name}_{dataset_name}_h{prediction_length}.json"
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"\nResults saved to {result_file}")
    logger.info(f"Aggregated MAE: {aggregated['MAE']['mean']:.4f} ± {aggregated['MAE']['std']:.4f}")
    
    # Cleanup
    gc.collect()
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run baseline experiments")
    parser.add_argument("--model", type=str, choices=["xgboost", "arima", "all"],
                       default="all", help="Model to run")
    parser.add_argument("--dataset", type=str, default="etth1",
                       help="Dataset to use")
    parser.add_argument("--runs", type=int, default=5,
                       help="Number of evaluation runs")
    parser.add_argument("--horizon", type=int, default=96,
                       help="Prediction horizon")
    parser.add_argument("--output", type=str, default="results/raw",
                       help="Output directory")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    models = ["xgboost", "arima"] if args.model == "all" else [args.model]
    
    for model in models:
        try:
            run_baseline_experiment(
                model_name=model,
                dataset_name=args.dataset,
                config={},
                num_runs=args.runs,
                prediction_length=args.horizon,
                output_dir=args.output
            )
        except Exception as e:
            logger.error(f"Error running {model}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
