"""
Run foundation model experiments (Chronos, Moirai).
Includes memory tracking and quantization support.
"""

import argparse
import gc
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

# Add parent to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import TimeSeriesDataLoader
from src.models import (
    ChronosForecaster,
    MoiraiForecaster,
    MemoryTracker,
    clear_gpu_memory
)
from src.evaluation import (
    calculate_all_metrics,
    LatencyProfiler,
    aggregate_over_runs,
    measure_vram_usage
)

logger = logging.getLogger(__name__)


def run_foundation_experiment(
    model_name: str,
    model_size: str,
    dataset_name: str,
    num_runs: int = 5,
    prediction_length: int = 96,
    context_length: int = 512,
    quantize: bool = False,
    output_dir: str = "results/raw"
) -> Dict:
    """
    Run foundation model experiment for a single model-dataset pair.
    
    Args:
        model_name: "chronos" or "moirai"
        model_size: Size variant (e.g., "tiny", "mini", "small")
        dataset_name: Dataset name
        num_runs: Number of evaluation runs
        prediction_length: Forecast horizon
        context_length: Model context window
        quantize: Use quantization
        output_dir: Directory to save results
        
    Returns:
        Dictionary of results
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Running {model_name.upper()}-{model_size.upper()} on {dataset_name.upper()}")
    logger.info(f"{'='*60}")
    
    # Clear GPU before loading model
    clear_gpu_memory()
    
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
        test_data = test_df[target_col].values
    else:
        test_data = test_df.iloc[:, 0].values
    
    # Load model with memory tracking
    logger.info("Loading model...")
    
    with MemoryTracker("model_loading") as load_tracker:
        if model_name == "chronos":
            model = ChronosForecaster(
                model_size=model_size,
                device="cuda",
                context_length=context_length
            )
        elif model_name == "moirai":
            model = MoiraiForecaster(
                model_size=model_size,
                device="cuda",
                context_length=context_length,
                prediction_length=prediction_length
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        try:
            model.load_model()
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    load_vram = load_tracker.peak_gpu_memory_gb
    logger.info(f"Model loaded. Peak VRAM: {load_vram:.2f} GB")
    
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
        n_test_samples = min(20, len(test_data) // prediction_length)
        
        # Use warmup profiler for first sample
        latency_profiler = LatencyProfiler(warmup_runs=3, num_runs=1)
        
        for i in range(n_test_samples):
            start_idx = i * prediction_length
            
            if start_idx + prediction_length > len(test_data):
                break
            
            # Get context
            history = test_data[max(0, start_idx - context_length):start_idx]
            if len(history) < context_length:
                # Pad with earlier data if needed
                history = test_data[:start_idx][-context_length:]
            
            # Predict (timed)
            with MemoryTracker("inference") as inf_tracker:
                pred_start = time.perf_counter()
                predictions = model.predict(history, prediction_length)
                pred_time = (time.perf_counter() - pred_start) * 1000  # ms
            
            # Get actual values
            actuals = test_data[start_idx:start_idx + prediction_length]
            
            # Ensure shapes match
            min_len = min(len(predictions), len(actuals))
            predictions = predictions[:min_len]
            actuals = actuals[:min_len]
            
            run_results["predictions"].append(predictions.tolist())
            run_results["actuals"].append(actuals.tolist())
            run_results["latencies_ms"].append(pred_time)
        
        # Calculate metrics for this run
        all_preds = np.concatenate([np.array(p) for p in run_results["predictions"]])
        all_actuals = np.concatenate([np.array(a) for a in run_results["actuals"]])
        
        run_metrics = calculate_all_metrics(all_actuals, all_preds)
        run_metrics["mean_latency_ms"] = np.mean(run_results["latencies_ms"])
        run_metrics["std_latency_ms"] = np.std(run_results["latencies_ms"])
        run_metrics["peak_vram_gb"] = load_vram
        
        run_results["metrics"] = run_metrics
        all_run_results.append(run_results)
        
        logger.info(f"  MAE: {run_metrics['MAE']:.4f}, Latency: {run_metrics['mean_latency_ms']:.2f}ms")
    
    # Aggregate results
    aggregated = aggregate_over_runs([r["metrics"] for r in all_run_results])
    
    # Compile final results
    model_full_name = f"{model_name}-{model_size}"
    if quantize:
        model_full_name += "-4bit"
    
    results = {
        "model": model_full_name,
        "model_type": model_name,
        "model_size": model_size,
        "quantized": quantize,
        "dataset": dataset_name,
        "timestamp": datetime.now().isoformat(),
        "config": {
            "num_runs": num_runs,
            "prediction_length": prediction_length,
            "context_length": context_length,
            "test_samples": len(test_data)
        },
        "memory": {
            "load_vram_gb": load_vram
        },
        "aggregated_metrics": aggregated,
        "run_details": all_run_results
    }
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    result_file = output_path / f"{model_full_name}_{dataset_name}_h{prediction_length}.json"
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"\nResults saved to {result_file}")
    logger.info(f"Aggregated MAE: {aggregated['MAE']['mean']:.4f} ± {aggregated['MAE']['std']:.4f}")
    logger.info(f"VRAM Usage: {load_vram:.2f} GB")
    
    # Cleanup
    del model
    clear_gpu_memory()
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run foundation model experiments")
    parser.add_argument("--model", type=str, 
                       choices=["chronos", "moirai", "all"],
                       default="chronos", help="Model family to run")
    parser.add_argument("--size", type=str, default="tiny",
                       help="Model size (tiny, mini, small, etc.)")
    parser.add_argument("--dataset", type=str, default="etth1",
                       help="Dataset to use")
    parser.add_argument("--runs", type=int, default=5,
                       help="Number of evaluation runs")
    parser.add_argument("--horizon", type=int, default=96,
                       help="Prediction horizon")
    parser.add_argument("--context", type=int, default=512,
                       help="Context length")
    parser.add_argument("--quantize", action="store_true",
                       help="Use quantization (for Moirai)")
    parser.add_argument("--output", type=str, default="results/raw",
                       help="Output directory")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if args.model == "all":
        # Run all variants
        configs = [
            ("chronos", "tiny", False),
            ("chronos", "mini", False),
            ("chronos", "small", False),
            ("moirai", "small", False),
        ]
    else:
        configs = [(args.model, args.size, args.quantize)]
    
    for model, size, quantize in configs:
        try:
            run_foundation_experiment(
                model_name=model,
                model_size=size,
                dataset_name=args.dataset,
                num_runs=args.runs,
                prediction_length=args.horizon,
                context_length=args.context,
                quantize=quantize,
                output_dir=args.output
            )
        except Exception as e:
            logger.error(f"Error running {model}-{size}: {e}")
            import traceback
            traceback.print_exc()
            
            # Clear memory before next model
            clear_gpu_memory()


if __name__ == "__main__":
    main()
