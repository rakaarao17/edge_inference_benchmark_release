"""
Run cold-start experiments.
Tests models under varying amounts of historical data.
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
from src.models import (
    XGBoostForecaster,
    ChronosForecaster,
    DLinearForecaster,
    PatchTSTForecaster,
    clear_gpu_memory
)
from src.evaluation import (
    calculate_all_metrics,
    aggregate_over_runs
)

logger = logging.getLogger(__name__)


# Cold-start scenarios
COLD_START_SCENARIOS = {
    "full_history": {
        "train_ratio": 1.0,
        "description": "100% training data available"
    },
    "limited_50pct": {
        "train_ratio": 0.5,
        "description": "50% training data available"
    },
    "limited_10pct": {
        "train_ratio": 0.1,
        "description": "Only 10% training data available"
    },
    "limited_1pct": {
        "train_ratio": 0.01,
        "description": "Only 1% training data available"
    }
}


def run_cold_start_experiment(
    model_name: str,
    model_config: Dict,
    dataset_name: str,
    scenarios: List[str] = None,
    num_runs: int = 5,
    prediction_length: int = 96,
    output_dir: str = "results/raw/coldstart"
) -> Dict:
    """
    Run cold-start experiment for a model across scenarios.
    
    Args:
        model_name: Model identifier
        model_config: Model configuration
        dataset_name: Dataset name
        scenarios: List of scenario names to test
        num_runs: Number of evaluation runs per scenario
        prediction_length: Forecast horizon
        output_dir: Directory to save results
        
    Returns:
        Dictionary of results
    """
    if scenarios is None:
        scenarios = list(COLD_START_SCENARIOS.keys())
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Cold-Start Experiment: {model_name.upper()} on {dataset_name.upper()}")
    logger.info(f"Scenarios: {scenarios}")
    logger.info(f"{'='*60}")
    
    # Load full data
    loader = TimeSeriesDataLoader()
    
    if dataset_name == "etth1":
        df, metadata = loader.load_etth1()
    elif dataset_name == "exchange":
        df, metadata = loader.load_exchange()
    else:
        raise ValueError(f"Dataset {dataset_name} not supported yet")
    
    # Get data split
    train_df, val_df, test_df = loader.train_test_split(df)
    
    target_col = metadata.get("target_column")
    if target_col:
        full_train = train_df[target_col].values
        val_data = val_df[target_col].values
        test_data = test_df[target_col].values
    else:
        full_train = train_df.iloc[:, 0].values
        val_data = val_df.iloc[:, 0].values
        test_data = test_df.iloc[:, 0].values
    
    all_scenario_results = {}
    
    for scenario_name in scenarios:
        scenario = COLD_START_SCENARIOS[scenario_name]
        train_ratio = scenario["train_ratio"]
        
        logger.info(f"\n--- Scenario: {scenario_name} ({scenario['description']}) ---")
        
        # Create limited training data
        n_train = int(len(full_train) * train_ratio)
        train_data = full_train[-n_train:] if n_train > 0 else np.array([])
        
        logger.info(f"Training samples: {len(train_data)} (from {len(full_train)})")
        
        scenario_results = {
            "scenario": scenario_name,
            "train_ratio": train_ratio,
            "train_samples": len(train_data),
            "runs": []
        }
        
        # Initialize model
        if model_name == "xgboost":
            if len(train_data) < 50:  # Need minimum for XGBoost
                logger.warning("Insufficient data for XGBoost. Skipping.")
                scenario_results["error"] = "Insufficient training data"
                all_scenario_results[scenario_name] = scenario_results
                continue
                
            model = XGBoostForecaster(
                n_estimators=100,
                max_depth=6,
                n_lags=min(24, len(train_data) // 2)
            )
            
            # Fit model
            try:
                model.fit(train_data)
            except Exception as e:
                logger.error(f"Fitting failed: {e}")
                scenario_results["error"] = str(e)
                all_scenario_results[scenario_name] = scenario_results
                continue
                
                all_scenario_results[scenario_name] = scenario_results
                continue
        
        elif model_name.startswith("moirai"):
            from src.models import MoiraiForecaster
            size = model_config.get("size", "small")
            
            try:
                model = MoiraiForecaster(
                    model_size=size,
                    device="cuda",
                    context_length=512,
                    prediction_length=prediction_length
                )
                model.load_model()
            except Exception as e:
                logger.error(f"Moirai loading failed: {e}")
                scenario_results["error"] = str(e)
                all_scenario_results[scenario_name] = scenario_results
                continue

        elif model_name.startswith("chronos"):
            size = model_config.get("size", "mini")
            model = ChronosForecaster(
                model_size=size,
                device="cuda"
            )
            
            try:
                model.load_model()
            except Exception as e:
                logger.error(f"Model loading failed: {e}")
                scenario_results["error"] = str(e)
                all_scenario_results[scenario_name] = scenario_results
                continue

        elif model_name == "dlinear":
            try:
                model = DLinearForecaster(
                    context_length=336,
                    prediction_length=prediction_length,
                    device="cuda"
                )
                model.fit(train_data, val_data)
            except Exception as e:
                logger.error(f"DLinear fitting failed: {e}")
                scenario_results["error"] = str(e)
                all_scenario_results[scenario_name] = scenario_results
                continue

        elif model_name == "patchtst":
            try:
                model = PatchTSTForecaster(
                    context_length=336,
                    prediction_length=prediction_length,
                    device="cuda"
                )
                model.fit(train_data, val_data)
            except Exception as e:
                logger.error(f"PatchTST fitting failed: {e}")
                scenario_results["error"] = str(e)
                all_scenario_results[scenario_name] = scenario_results
                continue

        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Run evaluation
        for run_idx in range(num_runs):
            run_result = {
                "run_id": run_idx,
                "predictions": [],
                "actuals": [],
                "latencies_ms": []
            }
            
            # Create test samples
            n_test_samples = min(10, len(test_data) // prediction_length)
            context_length = getattr(model, 'n_lags', 
                                    getattr(model, 'context_length', 24))
            
            for i in range(n_test_samples):
                start_idx = i * prediction_length
                
                if start_idx + prediction_length > len(test_data):
                    break
                
                # Build context
                if len(train_data) > 0:
                    available_history = np.concatenate([
                        train_data,
                        test_data[:start_idx]
                    ])
                else:
                    # Zero-shot: use only test history (simulate cold start)
                    available_history = test_data[:start_idx]
                    if len(available_history) < 10:
                        # Skip if not enough history
                        continue
                
                context = available_history[-min(context_length, len(available_history)):]
                
                # Predict
                pred_start = time.perf_counter()
                try:
                    predictions = model.predict(context, prediction_length)
                except Exception as e:
                    logger.warning(f"Prediction failed: {e}")
                    continue
                    
                pred_time = (time.perf_counter() - pred_start) * 1000
                
                # Get actuals
                actuals = test_data[start_idx:start_idx + prediction_length]
                
                min_len = min(len(predictions), len(actuals))
                run_result["predictions"].append(predictions[:min_len].tolist())
                run_result["actuals"].append(actuals[:min_len].tolist())
                run_result["latencies_ms"].append(pred_time)
            
            # Calculate metrics
            if run_result["predictions"]:
                all_preds = np.concatenate([np.array(p) for p in run_result["predictions"]])
                all_actuals = np.concatenate([np.array(a) for a in run_result["actuals"]])
                
                run_metrics = calculate_all_metrics(all_actuals, all_preds)
                run_metrics["mean_latency_ms"] = np.mean(run_result["latencies_ms"])
                run_result["metrics"] = run_metrics
                scenario_results["runs"].append(run_result)
        
        # Aggregate scenario results
        if scenario_results["runs"]:
            aggregated = aggregate_over_runs(
                [r["metrics"] for r in scenario_results["runs"]]
            )
            scenario_results["aggregated"] = aggregated
            logger.info(f"MAE: {aggregated['MAE']['mean']:.4f} ± {aggregated['MAE']['std']:.4f}")
        
        all_scenario_results[scenario_name] = scenario_results
        
        # Cleanup between scenarios
        if model_name == "xgboost":
            del model
            gc.collect()
    
    # Compile final results
    results = {
        "model": model_name,
        "dataset": dataset_name,
        "timestamp": datetime.now().isoformat(),
        "config": {
            "num_runs": num_runs,
            "prediction_length": prediction_length,
            "scenarios": scenarios
        },
        "scenario_results": all_scenario_results
    }
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    result_file = output_path / f"coldstart_{model_name}_{dataset_name}.json"
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"\nCold-start results saved to {result_file}")
    
    # Cleanup
    clear_gpu_memory()
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run cold-start experiments")
    parser.add_argument("--model", type=str, 
                       choices=["xgboost", "dlinear", "patchtst", "chronos-tiny", "chronos-mini", "moirai-small", "all"],
                       default="all", help="Model to test")
    parser.add_argument("--dataset", type=str, default="etth1",
                       help="Dataset to use")
    parser.add_argument("--runs", type=int, default=5,
                       help="Number of runs per scenario")
    parser.add_argument("--horizon", type=int, default=96,
                       help="Prediction horizon")
    parser.add_argument("--output", type=str, default="results/raw/coldstart",
                       help="Output directory")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if args.model == "all":
        models = [
            ("xgboost", {}),
            ("dlinear", {}),
            ("patchtst", {}),
            ("chronos-mini", {"size": "mini"}),
            ("moirai-small", {"size": "small"})
        ]
    elif args.model.startswith("chronos"):
        size = args.model.split("-")[1]
        models = [(args.model, {"size": size})]
    else:
        models = [(args.model, {})]
    
    for model_name, config in models:
        try:
            run_cold_start_experiment(
                model_name=model_name,
                model_config=config,
                dataset_name=args.dataset,
                num_runs=args.runs,
                prediction_length=args.horizon,
                output_dir=args.output
            )
        except Exception as e:
            logger.error(f"Error running {model_name}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
