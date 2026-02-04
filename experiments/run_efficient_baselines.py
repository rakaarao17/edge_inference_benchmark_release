"""
Proper DLinear and PatchTST implementation using NeuralForecast library.
This is the production-ready approach for TMLR submission.

NeuralForecast: https://github.com/Nixtla/neuralforecast
- Maintained by Nixtla (industry-standard time series library)
- Contains DLinear, PatchTST, and other baselines
- Used in production at major companies
"""

import os
os.environ['NIXTLA_ID_AS_COL'] = '1'

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import torch

# Check if NeuralForecast is installed
try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import DLinear, PatchTST
    from neuralforecast.losses.pytorch import MAE
except ImportError:
    print("ERROR: NeuralForecast not installed")
    print("Installing NeuralForecast...")
    import subprocess
    subprocess.check_call([
        "D:/edge_inference_benchmark/venv/Scripts/python.exe",
        "-m", "pip", "install", "neuralforecast"
    ])
    from neuralforecast import NeuralForecast
    from neuralforecast.models import DLinear, PatchTST
    from neuralforecast.losses.pytorch import MAE

DATA_DIR = Path("d:/edge_inference_benchmark/data/raw")
RESULTS_DIR = Path("d:/edge_inference_benchmark/results/raw")
CONTEXT_LEN = 512
PRED_LEN = 96
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Using device: {DEVICE}")


def load_dataset(dataset_name):
    """Load and prepare dataset in NeuralForecast format."""
    file_map = {
        'etth1': 'ETTh1.csv',
        'exchange': 'exchange_rate.csv',
        'traffic': 'traffic.csv',
        'weather': 'weather.csv'
    }
    
    df = pd.read_csv(DATA_DIR / file_map[dataset_name])
    
    # Get first numeric column as target
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        raise ValueError(f"No numeric columns in {dataset_name}")
    
    target_col = numeric_cols[0]
    values = df[target_col].dropna().values
    
    # Create NeuralForecast format: [unique_id, ds, y]
    # unique_id = series identifier
    # ds = timestamp (just use index)
    # y = target value
    
    df_nf = pd.DataFrame({
        'unique_id': ['series_1'] * len(values),
        'ds': pd.date_range(start='2020-01-01', periods=len(values), freq='H'),
        'y': values
    })
    
    return df_nf, target_col


def evaluate_model(model_name, dataset_name, model_class, model_params):
    """Run a model on a dataset and save results."""
    print(f"\n{'='*70}")
    print(f"{model_name.upper()}: {dataset_name.upper()}")
    print('='*70)
    
    # Load data
    df, target_col = load_dataset(dataset_name)
    print(f"Dataset: {len(df)} samples, target: {target_col}")
    print(f"Value range: [{df['y'].min():.4f}, {df['y'].max():.4f}]")
    
    # Train/test split (80/20 for faster training)
    split_idx = int(len(df) * 0.8)
    df_train = df[:split_idx].copy()
    df_test = df[split_idx:].copy()
    
    print(f"Train: {len(df_train)}, Test: {len(df_test)}")
    
    # Initialize model
    print(f"Initializing {model_name}...")
    model = model_class(**model_params)
    
    # Create NeuralForecast instance
    nf = NeuralForecast(
        models=[model],
        freq='H'
    )
    
    # Train
    print("Training...")
    nf.fit(df=df_train)
    
    # Predict
    print("Predicting...")
    predictions = nf.predict()
    
    # Evaluate on test set
    # Merge predictions with actual values
    df_test_eval = df_test.merge(
        predictions,
        on=['unique_id', 'ds'],
        how='left'
    )
    
    # Compute metrics
    pred_col = model_class.__name__
    valid_mask = df_test_eval[pred_col].notna()
    
    y_true = df_test_eval[valid_mask]['y'].values
    y_pred = df_test_eval[valid_mask][pred_col].values
    
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mse = np.mean((y_true - y_pred) ** 2)
    
    # sMAPE
    smape = np.mean(
        2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)
    ) * 100
    
    print(f"✓ MAE: {mae:.4f}")
    print(f"✓ RMSE: {rmse:.4f}")
    print(f"✓ sMAPE: {smape:.2f}%")
    
    # Measure latency
    import time
    test_input = df_train.tail(CONTEXT_LEN).copy()
    
    start = time.time()
    for _ in range(10):
        _ = nf.predict(df=test_input)
    latency_ms = (time.time() - start) / 10 * 1000
    
    print(f"✓ Latency: {latency_ms:.1f}ms")
    
    # Save results
    result = {
        "model": model_name.lower(),
        "dataset": dataset_name,
        "aggregated_metrics": {
            "MAE": {"mean": float(mae)},
            "RMSE": {"mean": float(rmse)},
            "MSE": {"mean": float(mse)},
            "sMAPE": {"mean": float(smape)},
            "mean_latency_ms": {"mean": float(latency_ms)}
        },
        "config": model_params,
        "samples_evaluated": int(valid_mask.sum())
    }
    
    output_path = RESULTS_DIR / f"{model_name.lower()}_{dataset_name}_h{PRED_LEN}.json"
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"✓ Saved: {output_path}")
    
    return result


def main():
    print("="*70)
    print("EFFICIENT BASELINES: DLinear + PatchTST")
    print("="*70)
    
    datasets = ['etth1', 'exchange', 'traffic', 'weather']
    
    # DLinear configuration
    dlinear_params = {
        'h': PRED_LEN,
        'input_size': CONTEXT_LEN,
        'max_steps': 500,  # Training epochs
        'val_check_steps': 100,
        'accelerator': DEVICE,
        'devices': 1
    }
    
    # PatchTST configuration
    patchtst_params = {
        'h': PRED_LEN,
        'input_size': CONTEXT_LEN,
        'patch_len': 16,
        'stride': 8,
        'max_steps': 500,
        'val_check_steps': 100,
        'accelerator': DEVICE,
        'devices': 1
    }
    
    results = {}
    
    # Run DLinear
    print("\n" + "="*70)
    print("RUNNING DLINEAR")
    print("="*70)
    for dataset in datasets:
        try:
            key = f"dlinear_{dataset}"
            results[key] = evaluate_model('dlinear', dataset, DLinear, dlinear_params)
        except Exception as e:
            print(f"ERROR on DLinear {dataset}: {e}")
            import traceback
            traceback.print_exc()
    
    # Run PatchTST
    print("\n" + "="*70)
    print("RUNNING PATCHTST")
    print("="*70)
    for dataset in datasets:
        try:
            key = f"patchtst_{dataset}"
            results[key] = evaluate_model('patchtst', dataset, PatchTST, patchtst_params)
        except Exception as e:
            print(f"ERROR on PatchTST {dataset}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"{'Model':<15} {'Dataset':<10} {'MAE':<10} {'Latency (ms)':<15}")
    print("-"*70)
    
    for key, result in results.items():
        if result:
            model, dataset = key.split('_', 1)
            mae = result["aggregated_metrics"]["MAE"]["mean"]
            latency = result["aggregated_metrics"]["mean_latency_ms"]["mean"]
            print(f"{model:<15} {dataset:<10} {mae:<10.4f} {latency:<15.1f}")
    
    print("\n✓ All experiments complete!")


if __name__ == "__main__":
    main()
