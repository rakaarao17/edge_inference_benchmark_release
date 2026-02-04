"""Run coldstart experiments for DLinear and PatchTST."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from neuralforecast.models import DLinear, PatchTST
from neuralforecast.core import NeuralForecast
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import TimeSeriesDataLoader
from src.evaluation import calculate_all_metrics

RESULTS = Path('results/raw/coldstart')
RESULTS.mkdir(parents=True, exist_ok=True)

# Load ETTh1
loader = TimeSeriesDataLoader()
df, metadata = loader.load_etth1()
train_df, val_df, test_df = loader.train_test_split(df)

target = metadata.get('target_column', 'OT')
full_train = train_df[target].values
val_data = val_df[target].values
test_data = test_df[target].values

print("Data loaded:")
print(f"  Train: {len(full_train)}, Val: {len(val_data)}, Test: {len(test_data)}")

scenarios = {
    '100%': 1.0,
    '50%': 0.5,
    '10%': 0.1,
    '1%': 0.01
}

for model_name in ['DLinear', 'PatchTST']:
    print(f"\n{'='*60}")
    print(f"Cold-start: {model_name}")
    print(f"{'='*60}")
    
    results = {
        'model': model_name.lower(),
        'dataset': 'etth1',
        'scenario_results': {}
    }
    
    for scenario_name, ratio in scenarios.items():
        print(f"\n{scenario_name} data ({ratio*100:.0f}%)...")
        
        # Limited training data
        n_train = max(int(len(full_train) * ratio), 10)
        train_limited = full_train[-n_train:]
        
        try:
            # Create dataframe for NeuralForecast
            Y = pd.DataFrame({
                'ds': pd.date_range(start='2016-01-01', periods=len(train_limited) + len(val_data)),
                'y': np.concatenate([train_limited, val_data]),
                'unique_id': 'ETTh1'
            })
            
            # Initialize model
            if model_name == 'DLinear':
                model = DLinear(h=96, input_size=336, n_lags=336)
            else:  # PatchTST
                model = PatchTST(h=96, input_size=336, n_lags=336)
            
            nf = NeuralForecast(models=[model], freq='h')
            nf.fit(Y)
            
            # Test on test_data
            test_maes = []
            for i in range(0, len(test_data) - 96, 96):
                test_window = test_data[:i+96]
                actuals = test_data[i:i+96]
                
                # Predict
                Y_test = pd.DataFrame({
                    'ds': pd.date_range(start='2016-01-01', periods=len(train_limited) + len(val_data) + len(test_window)),
                    'y': np.concatenate([train_limited, val_data, test_window]),
                    'unique_id': 'ETTh1'
                })
                
                forecast = nf.predict(Y_test)
                preds = forecast['DLinear' if model_name == 'DLinear' else 'PatchTST'].values[-96:]
                
                mae = np.mean(np.abs(preds - actuals))
                test_maes.append(mae)
                
                if len(test_maes) >= 3:  # Just 3 test windows
                    break
            
            mean_mae = np.mean(test_maes) if test_maes else 99.0
            results['scenario_results'][scenario_name] = {
                'train_ratio': ratio,
                'train_samples': n_train,
                'mae': mean_mae,
                'n_test_windows': len(test_maes)
            }
            
            print(f"  ✓ MAE: {mean_mae:.4f}")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results['scenario_results'][scenario_name] = {
                'train_ratio': ratio,
                'train_samples': n_train,
                'error': str(e)
            }
    
    # Save results
    out_file = RESULTS / f'coldstart_{model_name.lower()}_etth1.json'
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Saved: {out_file}")
