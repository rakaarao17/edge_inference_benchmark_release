"""
Data loader for time series datasets.
Handles loading, preprocessing, and splitting datasets.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


class TimeSeriesDataLoader:
    """Loads and prepares time series data for benchmarking."""
    
    def __init__(self, config_path: str = "configs/datasets.yaml"):
        """
        Initialize data loader.
        
        Args:
            config_path: Path to dataset configuration file
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
    def _load_config(self) -> dict:
        """Load dataset configuration."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        else:
            logger.warning(f"Config not found at {self.config_path}, using defaults")
            return {}
    
    def load_etth1(
        self,
        data_path: str = "data/raw/ETTh1.csv",
        target_col: str = "OT"
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Load ETTh1 dataset.
        
        Args:
            data_path: Path to CSV file
            target_col: Target column name
            
        Returns:
            Tuple of (DataFrame, metadata dict)
        """
        logger.info(f"Loading ETTh1 from {data_path}")
        
        df = pd.read_csv(data_path)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        
        metadata = {
            "name": "ETTh1",
            "num_series": len(df.columns),
            "length": len(df),
            "frequency": "1H",
            "target_column": target_col,
            "feature_columns": [c for c in df.columns if c != target_col]
        }
        
        logger.info(f"Loaded ETTh1: {metadata['length']} timesteps, {metadata['num_series']} series")
        
        return df, metadata
    
    def load_traffic(
        self,
        data_path: str = "data/raw/traffic.csv"
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Load Traffic dataset.
        
        Args:
            data_path: Path to CSV file
            
        Returns:
            Tuple of (DataFrame, metadata dict)
        """
        logger.info(f"Loading Traffic from {data_path}")
        
        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        
        metadata = {
            "name": "Traffic",
            "num_series": len(df.columns),
            "length": len(df),
            "frequency": "1H",
            "target_column": None,  # All columns are targets
            "feature_columns": list(df.columns)
        }
        
        logger.info(f"Loaded Traffic: {metadata['length']} timesteps, {metadata['num_series']} series")
        
        return df, metadata
    
    def load_weather(
        self,
        data_path: str = "data/raw/weather.csv",
        target_col: str = None
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Load Weather dataset.
        
        Args:
            data_path: Path to CSV file
            target_col: Target column name (default: first station column)
            
        Returns:
            Tuple of (DataFrame, metadata dict)
        """
        logger.info(f"Loading Weather from {data_path}")
        
        df = pd.read_csv(data_path, index_col=0)
        
        # Weather dataset has high sparsity - fill NaN values
        logger.info(f"Weather dataset NaN count: {df.isnull().sum().sum()} values")
        # Zero-fill strategy (ffill/bfill too slow on 65k x 3k sparse matrix)
        df = df.fillna(0)
        logger.info(f"After filling: {df.isnull().sum().sum()} NaN values remain")
        
        # Weather dataset has station_N columns - use first station as target if not specified
        if target_col is None:
            if 'station_0' in df.columns:
                target_col = 'station_0'
            else:
                target_col = df.columns[0]
        
        metadata = {
            "name": "Weather",
            "num_series": len(df.columns),
            "length": len(df),
            "frequency": "10T",
            "target_column": target_col,
            "feature_columns": [c for c in df.columns if c != target_col]
        }
        
        logger.info(f"Loaded Weather: {metadata['length']} timesteps, {metadata['num_series']} series")
        
        return df, metadata
    
    def load_traffic(
        self,
        data_path: str = "data/raw/traffic.csv"
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Load Traffic dataset (road occupancy rates).
        
        Args:
            data_path: Path to CSV file
            
        Returns:
            Tuple of (DataFrame, metadata dict)
        """
        logger.info(f"Loading Traffic from {data_path}")
        
        # Traffic dataset is 862 time series (no header)
        df = pd.read_csv(data_path, header=None)
        
        # Transpose so rows are timesteps, columns are sensors
        df = df.T
        df.columns = [f"sensor_{i}" for i in range(len(df.columns))]
        
        # Create hourly date index
        df.index = pd.date_range(start='2015-01-01', periods=len(df), freq='1H')
        
        metadata = {
            "name": "Traffic",
            "num_series": len(df.columns),
            "length": len(df),
            "frequency": "1H",
            "target_column": "sensor_0",  # Use first sensor as target
            "feature_columns": [f"sensor_{i}" for i in range(1, len(df.columns))]
        }
        
        logger.info(f"Loaded Traffic: {metadata['length']} timesteps, {metadata['num_series']} series")
        
        return df, metadata
    
    def load_exchange(
        self,
        data_path: str = "data/raw/exchange_rate.csv"
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Load Exchange rate dataset.
        
        Args:
            data_path: Path to CSV file
            
        Returns:
            Tuple of (DataFrame, metadata dict)
        """
        logger.info(f"Loading Exchange from {data_path}")
        
        # Exchange dataset may be space or comma delimited
        try:
            df = pd.read_csv(data_path, header=None)
        except:
            df = pd.read_csv(data_path, delim_whitespace=True, header=None)
        
        # Create column names
        df.columns = [f"currency_{i}" for i in range(len(df.columns))]
        
        # Create date index (daily data)
        df.index = pd.date_range(start='1990-01-01', periods=len(df), freq='D')
        
        metadata = {
            "name": "Exchange",
            "num_series": len(df.columns),
            "length": len(df),
            "frequency": "1D",
            "target_column": None,
            "feature_columns": list(df.columns)
        }
        
        logger.info(f"Loaded Exchange: {metadata['length']} timesteps, {metadata['num_series']} series")
        
        return df, metadata
    
    def train_test_split(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            df: Input DataFrame
            train_ratio: Fraction for training
            val_ratio: Fraction for validation
            test_ratio: Fraction for testing
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
        
        logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
        
        return train_df, val_df, test_df
    
    def create_sequences(
        self,
        data: np.ndarray,
        context_length: int,
        prediction_length: int,
        stride: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create input-output sequence pairs for forecasting.
        
        Args:
            data: Input array of shape (T,) or (T, D)
            context_length: Number of historical steps
            prediction_length: Number of steps to predict
            stride: Step size between sequences
            
        Returns:
            Tuple of (inputs, targets) arrays
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            
        T, D = data.shape
        total_length = context_length + prediction_length
        
        n_sequences = (T - total_length) // stride + 1
        
        inputs = np.zeros((n_sequences, context_length, D))
        targets = np.zeros((n_sequences, prediction_length, D))
        
        for i in range(n_sequences):
            start = i * stride
            inputs[i] = data[start:start + context_length]
            targets[i] = data[start + context_length:start + total_length]
        
        return inputs, targets


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    loader = TimeSeriesDataLoader()
    
    # Test loading ETTh1 if available
    try:
        df, meta = loader.load_etth1()
        train, val, test = loader.train_test_split(df)
        print(f"Train shape: {train.shape}")
        print(f"Test shape: {test.shape}")
    except FileNotFoundError:
        print("ETTh1 not found. Run download.py first.")
