"""
Foundation models: Chronos, Moirai.
Zero-shot time series forecasting models.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from .baselines import BaseForecaster
from .memory_utils import MemoryTracker, clear_gpu_memory

logger = logging.getLogger(__name__)


class ChronosForecaster(BaseForecaster):
    """Amazon Chronos time series foundation model."""
    
    def __init__(
        self,
        model_size: str = "tiny",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        context_length: int = 512
    ):
        """
        Initialize Chronos forecaster.
        
        Args:
            model_size: One of "tiny", "mini", "small", "base", "large"
            device: "cuda" or "cpu"
            dtype: Torch dtype for inference
            context_length: Maximum context length
        """
        super().__init__(f"Chronos-{model_size.capitalize()}")
        
        self.model_size = model_size
        self.device = device
        self.dtype = dtype
        self.context_length = context_length
        
        self.model = None
        self.pipeline = None
        
        # Model IDs
        self.model_ids = {
            "tiny": "amazon/chronos-t5-tiny",
            "mini": "amazon/chronos-t5-mini",
            "small": "amazon/chronos-t5-small",
            "base": "amazon/chronos-t5-base",
            "large": "amazon/chronos-t5-large"
        }
        
    def load_model(self) -> "ChronosForecaster":
        """
        Load the Chronos model.
        
        Returns:
            Self
        """
        try:
            from chronos import ChronosPipeline
        except ImportError:
            raise ImportError(
                "Chronos not installed. Run: pip install chronos-forecasting"
            )
        
        model_id = self.model_ids[self.model_size]
        logger.info(f"Loading Chronos model: {model_id}")
        
        with MemoryTracker() as tracker:
            self.pipeline = ChronosPipeline.from_pretrained(
                model_id,
                device_map=self.device,
                torch_dtype=self.dtype
            )
        
        logger.info(f"Chronos loaded. VRAM used: {tracker.peak_gpu_memory_gb:.2f} GB")
        
        self.is_fitted = True  # No fitting needed for zero-shot
        
        return self
    
    def fit(self, train_data: np.ndarray, **kwargs) -> "ChronosForecaster":
        """
        For API compatibility. Chronos is zero-shot, no fitting needed.
        Just loads the model if not already loaded.
        """
        if self.pipeline is None:
            self.load_model()
        return self
    
    def predict(
        self,
        context: np.ndarray,
        prediction_length: int,
        num_samples: int = 20
    ) -> np.ndarray:
        """
        Generate predictions using Chronos.
        
        Args:
            context: Historical context (1D array)
            prediction_length: Number of steps to predict
            num_samples: Number of prediction samples (for uncertainty)
            
        Returns:
            Predictions array of shape (prediction_length,)
        """
        if self.pipeline is None:
            raise RuntimeError("Model not loaded. Call load_model() or fit() first.")
        
        # Truncate context if needed
        if len(context) > self.context_length:
            context = context[-self.context_length:]
        
        # Convert to tensor - Chronos expects a list of tensors or a 2D tensor
        context_tensor = torch.tensor(context, dtype=torch.float32).unsqueeze(0)
        
        # Generate predictions
        with torch.no_grad():
            forecast = self.pipeline.predict(
                context_tensor,
                prediction_length,
                num_samples=num_samples
            )
        
        # forecast shape: (batch_size, num_samples, prediction_length)
        # Get median across samples for point forecast
        forecast_np = forecast.numpy()
        
        if forecast_np.ndim == 3:
            # Shape: (1, num_samples, prediction_length) -> median over samples
            predictions = np.median(forecast_np[0], axis=0)
        elif forecast_np.ndim == 2:
            # Shape: (num_samples, prediction_length) -> median over samples
            predictions = np.median(forecast_np, axis=0)
        else:
            # Shape: (prediction_length,) -> already flat
            predictions = forecast_np.flatten()
        
        return predictions[:prediction_length]


class MoiraiForecaster(BaseForecaster):
    """Salesforce Moirai foundation model using GluonTS API."""
    
    def __init__(
        self,
        model_size: str = "small",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        context_length: int = 512,
        prediction_length: int = 96
    ):
        """
        Initialize Moirai forecaster.
        
        Args:
            model_size: One of "small", "base", "large"
            device: "cuda" or "cpu"
            dtype: Torch dtype for inference
            context_length: Maximum context length
            prediction_length: Forecast horizon
        """
        super().__init__(f"Moirai-{model_size.capitalize()}")
        
        self.model_size = model_size
        self.device = device
        self.dtype = dtype
        self.context_length = context_length
        self.prediction_length = prediction_length
        
        self.model = None
        self.predictor = None
        
        # Model IDs
        self.model_ids = {
            "small": "Salesforce/moirai-1.0-R-small",
            "base": "Salesforce/moirai-1.0-R-base",
            "large": "Salesforce/moirai-1.0-R-large"
        }
        
    def load_model(self) -> "MoiraiForecaster":
        """
        Load the Moirai model using the GluonTS API.
        
        Returns:
            Self
        """
        model_id = self.model_ids[self.model_size]
        logger.info(f"Loading Moirai model: {model_id}")
        
        try:
            from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
        except ImportError:
            raise ImportError(
                "uni2ts not installed. Run: pip install uni2ts"
            )
        
        with MemoryTracker() as tracker:
            # Load Moirai module
            module = MoiraiModule.from_pretrained(model_id)
            
            # Create forecaster with GluonTS API
            self.model = MoiraiForecast(
                module=module,
                prediction_length=self.prediction_length,
                context_length=self.context_length,
                patch_size="auto",  # Let Moirai choose optimal patch size
                num_samples=100,
                target_dim=1,  # Univariate forecasting
                feat_dynamic_real_dim=0,
                past_feat_dynamic_real_dim=0
            )
            
            # Move to device if CUDA
            if self.device == "cuda":
                self.model = self.model.to(self.device)
            
            # Create predictor
            self.predictor = self.model.create_predictor(batch_size=1)
        
        logger.info(f"Moirai loaded. VRAM used: {tracker.peak_gpu_memory_gb:.2f} GB")
        
        self.is_fitted = True
        
        return self
    
    def fit(self, train_data: np.ndarray, **kwargs) -> "MoiraiForecaster":
        """For API compatibility. Moirai is zero-shot."""
        if self.model is None:
            self.load_model()
        return self
    
    def predict(
        self,
        context: np.ndarray,
        prediction_length: int
    ) -> np.ndarray:
        """
        Generate predictions using Moirai with GluonTS API.
        
        Args:
            context: Historical context (1D array)
            prediction_length: Number of steps to predict
            
        Returns:
            Predictions array
        """
        if self.predictor is None:
            raise RuntimeError("Model not loaded. Call load_model() or fit() first.")
        
        import pandas as pd
        from gluonts.dataset.common import ListDataset
        
        # Truncate context if needed
        if len(context) > self.context_length:
            context = context[-self.context_length:]
        
        # Create GluonTS ListDataset - simpler and more reliable
        start_date = pd.Timestamp('2020-01-01')
        ds = ListDataset(
            [{'start': start_date, 'target': context}],
            freq='h'
        )
        
        # Generate forecast using predictor
        forecasts = list(self.predictor.predict(ds))
        
        # Extract median prediction from first forecast
        predictions = forecasts[0].median
        
        return predictions[:prediction_length]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test Chronos-Tiny
    print("\n--- Testing Chronos-Tiny ---")
    try:
        chronos = ChronosForecaster(model_size="tiny", device="cpu")
        chronos.load_model()
        
        data = np.sin(np.linspace(0, 20, 200)) + np.random.randn(200) * 0.1
        preds = chronos.predict(data, prediction_length=24)
        print(f"Chronos predictions shape: {preds.shape}")
    except Exception as e:
        print(f"Chronos test failed: {e}")
