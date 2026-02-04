"""
Baseline models: XGBoost and ARIMA.
These serve as the benchmarks to beat.
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BaseForecaster(ABC):
    """Abstract base class for all forecasters."""
    
    def __init__(self, name: str):
        self.name = name
        self.is_fitted = False
        self.training_time = 0.0
        
    @abstractmethod
    def fit(self, train_data: np.ndarray, **kwargs) -> "BaseForecaster":
        """Fit the model on training data."""
        pass
    
    @abstractmethod
    def predict(self, context: np.ndarray, prediction_length: int) -> np.ndarray:
        """Generate predictions given context."""
        pass
    
    def get_info(self) -> Dict:
        """Return model information."""
        return {
            "name": self.name,
            "is_fitted": self.is_fitted,
            "training_time": self.training_time
        }


class XGBoostForecaster(BaseForecaster):
    """XGBoost-based time series forecaster using lag features."""
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        n_lags: int = 24,
        early_stopping_rounds: int = 10,
        random_state: int = 42
    ):
        """
        Initialize XGBoost forecaster.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Boosting learning rate
            n_lags: Number of lag features to create
            early_stopping_rounds: Early stopping patience
            random_state: Random seed for reproducibility
        """
        super().__init__("XGBoost")
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_lags = n_lags
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        
        self.model = None
        
    def _create_lag_features(
        self,
        data: np.ndarray,
        n_lags: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create lag features for supervised learning.
        
        Args:
            data: 1D array of time series values
            n_lags: Number of lags
            
        Returns:
            Tuple of (X features, y targets)
        """
        n = len(data)
        X = np.zeros((n - n_lags, n_lags))
        y = np.zeros(n - n_lags)
        
        for i in range(n_lags, n):
            X[i - n_lags] = data[i - n_lags:i]
            y[i - n_lags] = data[i]
            
        return X, y
    
    def fit(
        self,
        train_data: np.ndarray,
        val_data: Optional[np.ndarray] = None,
        **kwargs
    ) -> "XGBoostForecaster":
        """
        Fit XGBoost model.
        
        Args:
            train_data: 1D training data array
            val_data: Optional validation data for early stopping
            
        Returns:
            Self
        """
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("XGBoost not installed. Run: pip install xgboost")
        
        logger.info(f"Fitting XGBoost on {len(train_data)} samples...")
        
        start_time = time.time()
        
        # Create features
        X_train, y_train = self._create_lag_features(train_data, self.n_lags)
        
        # Prepare eval set
        eval_set = [(X_train, y_train)]
        if val_data is not None:
            X_val, y_val = self._create_lag_features(val_data, self.n_lags)
            eval_set.append((X_val, y_val))
        
        # Create and fit model
        self.model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            early_stopping_rounds=self.early_stopping_rounds if val_data is not None else None
        )
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        
        self.training_time = time.time() - start_time
        self.is_fitted = True
        
        logger.info(f"XGBoost fitted in {self.training_time:.2f}s")
        
        return self
    
    def predict(
        self,
        context: np.ndarray,
        prediction_length: int
    ) -> np.ndarray:
        """
        Generate recursive predictions.
        
        Args:
            context: Historical context (1D array)
            prediction_length: Number of steps to predict
            
        Returns:
            Predictions array
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        predictions = []
        current_context = context[-self.n_lags:].copy()
        
        for _ in range(prediction_length):
            # Prepare features
            X = current_context.reshape(1, -1)
            
            # Predict next step
            pred = self.model.predict(X)[0]
            predictions.append(pred)
            
            # Update context
            current_context = np.roll(current_context, -1)
            current_context[-1] = pred
        
        return np.array(predictions)


class ARIMAForecaster(BaseForecaster):
    """ARIMA-based time series forecaster."""
    
    def __init__(
        self,
        order: Tuple[int, int, int] = (1, 1, 1),
        seasonal_order: Optional[Tuple[int, int, int, int]] = None,
        auto_arima: bool = True,
        max_p: int = 5,
        max_q: int = 5,
        max_d: int = 2
    ):
        """
        Initialize ARIMA forecaster.
        
        Args:
            order: (p, d, q) order for ARIMA
            seasonal_order: (P, D, Q, s) for SARIMA
            auto_arima: Whether to auto-tune parameters
            max_p: Maximum AR order for auto
            max_q: Maximum MA order for auto
            max_d: Maximum differencing order for auto
        """
        super().__init__("ARIMA")
        
        self.order = order
        self.seasonal_order = seasonal_order
        self.auto_arima = auto_arima
        self.max_p = max_p
        self.max_q = max_q
        self.max_d = max_d
        
        self.model = None
        self.fitted_model = None
        
    def fit(
        self,
        train_data: np.ndarray,
        val_data: Optional[np.ndarray] = None,
        **kwargs
    ) -> "ARIMAForecaster":
        """
        Fit ARIMA model.
        
        Args:
            train_data: 1D training data array
            val_data: Optional validation data (ignored for ARIMA)
            
        Returns:
            Self
        """
        logger.info(f"Fitting ARIMA on {len(train_data)} samples...")
        
        start_time = time.time()
        
        if self.auto_arima:
            try:
                import pmdarima as pm
                
                # Handle pmdarima compatibility with newer scikit-learn versions
                try:
                    self.model = pm.auto_arima(
                        train_data,
                        start_p=0, start_q=0,
                        max_p=self.max_p, max_q=self.max_q,
                        max_d=self.max_d,
                        seasonal=False,
                        trace=False,
                        error_action='ignore',
                        suppress_warnings=True,
                        stepwise=True
                    )
                    self.is_fitted = True
                except TypeError as e:
                    # Fallback if pmdarima has compatibility issues
                    if 'force_all_finite' in str(e):
                        logger.warning(f"pmdarima compatibility issue detected: {e}. Using ARIMA(1,1,1) fallback.")
                        self._fit_statsmodels(train_data)
                        self.is_fitted = True
                        return self
                    raise
                
            except ImportError:
                logger.warning("pmdarima not found, using statsmodels ARIMA")
                self._fit_statsmodels(train_data)
                self.is_fitted = True
        else:
            self._fit_statsmodels(train_data)
            self.is_fitted = True
        
        self.training_time = time.time() - start_time
        
        logger.info(f"ARIMA fitted in {self.training_time:.2f}s")
        
        return self
    
    def _fit_statsmodels(self, train_data: np.ndarray):
        """Fit using statsmodels ARIMA."""
        from statsmodels.tsa.arima.model import ARIMA
        
        model = ARIMA(train_data, order=self.order)
        self.fitted_model = model.fit()
        self.model = self.fitted_model
    
    def predict(
        self,
        context: np.ndarray,
        prediction_length: int
    ) -> np.ndarray:
        """
        Generate predictions.
        
        Args:
            context: Historical context (not used for ARIMA, but kept for API)
            prediction_length: Number of steps to predict
            
        Returns:
            Predictions array
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        # pmdarima models expose predict(n_periods); statsmodels uses forecast(steps)
        if hasattr(self.model, "predict") and "n_periods" in self.model.predict.__code__.co_varnames:
            predictions = self.model.predict(n_periods=prediction_length)
        else:
            predictions = self.fitted_model.forecast(steps=prediction_length)
        
        return np.array(predictions)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Quick test
    np.random.seed(42)
    data = np.cumsum(np.random.randn(200)) + 100
    
    # Test XGBoost
    xgb_model = XGBoostForecaster(n_lags=12)
    xgb_model.fit(data[:160], data[160:180])
    preds = xgb_model.predict(data[:180], prediction_length=20)
    print(f"XGBoost predictions shape: {preds.shape}")
    
    # Test ARIMA
    arima_model = ARIMAForecaster(auto_arima=False)
    arima_model.fit(data[:180])
    preds = arima_model.predict(data[:180], prediction_length=20)
    print(f"ARIMA predictions shape: {preds.shape}")
