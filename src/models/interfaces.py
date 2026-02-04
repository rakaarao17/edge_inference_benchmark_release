"""Abstract base classes and interfaces for models.

Implements Strategy pattern for forecasting models with dependency injection support.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol

import numpy as np
import numpy.typing as npt

from ..core.exceptions import InferenceError, ModelLoadError


@dataclass(frozen=True)
class PredictionResult:
    """Immutable prediction result container.
    
    Attributes:
        predictions: Forecasted values
        confidence_intervals: Optional prediction intervals
        metadata: Additional prediction metadata
    """
    predictions: npt.NDArray[np.float64]
    confidence_intervals: Optional[Dict[str, npt.NDArray[np.float64]]] = None
    metadata: Optional[Dict[str, Any]] = None


class IForecaster(Protocol):
    """Forecaster interface (duck typing).
    
    Defines the contract all forecasting models must implement.
    """
    
    def predict(
        self,
        context: npt.NDArray[np.float64],
        prediction_length: int
    ) -> PredictionResult:
        """Generate forecasts.
        
        Args:
            context: Historical time series data
            prediction_length: Number of steps to forecast
            
        Returns:
            Prediction result
        """
        ...
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get model metadata.
        
        Returns:
            Model metadata dictionary
        """
        ...


class BaseForecaster(ABC):
    """Abstract base forecaster implementing Template Method pattern.
    
    Provides common infrastructure for all forecasting models.
    """
    
    def __init__(self, model_name: str, **kwargs: Any) -> None:
        """Initialize forecaster.
        
        Args:
            model_name: Model identifier
            **kwargs: Additional configuration
        """
        self.model_name = model_name
        self.config = kwargs
        self._is_loaded = False
    
    @abstractmethod
    def _load_model(self) -> None:
        """Load model (implementation-specific).
        
        Must be implemented by subclasses to load their specific model.
        
        Raises:
            ModelLoadError: If model loading fails
        """
        pass
    
    @abstractmethod
    def _predict_impl(
        self,
        context: npt.NDArray[np.float64],
        prediction_length: int
    ) -> npt.NDArray[np.float64]:
        """Core prediction logic (implementation-specific).
        
        Args:
            context: Historical time series data
            prediction_length: Forecast horizon
            
        Returns:
            Predictions array
            
        Raises:
            InferenceError: If prediction fails
        """
        pass
    
    def predict(
        self,
        context: npt.NDArray[np.float64],
        prediction_length: int
    ) -> PredictionResult:
        """Generate predictions with error handling.
        
        Template method that handles common logic and delegates to _predict_impl.
        
        Args:
            context: Historical time series
            prediction_length: Number of steps to forecast
            
        Returns:
            Prediction result
            
        Raises:
            InferenceError: If prediction fails
            ModelLoadError: If model not loaded
        """
        # Ensure model is loaded
        if not self._is_loaded:
            try:
                self._load_model()
                self._is_loaded = True
            except Exception as e:
                raise ModelLoadError(
                    f"Failed to load {self.model_name}",
                    {"error": str(e)}
                ) from e
        
        # Validate inputs
        self._validate_inputs(context, prediction_length)
        
        # Perform prediction
        try:
            predictions = self._predict_impl(context, prediction_length)
            return PredictionResult(
                predictions=predictions,
                metadata={"model": self.model_name}
            )
        except Exception as e:
            raise InferenceError(
                f"Prediction failed for {self.model_name}",
                {"error": str(e), "context_shape": context.shape}
            ) from e
    
    def _validate_inputs(
        self,
        context: npt.NDArray[np.float64],
        prediction_length: int
    ) -> None:
        """Validate prediction inputs.
        
        Args:
            context: Context array
            prediction_length: Forecast horizon
            
        Raises:
            InferenceError: If inputs invalid
        """
        if context.size == 0:
            raise InferenceError("Context cannot be empty")
        
        if prediction_length <= 0:
            raise InferenceError(
                "Prediction length must be positive",
                {"prediction_length": prediction_length}
            )
        
        if not np.isfinite(context).all():
            raise InferenceError("Context contains NaN or Inf values")
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get model metadata.
        
        Returns:
            Metadata dictionary
        """
        return {
            "name": self.model_name,
            "is_loaded": self._is_loaded,
            "config": self.config
        }
    
    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(model_name='{self.model_name}')"


class ModelFactory(ABC):
    """Abstract factory for creating forecasting models.
    
    Implements Factory pattern for model instantiation with dependency injection.
    """
    
    _registry: Dict[str, type] = {}
    
    @classmethod
    def register(cls, model_type: str, model_class: type) -> None:
        """Register model class in factory.
        
        Args:
            model_type: Model type identifier
            model_class: Model class to register
        """
        cls._registry[model_type] = model_class
    
    @classmethod
    def create(cls, model_type: str, **kwargs: Any) -> BaseForecaster:
        """Create model instance.
        
        Args:
            model_type: Model type to create
            **kwargs: Model configuration
            
        Returns:
            Forecaster instance
            
        Raises:
            ModelLoadError: If model type not registered
        """
        if model_type not in cls._registry:
            raise ModelLoadError(
                f"Unknown model type: {model_type}",
                {"available_types": list(cls._registry.keys())}
            )
        
        model_class = cls._registry[model_type]
        return model_class(**kwargs)
    
    @classmethod
    def list_models(cls) -> list[str]:
        """List registered model types.
        
        Returns:
            List of model type identifiers
        """
        return list(cls._registry.keys())
