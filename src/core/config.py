"""Configuration management with validation and type safety.

Implements immutable configuration using dataclasses with comprehensive validation.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .exceptions import ConfigurationError, ValidationError


@dataclass(frozen=True)
class HardwareConfig:
    """Hardware specification configuration.
    
    Attributes:
        gpu_name: GPU model name
        vram_gb: VRAM capacity in GB
        cuda_version: CUDA version string
        cpu_name: CPU model name
        ram_gb: System RAM in GB
        os: Operating system
    """
    gpu_name: str
    vram_gb: float
    cuda_version: str
    cpu_name: str = "Unknown"
    ram_gb: int = 32
    os: str = "Linux"
    
    def __post_init__(self) -> None:
        """Validate hardware configuration."""
        if self.vram_gb <= 0:
            raise ValidationError("VRAM must be positive", {"vram_gb": self.vram_gb})
        if self.ram_gb <= 0:
            raise ValidationError("RAM must be positive", {"ram_gb": self.ram_gb})


@dataclass(frozen=True)
class ModelConfig:
    """Model configuration.
    
    Attributes:
        name: Model identifier
        type: Model type (baseline/foundation)
        size: Model size variant
        huggingface_id: HuggingFace model ID
        parameters: Number of parameters
        precision: Model precision (fp16/fp32/int4)
        device: Compute device
    """
    name: str
    type: str
    size: Optional[str] = None
    huggingface_id: Optional[str] = None
    parameters: Optional[int] = None
    precision: str = "fp16"
    device: str = "cuda"
    
    def __post_init__(self) -> None:
        """Validate model configuration."""
        if self.type not in {"baseline", "foundation"}:
            raise ValidationError(
                "Invalid model type",
                {"type": self.type, "allowed": ["baseline", "foundation"]}
            )
        if self.precision not in {"fp16", "fp32", "int4", "int8"}:
            raise ValidationError(
                "Invalid precision",
                {"precision": self.precision, "allowed": ["fp16", "fp32", "int4", "int8"]}
            )


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset configuration.
    
    Attributes:
        name: Dataset identifier
        path: Path to dataset file
        frequency: Time series frequency
        num_series: Number of time series
        target_column: Target column name
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
    """
    name: str
    path: Path
    frequency: str
    num_series: int
    target_column: Optional[str] = None
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    
    def __post_init__(self) -> None:
        """Validate dataset configuration."""
        if not 0 < self.train_ratio < 1:
            raise ValidationError("train_ratio must be in (0, 1)", {"train_ratio": self.train_ratio})
        if not 0 < self.val_ratio < 1:
            raise ValidationError("val_ratio must be in (0, 1)", {"val_ratio": self.val_ratio})
        if self.train_ratio + self.val_ratio >= 1:
            raise ValidationError(
                "train_ratio + val_ratio must be < 1",
                {"train_ratio": self.train_ratio, "val_ratio": self.val_ratio}
            )


@dataclass(frozen=True)
class ExperimentConfig:
    """Experiment configuration.
    
    Attributes:
        context_length: Input context window
        prediction_length: Forecast horizon
        num_runs: Number of evaluation runs
        warmup_runs: Number of warmup iterations
        batch_size: Batch size for inference
        enable_quantization: Use model quantization
    """
    context_length: int = 512
    prediction_length: int = 96
    num_runs: int = 5
    warmup_runs: int = 3
    batch_size: int = 1
    enable_quantization: bool = False
    
    def __post_init__(self) -> None:
        """Validate experiment configuration."""
        if self.context_length <= 0:
            raise ValidationError("context_length must be positive")
        if self.prediction_length <= 0:
            raise ValidationError("prediction_length must be positive")
        if self.num_runs <= 0:
            raise ValidationError("num_runs must be positive")


@dataclass(frozen=True)
class Config:
    """Master configuration container.
    
    Attributes:
        hardware: Hardware configuration
        models: Model configurations
        datasets: Dataset configurations
        experiment: Experiment configuration
        output_dir: Results output directory
        log_level: Logging level
    """
    hardware: HardwareConfig
    models: Dict[str, ModelConfig]
    datasets: Dict[str, DatasetConfig]
    experiment: ExperimentConfig
    output_dir: Path = Path("results")
    log_level: str = "INFO"
    
    def __post_init__(self) -> None:
        """Validate master configuration."""
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValidationError("Invalid log_level", {"log_level": self.log_level})


class ConfigLoader:
    """Load and validate configuration from YAML files.
    
    Implements the Builder pattern for complex configuration assembly.
    """
    
    def __init__(self, config_dir: Path = Path("configs")) -> None:
        """Initialize loader.
        
        Args:
            config_dir: Directory containing config files
        """
        self.config_dir = config_dir
        self._validate_config_dir()
    
    def _validate_config_dir(self) -> None:
        """Validate config directory exists."""
        if not self.config_dir.exists():
            raise ConfigurationError(
                "Config directory not found",
                {"path": str(self.config_dir)}
            )
    
    def load(self) -> Config:
        """Load complete configuration.
        
        Returns:
            Validated Config instance
            
        Raises:
            ConfigurationError: If loading fails
        """
        try:
            hardware = self._load_hardware()
            models = self._load_models()
            datasets = self._load_datasets()
            experiment = self._load_experiment()
            
            return Config(
                hardware=hardware,
                models=models,
                datasets=datasets,
                experiment=experiment
            )
        except Exception as e:
            raise ConfigurationError(
                "Failed to load configuration",
                {"error": str(e)}
            ) from e
    
    def _load_yaml(self, filename: str) -> Dict[str, Any]:
        """Load YAML file safely.
        
        Args:
            filename: YAML filename
            
        Returns:
            Parsed YAML data
            
        Raises:
            ConfigurationError: If file not found or invalid
        """
        path = self.config_dir / filename
        if not path.exists():
            raise ConfigurationError(
                f"Config file not found: {filename}",
                {"path": str(path)}
            )
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            return data or {}
        except yaml.YAMLError as e:
            raise ConfigurationError(
                f"Invalid YAML in {filename}",
                {"error": str(e)}
            ) from e
    
    def _load_hardware(self) -> HardwareConfig:
        """Load hardware configuration."""
        data = self._load_yaml("hardware.yaml")
        return HardwareConfig(**data)
    
    def _load_models(self) -> Dict[str, ModelConfig]:
        """Load model configurations."""
        data = self._load_yaml("models.yaml")
        return {
            name: ModelConfig(name=name, **config)
            for name, config in data.items()
        }
    
    def _load_datasets(self) -> Dict[str, DatasetConfig]:
        """Load dataset configurations."""
        data = self._load_yaml("datasets.yaml")
        return {
            name: DatasetConfig(
                name=name,
                path=Path(config["path"]),
                **{k: v for k, v in config.items() if k != "path"}
            )
            for name, config in data.items()
        }
    
    def _load_experiment(self) -> ExperimentConfig:
        """Load experiment configuration from environment or defaults."""
        return ExperimentConfig(
            context_length=int(os.getenv("CONTEXT_LENGTH", "512")),
            prediction_length=int(os.getenv("PREDICTION_LENGTH", "96")),
            num_runs=int(os.getenv("NUM_RUNS", "5")),
            warmup_runs=int(os.getenv("WARMUP_RUNS", "3")),
            batch_size=int(os.getenv("BATCH_SIZE", "1")),
            enable_quantization=os.getenv("ENABLE_QUANTIZATION", "false").lower() == "true"
        )
