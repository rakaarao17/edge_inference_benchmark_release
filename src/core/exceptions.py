"""Custom exception hierarchy for the benchmark framework.

This module defines a hierarchical exception structure following OWASP security
guidelines and clean architecture principles.
"""

from typing import Any, Dict, Optional


class BenchmarkException(Exception):
    """Base exception for all benchmark-related errors.
    
    Attributes:
        message: Human-readable error description
        details: Additional context (never contains sensitive data)
        error_code: Machine-readable error code
    """
    
    def __init__(
        self,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        error_code: Optional[str] = None
    ) -> None:
        """Initialize exception.
        
        Args:
            message: Error description
            details: Context dictionary (sanitized)
            error_code: Error identifier
        """
        super().__init__(message)
        self.message = message
        self.details = details or {}
        self.error_code = error_code or self.__class__.__name__
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for logging.
        
        Returns:
            Sanitized exception data
        """
        return {
            "error_code": self.error_code,
            "message": self.message,
            "details": self._sanitize_details(self.details),
            "type": self.__class__.__name__
        }
    
    @staticmethod
    def _sanitize_details(details: Dict[str, Any]) -> Dict[str, Any]:
        """Remove sensitive information from details.
        
        Args:
            details: Raw details dictionary
            
        Returns:
            Sanitized dictionary
        """
        sensitive_keys = {'password', 'token', 'api_key', 'secret', 'credential'}
        return {
            k: '***REDACTED***' if any(s in k.lower() for s in sensitive_keys) else v
            for k, v in details.items()
        }


class ConfigurationError(BenchmarkException):
    """Configuration validation or loading errors."""
    pass


class ValidationError(BenchmarkException):
    """Input validation failures."""
    pass


class ModelLoadError(BenchmarkException):
    """Model loading or initialization errors."""
    pass


class DataLoadError(BenchmarkException):
    """Dataset loading or processing errors."""
    pass


class InferenceError(BenchmarkException):
    """Model inference failures."""
    pass


class MetricsError(BenchmarkException):
    """Metrics calculation errors."""
    pass


class ResourceError(BenchmarkException):
    """Resource exhaustion errors (VRAM, memory, disk)."""
    pass


class DependencyError(BenchmarkException):
    """Missing or incompatible dependencies."""
    pass
