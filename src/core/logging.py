"""Structured logging infrastructure with JSON support.

Implements enterprise-grade logging with correlation IDs, structured output,
and sensitive data redaction.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging.
    
    Outputs logs as JSON with consistent schema for log aggregation systems.
    """
    
    SENSITIVE_FIELDS = {'password', 'token', 'api_key', 'secret', 'credential', 'auth'}
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON.
        
        Args:
            record: Log record to format
            
        Returns:
            JSON string
        """
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Add correlation ID if present
        if hasattr(record, 'correlation_id'):
            log_data["correlation_id"] = record.correlation_id
        
        # Add extra fields (sanitized)
        if hasattr(record, 'extra'):
            log_data["extra"] = self._sanitize(record.extra)
        
        # Add exception info
        if record.exc_info:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": self.formatException(record.exc_info)
            }
        
        return json.dumps(log_data, default=str)
    
    def _sanitize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Redact sensitive information.
        
        Args:
            data: Dictionary to sanitize
            
        Returns:
            Sanitized dictionary
        """
        if not isinstance(data, dict):
            return data
        
        return {
            k: '***REDACTED***' if any(s in k.lower() for s in self.SENSITIVE_FIELDS) else v
            for k, v in data.items()
        }


class CorrelationAdapter(logging.LoggerAdapter):
    """Logger adapter that adds correlation IDs to logs.
    
    Enables distributed tracing across function calls.
    """
    
    def process(self, msg: str, kwargs: Dict[str, Any]) -> tuple:
        """Add correlation ID to log record.
        
        Args:
            msg: Log message
            kwargs: Log keyword arguments
            
        Returns:
            Processed (message, kwargs) tuple
        """
        extra = kwargs.get('extra', {})
        if 'correlation_id' not in extra:
            extra['correlation_id'] = self.extra.get('correlation_id', str(uuid4()))
        kwargs['extra'] = extra
        return msg, kwargs


def setup_logging(
    log_level: str = "INFO",
    log_dir: Path = Path("logs"),
    enable_json: bool = True,
    enable_console: bool = True
) -> None:
    """Configure application-wide logging.
    
    Args:
        log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        enable_json: Use JSON formatting for file logs
        enable_console: Enable console logging
    """
    # Create log directory
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))
    
    # Remove existing handlers
    root_logger.handlers.clear()
    
    # File handler with JSON formatting
    if enable_json:
        file_handler = logging.FileHandler(
            log_dir / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            encoding='utf-8'
        )
        file_handler.setFormatter(StructuredFormatter())
        root_logger.addHandler(file_handler)
    
    # Console handler with human-readable formatting
    if enable_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_format = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_format)
        root_logger.addHandler(console_handler)
    
    # Set third-party loggers to WARNING to reduce noise
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def get_logger(name: str, correlation_id: Optional[str] = None) -> logging.Logger:
    """Get logger instance with optional correlation ID.
    
    Args:
        name: Logger name (typically __name__)
        correlation_id: Optional correlation ID for tracing
        
    Returns:
        Logger instance (with adapter if correlation_id provided)
    """
    logger = logging.getLogger(name)
    
    if correlation_id:
        return CorrelationAdapter(logger, {'correlation_id': correlation_id})
    
    return logger
