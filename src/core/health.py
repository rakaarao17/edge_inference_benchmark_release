"""Health check and monitoring endpoints.

Provides HTTP endpoints for health monitoring, readiness checks, and metrics export.
"""

import json
import logging
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict

from ..core.metrics import MetricsCollector

logger = logging.getLogger(__name__)


class HealthCheckHandler(BaseHTTPRequestHandler):
    """HTTP handler for health and metrics endpoints."""
    
    def log_message(self, format: str, *args: Any) -> None:
        """Override to use structured logging."""
        logger.info(f"{self.address_string()} - {format % args}")
    
    def do_GET(self) -> None:
        """Handle GET requests."""
        if self.path == '/health':
            self._health_check()
        elif self.path == '/ready':
            self._readiness_check()
        elif self.path == '/metrics':
            self._export_metrics()
        else:
            self._not_found()
    
    def _health_check(self) -> None:
        """Basic liveness check."""
        health = {
            "status": "healthy",
            "python_version": sys.version,
            "checks": {
                "python": "ok"
            }
        }
        
        self._json_response(200, health)
    
    def _readiness_check(self) -> None:
        """Readiness check (dependencies available)."""
        checks = {}
        
        # Check Python imports
        try:
            import torch
            checks["torch"] = "ok"
            checks["cuda_available"] = torch.cuda.is_available()
        except ImportError:
            checks["torch"] = "missing"
        
        try:
            import transformers
            checks["transformers"] = "ok"
        except ImportError:
            checks["transformers"] = "missing"
        
        # Check data directory
        data_dir = Path("data/raw")
        checks["data_dir"] = "ok" if data_dir.exists() else "missing"
        
        # Check results directory
        results_dir = Path("results")
        checks["results_dir"] = "ok" if results_dir.exists() else "missing"
        
        # Overall status
        all_ok = all(v == "ok" or isinstance(v, bool) for v in checks.values())
        status = "ready" if all_ok else "not_ready"
        
        response = {
            "status": status,
            "checks": checks
        }
        
        status_code = 200 if all_ok else 503
        self._json_response(status_code, response)
    
    def _export_metrics(self) -> None:
        """Export Prometheus metrics."""
        metrics_collector = MetricsCollector()
        prometheus_output = metrics_collector.export_prometheus()
        
        self.send_response(200)
        self.send_header('Content-Type', 'text/plain; version=0.0.4')
        self.end_headers()
        self.wfile.write(prometheus_output.encode('utf-8'))
    
    def _not_found(self) -> None:
        """404 response."""
        self._json_response(404, {"error": "Not Found"})
    
    def _json_response(self, status_code: int, data: Dict[str, Any]) -> None:
        """Send JSON response.
        
        Args:
            status_code: HTTP status code
            data: Response data
        """
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode('utf-8'))


def start_health_server(port: int = 8080) -> None:
    """Start health check server.
    
    Args:
        port: HTTP port to listen on
    """
    server = HTTPServer(('0.0.0.0', port), HealthCheckHandler)
    logger.info(f"Health check server started on port {port}")
    logger.info(f"  GET /health  - Liveness check")
    logger.info(f"  GET /ready   - Readiness check")
    logger.info(f"  GET /metrics - Prometheus metrics")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Health check server stopped")
        server.shutdown()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    start_health_server()
