"""
Configuration module for the IOSS Backend Agent.
All configuration values are loaded from environment variables.
"""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class GrafanaConfig:
    """Grafana MCP Server configuration."""
    mcp_url: str
    loki_datasource_uid: str
    prometheus_datasource_uid: str


@dataclass
class ModelConfig:
    """LLM Model configuration."""
    supervisor_model: str
    worker_model: str
    temperature: float


@dataclass
class AppConfig:
    """Main application configuration."""
    grafana: GrafanaConfig
    model: ModelConfig
    log_service_name: str
    log_query_limit: int


def load_config() -> AppConfig:
    """
    Load configuration from environment variables.
    
    Required environment variables:
        - GRAFANA_MCP_URL: URL for the Grafana MCP server SSE endpoint
        - LOKI_DATASOURCE_UID: Datasource UID for Loki in Grafana
        - PROMETHEUS_DATASOURCE_UID: Datasource UID for Prometheus in Grafana
    
    Optional environment variables:
        - SUPERVISOR_MODEL: Model name for supervisor (default: gemini-2.5-flash)
        - WORKER_MODEL: Model name for workers (default: gemini-2.0-flash)
        - MODEL_TEMPERATURE: Temperature for LLM (default: 0)
        - LOG_SERVICE_NAME: Service name to query logs for (default: sample-logger)
        - LOG_QUERY_LIMIT: Default limit for log queries (default: 5)
    """
    # Validate required environment variables
    required_vars = [
        "GRAFANA_MCP_URL",
        "LOKI_DATASOURCE_UID", 
        "PROMETHEUS_DATASOURCE_UID"
    ]
    
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing_vars)}\n"
            f"Please set them before running the application.\n"
            f"Example:\n"
            f"  export GRAFANA_MCP_URL='http://192.168.49.2:30080/sse'\n"
            f"  export LOKI_DATASOURCE_UID='your-loki-uid'\n"
            f"  export PROMETHEUS_DATASOURCE_UID='your-prometheus-uid'"
        )
    
    grafana_config = GrafanaConfig(
        mcp_url=os.getenv("GRAFANA_MCP_URL"),
        loki_datasource_uid=os.getenv("LOKI_DATASOURCE_UID"),
        prometheus_datasource_uid=os.getenv("PROMETHEUS_DATASOURCE_UID"),
    )
    
    model_config = ModelConfig(
        supervisor_model=os.getenv("SUPERVISOR_MODEL", "gemini-2.5-flash"),
        worker_model=os.getenv("WORKER_MODEL", "gemini-2.0-flash"),
        temperature=float(os.getenv("MODEL_TEMPERATURE", "0")),
    )
    
    return AppConfig(
        grafana=grafana_config,
        model=model_config,
        log_service_name=os.getenv("LOG_SERVICE_NAME", "python-log-service"),
        log_query_limit=int(os.getenv("LOG_QUERY_LIMIT", "5")),
    )


# Singleton config instance - loaded on import
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Get the application configuration (lazy-loaded singleton)."""
    global _config
    if _config is None:
        _config = load_config()
    return _config

