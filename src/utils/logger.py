import logging
import logging.config
import os
from pathlib import Path
import yaml
from typing import Optional


def setup_logger(
    config_path: str = "configs/logging.yaml",
    logs_dir: str = "logs",
    default_level: int = logging.INFO,
) -> None:
    """
    Configures structured logging for the application using logging.yaml configuration.
    Ensures logs directory exists before configuring file handlers.
    """
    Path(logs_dir).mkdir(parents=True, exist_ok=True)
    
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logging.config.dictConfig(config)
    else:
        logging.basicConfig(
            level=default_level,
            format="[%(asctime)s] %(levelname)s - %(name)s - %(filename)s:%(lineno)d - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Returns a configured logger instance for a given module.
    """
    setup_logger()
    return logging.getLogger(name or "mlops_platform")


# Default root platform logger
logger = get_logger("mlops_platform")
