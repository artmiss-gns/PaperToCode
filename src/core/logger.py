import logging
import os
from pathlib import Path

# A global flag to ensure we only attach handlers to the root logger once
_LOGGING_CONFIGURED = False

def _setup_root_logger():
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return

    # 1. Get the root logger
    root_logger = logging.getLogger()
    
    # 2. Prevent attaching handlers multiple times if running in notebooks/tests
    if root_logger.handlers:
        _LOGGING_CONFIGURED = True
        return

    # 3. Set global level
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    root_logger.setLevel(getattr(logging, level, logging.INFO))

    # 4. Create standard formatter
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)-8s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S" 
    )

    # 5. Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 6. File Handler
    log_file = os.getenv("LOG_FILE")
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    _LOGGING_CONFIGURED = True

def get_logger(name: str) -> logging.Logger:
    """
    Returns a configured logger for the given module name.
    """
    _setup_root_logger()
    
    # Actually use the module name here!
    # Because we don't set propagate=False, these logs will naturally flow 
    # up to the root logger and use its handlers.
    return logging.getLogger(name)