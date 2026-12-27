"""
common.py  -  small helpers shared by the scripts: logging and safe JSON files.
"""

import json
import logging
import sys
from pathlib import Path

import config


def get_logger(name):
    """A logger that prints to the screen and also writes to logs/learning_ways.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False

    try:  # stop odd characters in paper titles from crashing a Windows console
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console)

    try:
        Path(config.LOGS).mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s"))
        logger.addHandler(file_handler)
    except OSError:
        pass  # logging to a file is a bonus; never stop the work because of it
    return logger


def load_json(path, default=None):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(data, path):
    """Write to a temporary file first, then swap it in, so a crash cannot corrupt the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)