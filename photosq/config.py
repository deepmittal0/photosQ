import os
from types import SimpleNamespace
import yaml

_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "default.yaml")

def _ns(data):
    if isinstance(data, dict):
        return SimpleNamespace(**{key: _ns(value) for key, value in data.items()})
    return data

def load(path: str | None = None):
    path = path or os.environ.get("PHOTOSQ_CONFIG", _DEFAULT)
    with open(path, encoding="utf-8") as file:
        config = _ns(yaml.safe_load(file))
    config.paths.db = os.environ.get("PHOTOSQ_DB", config.paths.db)
    return config

CFG = load()
