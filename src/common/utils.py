import os
import random
import numpy as np
import yaml
import joblib

def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility across random, numpy."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def load_yaml(filepath: str) -> dict:
    """Load configuration from a YAML file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_artifact(obj, filepath: str) -> None:
    """Serialize and save an object using joblib."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(obj, filepath)

def load_artifact(filepath: str):
    """Load a serialized object using joblib."""
    return joblib.load(filepath)

