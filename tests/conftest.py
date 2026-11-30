import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(script):
    """Import a numbered script (01_..., 06_...) as a module without running its main block."""
    spec = importlib.util.spec_from_file_location(script.replace(".py", "").replace("-", "_"), ROOT / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
