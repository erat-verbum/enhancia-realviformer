"""Worker package for enhancia-realviformer."""

__version__ = "0.2.1"

# Keep all regenerated caches in one predictable location (the container points
# REALVIFORMER_CACHE_DIR at the persistent /state volume).
import os as _os
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parent.parent
_CACHE_DIR = _Path(_os.getenv("REALVIFORMER_CACHE_DIR", str(_ROOT / ".cache")))
_os.environ.setdefault("TRITON_CACHE_DIR", str(_CACHE_DIR / "triton"))
_os.environ.setdefault("TORCH_HOME", str(_CACHE_DIR / "torch"))
_os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE_DIR / "inductor"))
_os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_DIR))
_os.environ.setdefault("HF_HOME", str(_CACHE_DIR / "huggingface"))
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
