"""Runtime locations and worker configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "weights" / "weights.pth"
DEFAULT_GRAIN_DIR = PROJECT_ROOT / "grain_presets" / "grav1synth"


def _env_path(name: str, default: str | os.PathLike) -> Path:
    return Path(os.getenv(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


@dataclass(frozen=True)
class Config:
    input_dir: Path = field(
        default_factory=lambda: _env_path("WORKER_INPUT_DIR", "/input")
    )
    output_dir: Path = field(
        default_factory=lambda: _env_path("WORKER_OUTPUT_DIR", "/output")
    )
    state_dir: Path = field(
        default_factory=lambda: _env_path("WORKER_STATE_DIR", "/state")
    )
    host: str = field(default_factory=lambda: os.getenv("WORKER_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("WORKER_PORT", "8080")))

    weights_path: Path = field(
        default_factory=lambda: _env_path(
            "REALVIFORMER_WEIGHTS", DEFAULT_WEIGHTS_PATH
        )
    )
    grain_dir: Path = field(
        default_factory=lambda: _env_path("REALVIFORMER_GRAIN_DIR", DEFAULT_GRAIN_DIR)
    )
    cache_dir: Path = field(
        default_factory=lambda: _env_path(
            "REALVIFORMER_CACHE_DIR", PROJECT_ROOT / ".cache"
        )
    )
    device: str = field(
        default_factory=lambda: os.getenv("REALVIFORMER_DEVICE", "cuda:0")
    )
    chunk_seconds: float = field(
        default_factory=lambda: float(os.getenv("REALVIFORMER_CHUNK_SECONDS", "600"))
    )
    lead_in_frames: int = field(
        default_factory=lambda: int(os.getenv("REALVIFORMER_LEAD_IN_FRAMES", "128"))
    )
    fp16: bool = field(
        default_factory=lambda: _env_bool("REALVIFORMER_FP16", True)
    )
    compile_step: bool = field(
        default_factory=lambda: _env_bool("REALVIFORMER_COMPILE_STEP", True)
    )
    compile_mode: str = field(
        default_factory=lambda: os.getenv("REALVIFORMER_COMPILE_MODE", "auto")
    )
    cuda_graph: bool = field(
        default_factory=lambda: _env_bool("REALVIFORMER_CUDA_GRAPH", True)
    )
    spynet_compile: bool = field(
        default_factory=lambda: _env_bool("REALVIFORMER_SPYNET_COMPILE", True)
    )


def checkpoint_dir_for(config: Config, job_id: str) -> Path:
    return Path(config.state_dir) / "checkpoints" / job_id


def work_dir_for(config: Config, job_id: str) -> Path:
    return Path(config.state_dir) / "work" / job_id


def ensure_runtime_dirs(config: Config) -> None:
    for path in (config.state_dir, config.output_dir, config.cache_dir):
        Path(path).mkdir(parents=True, exist_ok=True)
