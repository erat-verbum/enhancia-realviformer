"""Validation and resolution of job submissions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .errors import ValidationError
from .grain import DEFAULT_GRAIN_PRESET, parse_grain_preset
from .media import INPUT_PIXELS, MODE_SCALE

_ALLOWED_TOP_LEVEL = {"input", "output", "options"}
_OPTION_KEYS = {"mode", "grain_preset", "input_pixels"}


@dataclass(frozen=True)
class JobOptions:
    mode: str = "4x-3x"
    grain_preset: str | None = DEFAULT_GRAIN_PRESET
    input_pixels: str = "native"


@dataclass(frozen=True)
class ResolvedJob:
    parameters: dict
    input_path: Path
    output_path: Path
    options: JobOptions


def _absolute_path(value, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{label} must be a non-empty absolute path")
    if "\x00" in value:
        raise ValidationError(f"{label} must not contain NUL bytes")
    path = Path(value)
    if not path.is_absolute():
        raise ValidationError(f"{label} must be an absolute path")
    return path


def _resolve_path(path: Path, label: str) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValidationError(f"{label} is not a valid path: {path}") from exc


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_options(raw) -> JobOptions:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValidationError("options must be an object")
    unknown = set(raw) - _OPTION_KEYS
    if unknown:
        raise ValidationError(f"unknown option(s): {', '.join(sorted(unknown))}")

    mode = raw.get("mode", "4x-3x")
    if not isinstance(mode, str) or mode not in MODE_SCALE:
        choices = ", ".join(sorted(MODE_SCALE))
        raise ValidationError(f"option mode must be one of: {choices}")

    grain_raw = raw.get("grain_preset", DEFAULT_GRAIN_PRESET)
    try:
        grain_preset = parse_grain_preset(grain_raw)
    except ValueError as exc:
        raise ValidationError(f"option grain_preset: {exc}") from exc

    input_pixels = raw.get("input_pixels", "native")
    if not isinstance(input_pixels, str) or input_pixels not in INPUT_PIXELS:
        choices = ", ".join(INPUT_PIXELS)
        raise ValidationError(f"option input_pixels must be one of: {choices}")

    return JobOptions(
        mode=mode,
        grain_preset=grain_preset,
        input_pixels=input_pixels,
    )


def resolve_submission(
    parameters: dict, config: Config, *, check_existing: bool = True
) -> ResolvedJob:
    if not isinstance(parameters, dict):
        raise ValidationError("job parameters must be an object")
    unknown = set(parameters) - _ALLOWED_TOP_LEVEL
    if unknown:
        raise ValidationError(f"unknown field(s): {', '.join(sorted(unknown))}")
    if "input" not in parameters:
        raise ValidationError("input is required")

    input_raw = _absolute_path(parameters["input"], "input")
    input_root = Path(config.input_dir).resolve()
    input_path = _resolve_path(input_raw, "input")
    if not _within(input_path, input_root):
        raise ValidationError(f"input must be under {input_root}")
    if not input_path.is_file():
        raise ValidationError(f"input file not found: {input_raw}")
    if input_path.suffix.lower() != ".mkv":
        raise ValidationError("input must be an .mkv file")

    options = validate_options(parameters.get("options"))

    output_root = Path(config.output_dir).resolve()
    if "output" in parameters:
        output_raw = _absolute_path(parameters["output"], "output")
    else:
        output_raw = output_root / f"{input_raw.stem} - Upscaled.mkv"
    if output_raw.suffix.lower() != ".mkv":
        raise ValidationError("output must be an .mkv file")
    output_path = _resolve_path(output_raw, "output")
    if not _within(output_path, output_root) or output_path == output_root:
        raise ValidationError(f"output must be under {output_root}")

    if output_raw.is_symlink() and not output_raw.exists():
        raise ValidationError(f"output already exists: {output_raw}")
    if check_existing and (
        output_raw.exists()
        or output_raw.is_symlink()
        or output_path.exists()
        or output_path.is_symlink()
    ):
        raise ValidationError(f"output already exists: {output_raw}")
    return ResolvedJob(
        parameters=parameters,
        input_path=input_path,
        output_path=output_path,
        options=options,
    )
