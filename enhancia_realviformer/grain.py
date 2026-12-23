"""AV1 film grain presets (grav1synth format)."""
from __future__ import annotations

from pathlib import Path

DEFAULT_GRAIN_PRESET = "Classic35"
GRAIN_PRESET_DIR = (
    Path(__file__).resolve().parent.parent / "grain_presets" / "grav1synth"
)
# Canonical grav1synth preset names -> unmodified grain table files (MIT).
GRAIN_PRESETS = {
    "Classic35": "Classic35_FJ_8543_VD.txt",
    "Classic35-1": "Classic35_FJ_8553_ET.txt",
    "Classic35-2": "Classic35_KD_5207_Vis3.txt",
    "Classic35-3": "Classic35_KD_5213_Vis3.txt",
    "Modern35": "Modern35_FJ_8543_VD.txt",
    "Modern35-1": "Modern35_FJ_8553_ET.txt",
    "Modern35-2": "Modern35_KD_5207_Vis3.txt",
    "Modern35-3": "Modern35_KD_5213_Vis3.txt",
    "16mm": "16mm_FJ_8543_VD.txt",
    "16mm-1": "16mm_FJ_8553_ET.txt",
    "16mm-2": "16mm_KD_5207_Vis3.txt",
    "16mm-3": "16mm_KD_5213_Vis3.txt",
    "Super8": "Super8.txt",
    "MaxMid": "M_MaxMid.txt",
}
GRAIN_PRESET_LOOKUP = {name.lower(): name for name in GRAIN_PRESETS}
GRAIN_TAGS = ("p", "sY", "sCb", "sCr", "cY", "cCb", "cCr")


def parse_grain_preset(value) -> str | None:
    """Normalize a preset name (case-insensitive) or disable with None/off."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("grain_preset must be a preset name or None")
    raw = value.strip()
    if raw.lower() in ("none", "off", ""):
        return None
    canonical = GRAIN_PRESET_LOOKUP.get(raw.lower())
    if canonical is None:
        choices = ", ".join(GRAIN_PRESETS)
        raise ValueError(
            f"unknown grain preset {value!r}; choose one of: {choices}, None"
        )
    return canonical


def grain_preset_path(name: str, preset_dir: Path | None = None) -> Path:
    if name not in GRAIN_PRESETS:
        raise ValueError(f"Unknown grain preset: {name}")
    root = Path(preset_dir) if preset_dir is not None else GRAIN_PRESET_DIR
    return root / GRAIN_PRESETS[name]


def parse_film_grain_table(path: Path) -> list[dict]:
    """Parse a filmgrn1 table into time segments with their text model lines."""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise RuntimeError(
            f"Could not read film grain preset {path}: {exc}"
        ) from exc
    if not lines or lines[0].strip() != "filmgrn1":
        raise RuntimeError(f"Invalid film grain table header: {path}")
    segments: list[dict] = []
    model: dict[str, str] = {}
    current: dict | None = None
    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("E "):
            toks = line.split()
            if len(toks) < 6:
                raise RuntimeError(f"Malformed table entry in {path}: {line!r}")
            start, end = int(toks[1]), int(toks[2])
            apply_flag, seed, update = int(toks[3]), int(toks[4]), int(toks[5])
            if update:
                model = {}
            current = {
                "start": start,
                "end": end,
                "apply": apply_flag,
                "seed": seed,
                "update": update,
                "lines": dict(model),
            }
            segments.append(current)
        elif current is not None:
            tag = line.split(None, 1)[0]
            if tag in GRAIN_TAGS:
                current["lines"][tag] = line
                if current["update"]:
                    model[tag] = line
    if not segments:
        raise RuntimeError(f"Empty film grain table: {path}")
    return segments


def write_chunk_grain_table(
    preset_name: str,
    chunk_start_frame: int,
    output_path: Path,
    preset_dir: Path | None = None,
) -> int:
    """Write a single-segment steady-state grain table for one chunk.

    grav1synth presets are multi-segment tables sampled over ~10 seconds; when
    applied to a feature film, the final infinite segment is what covers
    essentially the entire runtime.  Resumable chunk encoding starts a fresh
    encoder per chunk, so we use that final steady-state segment for every
    chunk (no time-segment restarts or zero-seed transitions at chunk starts).
    The initial seed advances by the same 3381-frame step SVT-AV1 uses, so the
    grain sequence continues smoothly across chunk boundaries.
    """
    source = grain_preset_path(preset_name, preset_dir)
    segments = parse_film_grain_table(source)
    last = segments[-1]
    if int(last["end"]) < 10**15:
        raise RuntimeError(f"Grain preset {preset_name} has no infinite final segment")
    base_seed = int(segments[0]["seed"]) & 0xFFFF
    if base_seed == 0:
        base_seed = 10956
    seed = base_seed
    for _ in range(max(int(chunk_start_frame), 0)):
        seed = (seed + 3381) & 0xFFFF
        if seed == 0:
            seed = (seed + 7391) & 0xFFFF
    if seed == 0:
        seed = 1
    for tag in GRAIN_TAGS:
        if tag not in last["lines"]:
            raise RuntimeError(f"Grain preset {preset_name} is missing {tag} line")
    text = "\n".join([
        "filmgrn1",
        f"E 0 9223372036854775807 1 {seed} 1",
        *("  " + last["lines"][tag] for tag in GRAIN_TAGS),
    ]) + "\n"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return seed


def grain_table_digest(preset_name: str, preset_dir: Path | None = None) -> str:
    import hashlib

    return hashlib.sha256(
        grain_preset_path(preset_name, preset_dir).read_bytes()
    ).hexdigest()
