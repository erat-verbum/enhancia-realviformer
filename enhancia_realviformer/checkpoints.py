"""Resumable chunk manifest, completed chunks and inference state."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
from pathlib import Path

from .utils import remove_path, write_json_atomic


def chunk_filename(index: int) -> str:
    return f"chunk_{index:05d}.mkv"


def manifest_path(checkpoint_dir: Path) -> Path:
    return Path(checkpoint_dir) / "manifest.json"


def state_path(checkpoint_dir: Path) -> Path:
    return Path(checkpoint_dir) / "state.pt"


def _clear_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in list(path.iterdir()):
        remove_path(child)


def _clean_grain_and_temp_files(directory: Path) -> None:
    directory = Path(directory)
    if not directory.is_dir():
        return
    for pattern in (".grain_chunk_*.tbl", "*.tmp", "*.partial.mkv"):
        for path in directory.glob(pattern):
            with contextlib.suppress(FileNotFoundError):
                path.unlink()


def prepare_checkpoints(
    checkpoint_dir: Path,
    work_dir: Path,
    identity: dict,
    restart: bool = False,
) -> tuple[dict, Path]:
    """Load/resume or create a persistent chunk checkpoint directory.

    Work files are always transient and discarded.  A saved manifest must match
    the current immutable identity; an invalid trailing chunk entry causes that
    chunk and everything after it to be discarded and recomputed.
    """
    checkpoint_dir = Path(checkpoint_dir)
    work_dir = Path(work_dir)
    if restart:
        remove_path(checkpoint_dir)
        remove_path(work_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    _clear_dir(work_dir)
    _clean_grain_and_temp_files(checkpoint_dir)
    mpath = manifest_path(checkpoint_dir)

    if mpath.exists():
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Resume manifest is unreadable: {mpath} ({exc})"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"Resume manifest is invalid: {mpath}")
        for key, value in identity.items():
            if data.get(key) != value:
                raise RuntimeError(
                    f"Cannot resume {checkpoint_dir}: saved {key}={data.get(key)!r} "
                    f"does not match current {key}={value!r}. "
                    "Remove the work directory or restart the job to discard "
                    "saved chunks."
                )
        chunks = data.get("chunks", [])
        if not isinstance(chunks, list):
            raise RuntimeError(f"Resume manifest is invalid: chunks must be a list ({mpath})")
        valid: list[dict] = []
        valid_names: set[str] = set()
        expected_start = 0
        for idx, entry in enumerate(chunks):
            if not isinstance(entry, dict):
                break
            file_name = entry.get("file")
            frames = entry.get("frames")
            ok = (
                file_name == chunk_filename(idx)
                and entry.get("index") == idx
                and entry.get("start") == expected_start
                and isinstance(frames, int)
                and not isinstance(frames, bool)
                and frames > 0
                and entry.get("end") == expected_start + frames
                and isinstance(entry.get("size"), int)
                and not isinstance(entry.get("size"), bool)
            )
            path = checkpoint_dir / str(file_name)
            if not ok or not path.is_file() or path.stat().st_size != entry["size"]:
                break
            valid.append(dict(entry))
            valid_names.add(file_name)
            expected_start = int(entry["end"])
        truncated = len(valid) != len(chunks)
        changed = truncated
        if truncated:
            data["chunks"] = valid
            data["source_complete"] = False
        expected_total = valid[-1]["end"] if valid else 0
        if data.get("total_frames") != expected_total:
            data["total_frames"] = expected_total
            changed = True
        if data.get("source_complete") and not valid:
            data["source_complete"] = False
            changed = True
        data.setdefault("chunks", valid)
        data.setdefault("source_complete", False)
        data.setdefault("total_frames", expected_total)
        # Keep a state snapshot only when it belongs to the last valid chunk.
        spath = state_path(checkpoint_dir)
        saved_state = data.get("state")
        if (
            not spath.is_file()
            or not isinstance(saved_state, dict)
            or saved_state.get("file") != spath.name
            or saved_state.get("frame") != data["total_frames"]
        ):
            with contextlib.suppress(FileNotFoundError):
                spath.unlink()
            if "state" in data:
                data.pop("state", None)
                changed = True
        # Remove unreferenced chunks and stale temporary files.
        for path in checkpoint_dir.glob("chunk_*.mkv"):
            if path.name not in valid_names:
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
        for pattern in ("state.pt.tmp", "state.pt.*.tmp"):
            for path in checkpoint_dir.glob(pattern):
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
        if changed:
            write_json_atomic(mpath, data)
        return data, mpath

    # Fresh checkpoint directory: discard any crash leftovers.
    _clear_dir(checkpoint_dir)
    _clean_grain_and_temp_files(checkpoint_dir)
    data = dict(identity)
    data.update({
        "version": 1,
        "chunks": [],
        "source_complete": False,
        "total_frames": 0,
    })
    write_json_atomic(mpath, data)
    return data, mpath


def save_state_atomic(path: Path, frame: int, feat_prop, prev_frame) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "frame": int(frame),
        "feat_prop": feat_prop,
        "prev_frame": prev_frame,
    }, tmp)
    os.replace(tmp, path)


def load_chunk_state(
    checkpoint_dir: Path,
    frame: int,
    layout,
    model_num_feat: int,
    fp16: bool,
):
    path = state_path(checkpoint_dir)
    if frame <= 0 or not path.is_file():
        return None
    try:
        import torch

        data = torch.load(path, map_location="cpu")
    except Exception:
        return None
    if not isinstance(data, dict) or int(data.get("frame", -1)) != int(frame):
        return None
    feat = data.get("feat_prop")
    prev = data.get("prev_frame")
    try:
        import torch

        if not isinstance(feat, torch.Tensor) or not isinstance(prev, torch.Tensor):
            return None
        feat_dtype = torch.float16 if fp16 else torch.float32
        if tuple(feat.shape) != (1, model_num_feat, layout.model_h, layout.model_w):
            return None
        if tuple(prev.shape) != (1, 1, 3, layout.model_h, layout.model_w):
            return None
        if feat.dtype != feat_dtype or prev.dtype != torch.float32:
            return None
    except Exception:
        return None
    return feat, prev
