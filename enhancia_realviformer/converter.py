"""Worker adapter that runs the shared engine for one persisted job."""
from __future__ import annotations

from .config import Config, checkpoint_dir_for, work_dir_for
from .jobspec import resolve_submission
from .pipeline import RunOutcome, upscale_mkv

__all__ = ["RunOutcome", "run_conversion"]


def run_conversion(job_id, parameters, config: Config, control, on_progress) -> RunOutcome:
    resolved = resolve_submission(parameters, config, check_existing=False)
    result = upscale_mkv(
        resolved.input_path,
        resolved.output_path,
        resolved.options,
        checkpoint_dir=checkpoint_dir_for(config, job_id),
        work_dir=work_dir_for(config, job_id),
        weights_path=config.weights_path,
        grain_dir=config.grain_dir,
        device=config.device,
        chunk_seconds=config.chunk_seconds,
        lead_in_frames=config.lead_in_frames,
        fp16=config.fp16,
        compile_step=config.compile_step,
        compile_mode=config.compile_mode,
        cuda_graph=config.cuda_graph,
        spynet_compile=config.spynet_compile,
        control=control,
        on_progress=on_progress,
    )
    return result.outcome
