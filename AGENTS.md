# AGENTS.md

Guidance for working in `enhancia-realviformer`. Read `REQUIREMENTS.md` first — it is the
product contract. This file explains the repository structure and how to change it safely.

## Ground rules

- **Never modify a source MKV.** All work reads inputs and publishes new files under `/output`
  (or the direct-CLI output path). Publishing must be atomic and never overwrite an existing
  destination. Source video/audio/subtitle content is never edited.
- **Keep the worker contract generic.** The HTTP API and job record shape in `REQUIREMENTS.md`
  (`id`, `parameters`, `state`, `progress.percent`, `progress.eta_seconds`, `error`, timestamps)
  stay stable and worker-agnostic. Worker-specific settings belong only in submitted `parameters`.
- **State rules are strict.**
  - `/state/worker.db` is SQLite in WAL mode and the source of truth for job records.
  - Completed chunks, resume manifest and inference state live under
    `/state/checkpoints/<job-id>/`; transient decode/encode files and grain tables live under
    `/state/work/<job-id>/`.
  - The manifest is replaced atomically after each completed chunk and records the immutable
    job identity (source, output, mode, grain preset, pixel handling, color conversion/tone
    mapping and geometry). A mismatch must be rejected; corrupt/missing tail chunks are discarded
    and recomputed.
  - Completed/failed/cancelled jobs clean up work/checkpoint files; paused, suspended and
    interrupted-running jobs keep checkpoint state for resume (transient
    `/state/work/<job-id>/` files are discarded and rebuilt on resume).
    `DELETE /jobs/{id}` deletes the record and state files, never `/output` files.
- **Job behavior rules.**
  - Exactly one job runs at a time, FIFO.
  - A suspended job releases the single slot so queued work can run; resume starts that same job
    from its checkpoints. A legacy paused job still holds the single slot; queued jobs wait.
  - Suspend and pause take effect at the next completed work chunk. Cancel and shutdown abort the
    in-flight chunk promptly, remove partial chunk/output files and terminate encoder/decoder
    subprocesses; previously completed chunks are kept for resume (cancel then removes all state
    via the worker). Cancel also works on a suspended job and removes its state.
  - Run each worker job attempt in a dedicated child process (`job_process.py`) so the server parent
    stays lightweight. On suspend, pause, completion, failure, cancellation, shutdown or idle queue,
    the child exits and releases the model, compiled/CUDA-graph buffers, compile workers, GPU memory
    and per-job RAM, and all encoder/decoder processes shut down. No model/CUDA/compile-worker
    process remains while no job is active; keep direct CLI as a one-shot process.
  - On startup, interrupted `running` jobs resume from saved chunks, `paused` stays paused,
    `suspended` stays suspended, `queued` stays queued. `SIGTERM` leaves a running job `running`
    for next-start resume.
- **Media behavior rules.**
  - Automatic defaults: `mode=4x-3x`, `grain_preset=Classic35`, `input_pixels=native`.
  - Output canvas is source display geometry × mode scale (`4x`, `2x`, `3x`); static black bars
    are excluded from model computation and restored on the full canvas.
  - `native` feeds native storage active pixels for anamorphic sources; `square` pre-normalizes
    to square-pixel display pixels. Reflect-pad model input to a multiple of 4 and crop back.
  - Deinterlace interlaced sources with `bwdif` before model input; leave progressive untouched.
  - Convert explicitly tagged non-BT.709 primaries/transfer to BT.709 before model input, tone
    mapping HDR PQ/HLG sources to SDR BT.709; leave BT.709 and untagged sources unchanged.
  - Raw RealViformer only — no pre-cleaning, deblocking, denoising or alternate upscalers.
    Preserve the optimized paths in `archs/` (`triton_ops.py`) and `model.py` (Triton ops,
    compiled step, CUDA graph, compiled SPyNet).
  - Fixed AV1 encoding: `yuv420p10le`, BT.709 limited-range tags, SVT-AV1 preset 3, CRF 32,
    `tune=0`, variance boost enabled. Film grain uses fixed grav1synth presets; default
    `Classic35`; `None` disables; chunk table seeds advance consistently across chunks.
  - Preserve all non-video streams and metadata via `mkvmerge`, including stream order, language,
    titles, default/forced flags, chapters, attachments and tags; honor source video start offset.
  - Verify output properties (codec, pixel format, dimensions, frame count, FPS, colour tags,
    preserved non-video streams, film grain headers) before publishing. Failure publishes nothing.
- **Keep upstream diffs small and visible.** This is a standalone fork of
  `Yuehan717/RealViformer` with full upstream history (base commit
  `bd5f88d05ba62136727a61cb162da53f22560465`). There is no upstream sync policy. Keep core files
  (`archs/realviformer_arch.py`, `archs/arch_util.py`, `archs/spynet_arch.py`) in place and make
  surgical changes there; prefer new modules in `enhancia_realviformer/` for worker/engine logic.
  Unused upstream demo/alternate-architecture files have been removed intentionally.
- **Large files live on GitHub Releases, not in git.** Weights are the pinned `weights-v1`
  release asset (SHA-256 `25d49a0128b1ecf218d8717b8a4041748b7fde25d8defb4ce82e53f120de9804`,
  normally downloaded into ignored local `weights/weights.pth`). Regression clips are pinned
  `fixtures-v1` release assets listed in `tests/fixtures/manifest.json`. Never use GitHub Actions
  artifacts as the source of truth; never commit the weights or clip corpus.

## Repository map

| Area | Files |
| --- | --- |
| Product contract | `REQUIREMENTS.md` |
| User docs | `README.md` |
| Shared engine | `enhancia_realviformer/pipeline.py`, `media.py`, `frames.py`, `model.py`, `writer.py`, `grain.py`, `checkpoints.py`, `progress.py` |
| Worker lifecycle / queue | `enhancia_realviformer/jobs.py`, `job_process.py`, `control.py` |
| SQLite + paths/cleanup | `enhancia_realviformer/store.py`, `config.py` |
| HTTP API | `enhancia_realviformer/api.py` |
| CLI (server, direct upscale, client) | `enhancia_realviformer/cli.py`, `__main__.py`, `dvd_upscale.py` |
| Submission validation | `enhancia_realviformer/jobspec.py` |
| Worker converter adapter | `enhancia_realviformer/converter.py` |
| Domain errors | `enhancia_realviformer/errors.py` |
| Cache env bootstrap | `enhancia_realviformer/__init__.py` |
| Atomic filesystem helpers | `enhancia_realviformer/utils.py` |
| Core model code (upstream) | `archs/` (`realviformer_arch.py`, `arch_util.py`, `spynet_arch.py`, `triton_ops.py`) |
| Grain presets (MIT) | `grain_presets/grav1synth/` |
| Tests + fixture manifest | `tests/`, `tests/fixtures/manifest.json` |
| Container / CI | `Dockerfile`, `.dockerignore`, `.github/workflows/*.yml`, `requirements*.txt` |
| Fixture fetch helper | `scripts/fetch_fixtures.py` |

Local runtime artifacts are expected under ignored paths: `.cache/`, `outputs/`, `weights/`,
other `scripts/` experiment files (except `scripts/fetch_fixtures.py`), `__pycache__/` and hidden
`.*.realviformer/` CLI work dirs. Do not commit them.

## Commands

```bash
# Default code tests (CPU-only; no GPU or fixture corpus required)
python3 -m unittest discover -s tests -t . -v

# Individual suites
python3 -m unittest tests.test_geometry tests.test_grain tests.test_jobspec
python3 -m unittest tests.test_store tests.test_worker tests.test_api tests.test_cli
python3 -m unittest tests.test_utils tests.test_pipeline tests.test_fixture_manifest

# Direct CLI without container
python3 -m enhancia_realviformer upscale input.mkv -o output.mkv

# Worker server without container
python3 -m enhancia_realviformer serve --host 127.0.0.1 --port 8080

# Media regression (local GPU machine; weights + fixtures required; run before release)
python3 scripts/fetch_fixtures.py
REALVIFORMER_MEDIA_TESTS=1 python3 -m unittest tests.test_media_regression -v

# Build container
docker build -t enhancia-realviformer .
```

The development environment on this machine may not have `torch`/`numpy` on the system Python;
the CLI can re-exec through `REALVIFORMER_PYTHON` or a repository `.venv/bin/python`, and
default tests run with the standard library alone. Avoid starting GPU inference while another
long upscale is running on the same GPU.

## Testing conventions

- Use `unittest` (stdlib). Tests live in `tests/test_*.py`; shared helpers are in
  `tests/support.py` (temp config, fake MKV files, `FakeConverter`, `wait_until`, `make_media`).
- Default tests must stay deterministic, offline after dependencies, temporary-directory based
  and GPU-free. They may stub model/runtime/writer/decoder functions, but should test the real
  pipeline chunk loop, manifest handling, API and CLI paths. Do not weaken tests to make a change
  pass.
- For worker/API tests inject `FakeConverter` into `JobManager` instead of loading RealViformer.
  API tests start a real `ThreadingHTTPServer` on port `0` and use `urllib`.
- Pipeline stub tests patch `pipeline.probe_media`, `detect_geometry`, `build_layout`,
  `pipeline._load_runtime`, `_release_runtime`, `_run_inference`,
  `pipeline.frames.ffmpeg_frame_chunks`, `pipeline.AV1Writer`, `pipeline.mux_output` and
  `pipeline.verify_output`; keep those seams intact when refactoring.
- Media regression tests are in `tests/test_media_regression.py` and are skipped unless
  `REALVIFORMER_MEDIA_TESTS=1`. They verify real CLI/worker API jobs, suspend/resume, pause/cancel
  and SIGKILL resume, bit-for-bit non-video stream/attachment preservation, track flags/chapters/tags,
  optimized-vs-eager parity, chunk-boundary grain seed continuity, and quality metrics against
  pinned thresholds. Run them locally on a GPU-enabled machine before publishing a release;
  standard GitHub-hosted CI has no GPU. New real failures should get a fixture/regression case in
  `tests/fixtures/manifest.json` and a test assertion.
- Fixture manifest checks (`tests/test_fixture_manifest.py`) validate schema and pinned checksums
  without network access, including offline checks of the fetch helper. `scripts/fetch_fixtures.py`
  downloads and verifies assets when needed.

## Change checklist

1. Read the relevant `REQUIREMENTS.md` sections.
2. Make the smallest clean change; keep modules/logic simple (stdlib first: HTTP API, SQLite,
   CLI client have no web framework dependency).
3. Add/update default tests for behavior and edge cases; update media regression manifest/tests
   when media behavior changes.
4. Run `python3 -m unittest discover -s tests -t . -v`.
5. If behavior or the worker contract changes, update `REQUIREMENTS.md` and `README.md` together.
6. Keep Docker/CI artifact versions and release asset URLs/checksums pinned; no runtime downloads.
