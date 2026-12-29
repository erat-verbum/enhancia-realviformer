# enhancia-realviformer — Requirements

`enhancia-realviformer` is a Dockerized, single-GPU worker that upscales one video MKV with
RealViformer and writes a new AV1 10-bit MKV. It detects the active picture, deinterlaces when
needed, preserves all non-video streams and metadata, and enables AV1 film grain by default.
Callers control it over HTTP; a thin CLI exposes the same engine for local, non-containerized use.
It is an internal worker and **never modifies the source MKV**.

## Worker behavior

- **One job at a time.** Jobs run strictly FIFO; new work waits as `queued`. A `suspended` job
  releases the single slot so queued work can run; it resumes only when explicitly requested. A
  legacy `paused` job still holds the slot.
- **Job states:** `queued`, `running`, `paused`, `suspended`, `completed`, `failed`, `cancelled`.
- **Suspend releases the slot.** Suspend takes effect at the next completed work chunk (about 10
  minutes), saves completed chunks, reports state `suspended`, and releases the worker slot, model,
  GPU memory and RAM while keeping checkpoints and manifest. `POST /jobs/{id}/resume` resumes the
  same job from its checkpoint and reacquires the slot; on resume at most the in-flight chunk is
  repeated.
- **Pause holds the slot.** Legacy `POST /jobs/{id}/pause` also takes effect at the next completed
  work chunk and saves checkpoints, but reports `paused` and keeps the slot busy until resumed.
- **Restart resumes work.** Job records, queue order and checkpoints live in `/state`. After a
  restart, queued jobs stay queued, paused jobs stay paused, suspended jobs stay suspended, and an
  interrupted `running` job resumes from its last completed chunk automatically. Finished records
  are kept until deleted.
- **Cancel cleans up.** Cancelling a `queued` job marks it `cancelled` immediately. Cancelling a
  `running`, `paused` or `suspended` job stops promptly, removes temporary files, checkpoints and
  partial outputs, then marks it `cancelled`.
- **Release memory when not running.** Each job attempt runs in a dedicated child process under
  the lightweight worker server. On pause, suspend, completion, failure, cancellation or shutdown
  that process exits (after aborting encoder/decoder subprocesses), releasing the model, compiler
  workers, CUDA context, GPU VRAM and per-job RAM. With no active job the container retains only
  the small API/queue process and idle worker state, not model or CUDA residency. Resume reloads
  the model lazily; reload and compile time count as part of the resumed run.
- **Safe output.** Final files are written atomically and verified before publishing. A job never
  overwrites an existing file.

## State and persistence

SQLite is a good fit here: one embedded file, transactional updates, no extra service, and the
Python standard library already includes it.

- **Job database:** `/state/worker.db` is a SQLite database in WAL mode and the source of truth for
  job records: `parameters`, queue order, state, progress, timestamps and `error`. Every state
  change is a transaction, so API readers never see partial writes.
- **Chunk checkpoints:** Completed encoded chunks, resume manifest and inference state live under
  `/state/checkpoints/<job-id>/`; transient decode and encode files live under
  `/state/work/<job-id>/`. The manifest is replaced atomically after each completed chunk and
  records the immutable job identity (source, output, mode, grain preset, pixel handling, color
  conversion/tone mapping and geometry). Completed chunks are reused on resume. Checkpoints from
  releases before color conversion/tone mapping are rejected when explicit non-BT.709 conversion
  is required, so drain affected in-flight jobs before upgrading.
- **Startup recovery:** The worker reads SQLite, keeps queued jobs queued, paused jobs paused and
  suspended jobs suspended, resumes interrupted `running` jobs from their last completed chunk,
  discards any incomplete in-flight chunk, and removes orphaned temporary work from terminal jobs.
- **Cleanup:** Completing, failing or cancelling a job removes its checkpoint and work files.
  `DELETE /jobs/{id}` also removes its database row; neither ever touches files in `/output`.
- **Volume requirement:** `/state` must be a local persistent Docker volume (not a network
  filesystem), with space for in-progress chunks and compile caches (several GiB per film).

## Worker control API

The API is shared by all enhancia workers: its job record contains only generic worker fields, while
worker-specific settings stay in the job submission. It listens on port `8080`, uses JSON, and
requires no authentication (internal network only).

| Method   | Path                   | Action                                                       |
| -------- | ---------------------- | ------------------------------------------------------------ |
| `GET`    | `/health`              | Return `200 {"status":"ok"}` when the worker is responsive.  |
| `POST`   | `/jobs`                | Submit a job; return `201` with the job record.              |
| `GET`    | `/jobs`                | List all job records.                                        |
| `GET`    | `/jobs/{id}`           | Return one job record.                                       |
| `POST`   | `/jobs/{id}/pause`     | Pause a `running` job; return its record once paused.        |
| `POST`   | `/jobs/{id}/suspend`   | Suspend a `running` job and release the slot; return once suspended. |
| `POST`   | `/jobs/{id}/resume`    | Resume a `paused` or `suspended` job; return its record.     |
| `POST`   | `/jobs/{id}/cancel`    | Cancel a `queued`, `running`, `paused` or `suspended` job; return record. |
| `DELETE` | `/jobs/{id}`           | Delete a finished/failed/cancelled record (not its outputs). |

Unknown job IDs return `404`. Invalid transitions (for example pausing a completed job or deleting
an active job) return `409`. Invalid payloads, options or paths return `400`.

### Job record

Every endpoint that returns a job returns the same worker-agnostic shape:

```json
{
  "id": "job_01J...",
  "parameters": {
    "input": "/input/Sherlock Holmes (2009) - Original.mkv",
    "output": "/output/Sherlock Holmes (2009) - Upscaled.mkv",
    "options": { "mode": "4x-3x", "grain_preset": "Classic35", "input_pixels": "native" }
  },
  "state": "running",
  "progress": { "percent": 42, "eta_seconds": 5700 },
  "error": null,
  "created_at": "2026-12-23T12:00:00Z",
  "started_at": "2026-12-23T12:00:03Z",
  "finished_at": null
}
```

| Field                  | Meaning                                                                             |
| ---------------------- | ----------------------------------------------------------------------------------- |
| `id`                   | Opaque unique job identifier.                                                       |
| `parameters`           | Exact submission JSON, persisted and returned unchanged so callers can recover the source MKV, destination and options. |
| `state`                | One of the seven states above.                                                      |
| `progress.percent`     | Overall completion, `0`–`100`. Never decreases; reaches `100` only on `completed`.  |
| `progress.eta_seconds` | Whole seconds remaining while running, or `null` when unknown (queued, paused, suspended, done). |
| `error`                | `null`, or a human-readable message when `state` is `failed`.                       |
| `created_at` / `started_at` / `finished_at` | RFC 3339 UTC timestamps; `null` if not reached.        |

### Submitting a job

```json
POST /jobs
{
  "input": "/input/Sherlock Holmes (2009) - Original.mkv",
  "output": "/output/Sherlock Holmes (2009) - Upscaled.mkv",
  "options": {
    "mode": "4x-3x",
    "grain_preset": "Classic35",
    "input_pixels": "native"
  }
}
```

- `input` (required): absolute path to an existing MKV under the read-only `/input` mount. Any
  standard video MKV with one video stream is accepted; audio, subtitle, chapter and attachment
  tracks are optional.
- `output` (optional): absolute `.mkv` path under `/output`, which must not already exist. Defaults
  to `/output/<input stem> - Upscaled.mkv`.
- `options` (optional): defaults are used when omitted. Unknown option keys are rejected, and any
  requested output path must not already exist.

| Option          | Default    | Meaning                                                                    |
| --------------- | ---------- | -------------------------------------------------------------------------- |
| `mode`          | `4x-3x`    | Output display scale: `4x`, `4x-2x` or `4x-3x`.                            |
| `grain_preset`  | `Classic35`| Bundled AV1 FGS preset name (case-insensitive); `None` disables grain.     |
| `input_pixels`  | `native`   | `native` feeds storage active pixels to the model; `square` pre-normalizes to square pixels. |

Encoder settings (AV1 10-bit, SVT-AV1 preset/CRF), chunking and model settings are container
configuration, not job options. Media validation errors fail the job with a readable `error`.

### Direct CLI

The same engine is available directly from the command line for non-containerized local use. It
uses the same media behavior, defaults, options, resumable chunks, verification and
never-overwrite safety as the worker, without requiring the HTTP API or `/state` service. It prints
progress and exits non-zero on failure.

## Upscaling quality and media behavior

- **Automatic by default.** A job with no options produces a correct result with no per-film
  config. Display geometry, SAR, active picture, static black bars, deinterlacing and frame cadence
  are detected from the source.
- **Full-canvas output.** Static black bars are excluded from model computation and restored as
  clean black bars on a full source-derived canvas. Output dimensions are the source display
  geometry multiplied by the mode scale: 4×, 2× or 3×. For example, a 720×576 PAL source with SAR
  64:45 has a 1024×576 display canvas; `4x-3x` produces 3072×1728.
- **Modes.** RealViformer always runs raw 4× on the active raster. `4x` keeps the full 4× result;
  `4x-2x` and `4x-3x` Lanczos-downscale it to the 2× or 3× display canvas. Active crops are
  reflect-padded to a multiple of 4 for the model and cropped back afterward.
- **Native anamorphic pixels.** By default, non-square-SAR sources feed native storage active pixels
  directly to RealViformer and resize the result to the square-pixel display target; no pre-model
  SAR resample occurs. `square` pre-normalizes to square-pixel display pixels before the model.
- **Deinterlacing.** Interlaced sources are deinterlaced automatically before model input;
  progressive sources are left untouched.
- **Color conversion.** Source video is decoded using its declared matrix/range. When the source
  also explicitly declares non-BT.709 color primaries/transfer (for example PAL `bt470bg` or NTSC
  `smpte170m`), decoded RGB is converted to BT.709 primaries/transfer before model input so the
  fixed BT.709 output tags match the pixels. HDR PQ/HLG sources (`smpte2084`, `arib-std-b67`) are
  linearized and tone-mapped (Hable) to SDR BT.709 first instead of clipping. Sources with
  missing/unknown or zscale-unsupported primaries/transfer keep the previous behavior;
  BT.709-tagged sources are left unchanged.
- **Raw model only.** No pre-cleaning, deblocking, denoising or alternate upscalers. Runtime
  optimizations preserve raw RealViformer behavior.
- **Fixed AV1 encoding.** Output is one AV1 10-bit `yuv420p10le` video stream, BT.709 limited-range,
  matching the source frame count and nominal frame rate, encoded with SVT-AV1 preset 3, CRF 32,
  `tune=0` and variance boost enabled.
- **Default film grain.** AV1 film grain synthesis is enabled by default with the fixed authored
  `Classic35` preset (Fujifilm Eterna 250D); seeds advance consistently across chunks. Other
  bundled grav1synth presets may be selected, or `None` disables grain cleanly.
- **Stream and metadata preservation.** All non-video streams are copied bit-for-bit in original
  order, preserving language, titles, default/forced flags, audio codecs and subtitles. Chapters,
  attachments and tags are preserved; source video timing offsets are honored.
- **Automatic verification.** Before publishing, the output is checked for AV1 10-bit format,
  dimensions, frame count, frame rate, colour tags and preserved non-video streams, plus film grain
  parameters when grain is enabled. A failed job publishes no partial final output.

## Testing and fixtures

- **Default code tests.** Run on every pull request and push without a GPU. They are deterministic,
  offline after dependencies are installed, use temporary state/output directories, and cover:
  - geometry and layout: SAR, active-picture crop, static bars, native vs square pixels, reflect
    padding, mode scales, interlace detection and BT.709 color-conversion decisions;
  - options and worker lifecycle: payload validation and status codes, FIFO order, suspend/resume
    and its slot release, pause/cancel/delete, SQLite persistence, startup recovery, per-job
    subprocess isolation/idle memory release and atomic never-overwrite output;
  - chunk resume: completed chunks reused, in-flight work repeated, manifest mismatches rejected
    and stale grain tables removed;
  - grain presets: loading, case-insensitive selection, `Classic35` default and `None` disabling;
  - CLI behaviour: option parsing, progress/exit codes and failure paths.
  They may use generated tiny MKVs and stubbed model execution, but must not require real inference
  or the release-asset clip corpus.
- **Media regression tests.** Run real end-to-end CLI/worker jobs with RealViformer weights on short
  representative clips on a GPU-enabled machine before release (locally; standard GitHub-hosted
  runners have no GPU). They must cover:
  - anamorphic `native` and `square` input pixels, letterboxed/pillarboxed active picture,
    progressive and interlaced sources, and all three modes (`4x`, `4x-2x`, `4x-3x`);
  - default film grain (`Classic35`) and `grain_preset: None`, including grain continuity across a
    chunk boundary;
  - suspend/resume, pause/resume and interruption, verifying completed chunks are reused and a
    suspended job releases the slot;
  - stream and metadata preservation with multiple audio tracks, DVD subtitles, chapters and tags;
  - explicit non-BT.709 source color conversion to BT.709;
  - exact checks on codec, pixel format, colour tags, dimensions, frame count, frame rate, stream
    list and grain headers, plus decoded-frame quality against pinned reference metrics with fixed
    tolerances rather than fragile bit-exact container hashes.
  Media regression tests must pass before release; a failure blocks release. Run them locally on
  a GPU-enabled machine against the release commit before publishing a versioned release.
- **Fixtures.** Tiny smoke fixtures may live in the repository or be generated by tests. Larger video
  clips are stored as assets on pinned GitHub releases (under the 2 GiB per-file limit), with URLs
  and checksums recorded in the repository. The default CI suite validates the fixture manifest and
  fetch helper offline without downloading assets; GPU media runs fetch and verify the pinned assets
  locally. Actions artifacts are never the source of truth.

## Container and resources

- **Image:** `enhancia-realviformer` contains the code, Python environment, `ffmpeg`, `mkvmerge`,
  `SvtAv1EncApp`, RealViformer weights and bundled grain presets. It needs no network access at
  runtime. Build inputs follow the rules below.
- **GPU:** NVIDIA GPU required, with at least **12 GB VRAM** (RTX 4090 / 24 GB class tested at
  roughly 9 GB). No CPU fallback. Inference GPU memory and workflow RAM are held only while a job
  child process is actively running; when idle, no model, compile-worker or CUDA process remains in
  the worker container.
- **Mounts:** `/input` read-only for source MKVs; `/output` read-write for results; `/state`
  read-write local persistent volume for the SQLite database, chunk checkpoints and work files.
- **Ports:** `8080` for the control API. No model server port is exposed.
- **Lifecycle:** `SIGTERM` stops promptly, discards only an in-flight chunk, keeps completed chunks
  and exits cleanly; the next start resumes automatically. Docker health checks use `GET /health`.

## Build reproducibility and artifact availability

The image is built once and runs offline. Builds rely on official package managers and upstream
distribution channels, with versions pinned so a build can be repeated.

- **Official package managers.** Use an official base image (for example NVIDIA CUDA on Ubuntu),
  install OS tools including `ffmpeg` and `mkvtoolnix` with `apt`, build SVT-AV1 from a pinned
  official upstream release source (Ubuntu 24.04's `svt-av1` package is too old for the required
  CLI flags), and install Python dependencies (including the pinned PyTorch CUDA build) from
  official indexes with `pip` from a pinned requirements file.
- **Model and presets.** RealViformer `weights.pth` (SHA-256
  `25d49a0128b1ecf218d8717b8a4041748b7fde25d8defb4ce82e53f120de9804`) is stored as a pinned
  GitHub Release asset and downloaded into the image during build. The MIT-licensed grav1synth
  grain presets are vendored in the repository with their license and notice.
- **Upstream relationship.** `README.md` explains that this repository is a fork of
  `Yuehan717/RealViformer`, links to the upstream project and records the upstream base commit.
  This document specifies worker behavior, not upstream sync policy.
- **Pinning.** Pin Python package versions, the base image version, the PyTorch/CUDA build,
  upstream release versions or commits, and GitHub Release asset tags/checksums. Never use `latest`
  or floating branches at runtime.
- **Production subset only.** Only runtime-required assets are copied into the image; experiment
  outputs, helper scripts, caches and local test artifacts are not included.
- **No runtime downloads.** The running container never fetches code, models, presets or data.

## CI/CD and releases

GitHub Actions runs CI and publishes release images to GitHub Container Registry.

- **Continuous integration.** Every pull request and push runs the default code tests and builds
  the Docker image without pushing it. Media regression tests are a pre-release local/manual check
  on a GPU-enabled machine. A failed default test or build blocks release.
- **Release pipeline.** Publishing a semver GitHub release (tag beginning with `v`, e.g. `v1.2.3`)
  triggers a workflow that verifies the tag matches `enhancia_realviformer.__version__`, reruns
  the default code tests, builds the image from the released commit, and pushes it to
  `ghcr.io/<owner>/enhancia-realviformer` with the release tag (`v1.2.3`), the bare semver version
  (`1.2.3`), and `latest` for stable releases. Non-semver release tags (`weights-v1`,
  `fixtures-v1`) do not trigger image publishing. It uses the workflow's built-in `GITHUB_TOKEN`
  with `packages: write`; no personal access token is stored.
- **Platform and runner.** Images are `linux/amd64` for NVIDIA GPUs. Building needs no GPU, but the
  runner needs enough disk for the CUDA base image, baked weights and image layers; use a larger
  GitHub runner or self-hosted builder if the standard runner is too small.
- **Release notes.** Each release names the published image reference and version.

## Non-goals

- Parallel job execution; the single worker slot is shared by queued/running jobs (suspended jobs
  do not hold it).
- CPU-only execution or alternate upscalers/models.
- Upload/download of media through HTTP; files move through mounted volumes.
- Editing or transcoding source video/audio/subtitle content.
- Custom grain tables, arbitrary encoder tuning, or per-film model configuration.
- Preserving variable-frame-rate timing; output uses the source nominal frame rate and frame count.
- Authentication, TLS or multi-tenancy.
