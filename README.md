# enhancia-realviformer

Dockerized single-GPU worker and direct CLI that upscales one video MKV with raw
[RealViformer](https://github.com/Yuehan717/RealViformer) (4×) and writes a new AV1 10-bit MKV.
It runs one job at a time, supports suspend/preemption with slot release, pause/resume/cancel,
persists jobs and resumable chunk checkpoints in `/state`, preserves all non-video streams and
metadata, enables AV1 film grain by default, and **never modifies the source MKV**. The worker
server keeps only the lightweight API/queue process resident: each job attempt runs in a fresh
child process that exits when it completes, stops or fails, releasing its model, compiler and
CUDA memory/VRAM while idle.

- Product contract: [`REQUIREMENTS.md`](REQUIREMENTS.md)
- Contributor / agent guide: [`AGENTS.md`](AGENTS.md)

## Upstream relationship

This repository is a fork of [`Yuehan717/RealViformer`](https://github.com/Yuehan717/RealViformer)
by Yuehan Zhang and Angela Yao (MIT licensed), based on upstream commit
`bd5f88d05ba62136727a61cb162da53f22560465`. The core model files under `archs/` remain close to
upstream so changes stay easy to inspect against that base; unused upstream demo and
alternate-architecture files were removed for this production worker. There is no upstream sync
policy.

## Run the worker

```bash
docker build -t enhancia-realviformer .
docker run --gpus all -p 8080:8080 \
  -v /path/to/movies:/input:ro \
  -v /path/to/results:/output \
  -v realviformer-state:/state \
  enhancia-realviformer
```

The image contains the code, pinned Python/PyTorch CUDA environment, `ffmpeg`, `mkvtoolnix` /
`SvtAv1EncApp`, RealViformer weights and bundled grav1synth grain presets. It needs no network
access at runtime. An NVIDIA GPU with at least **12 GB VRAM** is required (roughly 9 GB observed
on a 24 GB-class card); there is no CPU fallback. Model memory and workflow buffers are released
whenever no job is actively upscaling.

Defaults: API on `0.0.0.0:8080`; inputs under `/input` (read-only); outputs under `/output`; SQLite
database, completed chunk checkpoints and transient work files under `/state`.

Docker build assumptions:

- RealViformer weights are downloaded during build from the pinned `weights-v1` GitHub Release
  asset `weights.pth` and verified against SHA-256
  `25d49a0128b1ecf218d8717b8a4041748b7fde25d8defb4ce82e53f120de9804`.
  Override `WEIGHTS_BASE_URL` (`https://github.com/<owner>/<repo>/releases/download`) and/or
  `WEIGHTS_RELEASE_TAG` if the repository owner changes.
- `ffmpeg` and `mkvtoolnix` come from Ubuntu `apt` packages. `SvtAv1EncApp` is built from the
  pinned upstream SVT-AV1 `v2.3.0` source archive (SHA-256
  `cb5332146a5b407b79c254279053ebbe21c0cabe2141c469e45da1a9f0e6d924`) because Ubuntu 24.04's
  `svt-av1` package (1.7.0) predates the required `--fgs-table` and `--enable-variance-boost`
  flags. Override `SVT_AV1_VERSION` / `SVT_AV1_SHA256` together if changing it.
- Python dependencies are pinned in `requirements.txt` for Python 3.12 with the CUDA 12.6 PyTorch
  build and installed from the official PyPI and PyTorch indexes.

## Control API

```bash
curl http://localhost:8080/health

curl -X POST http://localhost:8080/jobs \
  -H 'Content-Type: application/json' \
  -d '{"input":"/input/Sherlock Holmes (2009) - Original.mkv"}'

curl http://localhost:8080/jobs
curl http://localhost:8080/jobs/<job-id>
curl -X POST http://localhost:8080/jobs/<job-id>/pause
curl -X POST http://localhost:8080/jobs/<job-id>/suspend
curl -X POST http://localhost:8080/jobs/<job-id>/resume
curl -X POST http://localhost:8080/jobs/<job-id>/cancel
curl -X DELETE http://localhost:8080/jobs/<job-id>
```

A job writes `/output/<input stem> - Upscaled.mkv` by default. Optional submission `options`:

| Option | Default | Meaning |
| --- | --- | --- |
| `mode` | `4x-3x` | Output display scale: `4x`, `4x-2x` or `4x-3x`. |
| `grain_preset` | `Classic35` | Bundled AV1 FGS preset name (case-insensitive); `None` disables grain. |
| `input_pixels` | `native` | `native` feeds native anamorphic storage pixels to the model; `square` pre-normalizes. |

Unknown job IDs return `404`, invalid state transitions return `409`, and malformed
payloads/options/paths return `400`. See `REQUIREMENTS.md` for the full job record and media
behaviour contract.

### Thin API client

The image ships `enhancia-realviformer`, a thin JSON client for the local API:

```bash
enhancia-realviformer --url http://127.0.0.1:8080 submit "/input/movie.mkv" --mode 4x-3x
enhancia-realviformer list
enhancia-realviformer status <job-id>
enhancia-realviformer pause <job-id>
enhancia-realviformer suspend <job-id>
enhancia-realviformer resume <job-id>
enhancia-realviformer cancel <job-id>
enhancia-realviformer delete <job-id>
```

`python3 -m enhancia_realviformer serve` starts the worker and API (the container default).

## Direct CLI (no container or API)

The same engine is available locally without a worker or `/state` service:

```bash
python3 -m enhancia_realviformer upscale "/path/to/input.mkv" \
  -o "/path/to/output.mkv" --mode 4x-3x --grain-preset Classic35 --input-pixels native
```

- Output is always tagged and encoded as BT.709 limited range. Sources with explicit non-BT.709
  primaries/transfer (such as PAL `bt470bg` or NTSC `smpte170m` DVDs) are color-converted to
  BT.709 before model input; HDR PQ/HLG sources are tone-mapped to SDR BT.709 first. BT.709 and
  untagged sources keep the previous behavior.
- Output defaults to `<input stem> - Upscaled.mkv` beside the input; an existing output is
  never overwritten.
- Completed chunks are saved under a hidden `.<output stem>.realviformer/` directory beside the
  output and reused after interruption; delete that directory to start over.
- CLI options use the same names as the API options. `--grain-preset None` disables grain.
- `dvd_upscale.py INPUT.mkv [options]` is kept as a compatibility alias for `upscale`.

On a development machine without a GPU-enabled default Python, the CLI can re-exec through
`REALVIFORMER_PYTHON` or a repository `.venv/bin/python` when present.

### Configuration

Container paths match the mounts above. Environment overrides:

| Variable | Default |
| --- | --- |
| `WORKER_HOST`, `WORKER_PORT` | `0.0.0.0`, `8080` |
| `WORKER_URL` | `http://127.0.0.1:8080` (CLI client) |
| `WORKER_INPUT_DIR`, `WORKER_OUTPUT_DIR`, `WORKER_STATE_DIR` | `/input`, `/output`, `/state` |
| `REALVIFORMER_WEIGHTS` | `weights/weights.pth` in the repository |
| `REALVIFORMER_GRAIN_DIR` | `grain_presets/grav1synth` |
| `REALVIFORMER_CACHE_DIR` | `.cache` locally, `/state/cache` in the container |
| `REALVIFORMER_PYTHON` | optional interpreter used by CLI re-exec (otherwise `.venv/bin/python`) |
| `REALVIFORMER_DEVICE`, `REALVIFORMER_CHUNK_SECONDS`, `REALVIFORMER_LEAD_IN_FRAMES` | `cuda:0`, `600`, `128` |
| `REALVIFORMER_FP16`, `REALVIFORMER_COMPILE_STEP`, `REALVIFORMER_COMPILE_MODE` | `true`, `true`, `auto` |
| `REALVIFORMER_CUDA_GRAPH`, `REALVIFORMER_SPYNET_COMPILE` | `true`, `true` |

## Tests and fixtures

Default code tests are CPU-only, deterministic, offline after dependencies, and use temporary
directories:

```bash
python3 -m pip install -r requirements-test.txt
python3 -m unittest discover -s tests -t . -v
```

They cover geometry/layout math, BT.709 color-conversion decisions, grain presets and chunk seeds,
submission validation, SQLite persistence, FIFO worker lifecycle with suspend-slot release and
pause/resume/cancel/recovery, per-job subprocess isolation and idle-memory release, HTTP API and
CLI paths, atomic never-overwrite publishing, utf-8/metadata edge cases, fixture fetch
HTTP/checksum verification, and chunk-resume manifest handling with stubbed execution.

Real GPU media regression tests are opt-in and must be run locally on a GPU-enabled machine before
publishing a release. Standard GitHub-hosted runners have no GPU. The machine needs a CUDA GPU,
PyTorch/torch dependencies from `requirements.txt`, `ffmpeg`/`ffprobe`, `mkvmerge`, a compatible
`SvtAv1EncApp`, the pinned weights, and the pinned fixtures:

```bash
python3 scripts/fetch_fixtures.py
REALVIFORMER_MEDIA_TESTS=1 python3 -m unittest tests.test_media_regression -v
```

Fixtures default to `.cache/fixtures`; set `REALVIFORMER_FIXTURE_DIR` to use another directory, or
run `python3 scripts/fetch_fixtures.py --check` to verify existing files offline. The curated clips
are stored as pinned GitHub Release assets on tag `fixtures-v1`; URLs, sizes and SHA-256 checksums
are recorded in [`tests/fixtures/manifest.json`](tests/fixtures/manifest.json). The default test
suite validates the fixture manifest and fetch helper offline without downloading assets; GPU
media runs fetch and verify the pinned assets locally. GitHub Actions artifacts are never the source
of truth for fixtures or weights.

The GPU suite covers real CLI and worker API jobs, suspend/resume, pause/resume/cancel with real
inference, SIGKILL interruption and resume, bit-for-bit non-video stream and attachment preservation,
forced/default track flags, chapters and Unicode tags, optimized-vs-eager model parity, grain
continuity across chunks, and decoded-frame PSNR/SSIM against pinned thresholds.

## Development

Useful entry points:

```bash
# Run the worker/API locally
python3 -m enhancia_realviformer serve --host 127.0.0.1 --port 8080

# Build the container
docker build -t enhancia-realviformer .
```

CI runs default code tests and a non-pushing Docker build on every pull request and push. For a
versioned release (semver tag beginning with `v`, e.g. `v1.2.3`), update
`enhancia_realviformer.__version__` to match, run the local GPU media regression suite at the
release commit first (a draft release does not trigger workflows until published), then publish.
The release workflow verifies the tag matches the package version, reruns default tests, builds and
pushes `ghcr.io/<owner>/enhancia-realviformer` with the release tag (`v1.2.3`), bare semver
(`1.2.3`), and `latest` for stable releases using the workflow's `GITHUB_TOKEN` with
`packages: write`, then adds the image references and version to the release notes. Non-semver
asset tags (`weights-v1`, `fixtures-v1`) do not trigger image publishing.

## Layout

```
enhancia_realviformer/
  api.py          HTTP control API (stdlib ThreadingHTTPServer)
  cli.py          worker server, direct local upscale and thin API client
  config.py       environment/container paths
  control.py      cooperative suspend/pause/cancel/shutdown flags
  converter.py    worker adapter for one persisted job
  errors.py       domain validation/conflict/not-found errors
  checkpoints.py  resumable chunk manifest, completed chunks and state snapshots
  frames.py       ffmpeg frame streaming, keyframe seek and prefetch
  grain.py        grav1synth preset parsing and chunk grain tables
  job_process.py  per-job child process isolation for idle memory/VRAM release
  jobs.py         single-worker FIFO manager and startup recovery
  jobspec.py      payload/path/option validation and defaults
  media.py        ffprobe metadata, active-picture geometry and layout math
  model.py        RealViformer loading, optimized step and streaming inference
  pipeline.py     shared resumable upscale/mux/verify/publish engine
  progress.py     terminal timeline and progress callback
  store.py        SQLite WAL job store and per-job paths
  utils.py        atomic JSON/file publishing helpers
  writer.py       streaming SVT-AV1 chunk encoder
archs/            RealViformer model code (kept close to upstream)
dvd_upscale.py    compatibility CLI alias for `enhancia_realviformer upscale`
grain_presets/    vendored MIT grav1synth presets, license and notice
tests/            unittest suites and fixture manifest
scripts/          fixture fetch helper (other local experiment scripts are not shipped)
Dockerfile        CUDA/Ubuntu image build with pinned dependencies and verified weights/encoders
.github/workflows/  CI build/tests and release image publishing
```

## License

MIT. Upstream RealViformer code is Copyright (c) Yuehan Zhang; bundled grav1synth presets retain
their own MIT license and notice under `grain_presets/grav1synth/`.
