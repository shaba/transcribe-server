# transcribe-server

OpenAI-compatible speech-to-text server written in Rust on top of the
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) library
(ggml runtime supporting multiple ASR model families such as GigaAM, Whisper
and Parakeet). It exposes the familiar `/v1/audio/transcriptions` API so
clients like Open WebUI can use it as a drop-in STT backend.

Why: llama.cpp-style single-binary deployment for speech-to-text. No Python
stack or external audio tools — decoding uses system libav and inference
uses transcribe.cpp/ggml (CPU or optional GPU backends). One binary plus a
GGUF model file is the whole install.

Status: early development (0.0.8)

## Building

Prerequisites:

- Rust 1.93+ (`rust-version` in `Cargo.toml`)
- System libav development packages for audio decoding
  (feature `audio-ffmpeg`, on by default). On ALT Linux / Sisyphus:

  ```sh
  apt-get install libavformat-devel libavcodec-devel libavutil-devel libswresample-devel
  ```

  (Debian/Ubuntu: `libavformat-dev libavcodec-dev libavutil-dev
  libswresample-dev`; Fedora: `ffmpeg-free-devel` or RPM Fusion
  `ffmpeg-devel`.)

Default build (no real inference engine — serves the built-in fake engine,
useful for API integration testing only):

```sh
cargo build --release
```

Real engine build:

```sh
cargo build --release --features engine-transcribe
```

The `engine-transcribe` feature pulls in the `transcribe-cpp` crate (safe
wrapper) and its `transcribe-cpp-sys` crate (FFI plus the native build).
Where the native transcribe.cpp library comes from is chosen by one of three
linking modes.

### Linking modes

#### Mode 1 — crates.io (default)

```sh
cargo build --release --features engine-transcribe
```

`transcribe-cpp-sys` from crates.io compiles the vendored transcribe.cpp C++
tree via CMake. You additionally need `cmake` and a C++ toolchain
(`g++`/`clang++`); the first build compiles ggml and is slow. Extra CMake
options can be forwarded through the `TRANSCRIBE_CMAKE_ARGS` environment
variable as an escape hatch.

CUDA build (GPU inference):

```sh
cargo build --release --features engine-transcribe,transcribe-cpp/cuda
```

This requires the CUDA toolkit at build time. At runtime the backend is
auto-selected; `--no-gpu` forces CPU. To pin a specific device instead of the
automatic policy, run `--list-devices` and pass the index back via `--device`.
Device indices come from transcribe-cpp's compute-device registry, which is
rebuilt every process start: an index is only valid for that one process and
that one backend build (CPU-only vs. CUDA-enabled), never assume it carries
over across restarts or machines.

Vulkan and ROCm/HIP builds use upstream `transcribe-cpp` features:

```sh
cargo build --release --locked --features engine-transcribe,transcribe-cpp/vulkan
TRANSCRIBE_CMAKE_ARGS="-DAMDGPU_TARGETS=gfx1100" \
  cargo build --release --locked --features engine-transcribe,transcribe-cpp/rocm,transcribe-cpp/shared
```

Vulkan requires the Vulkan SDK headers, loader and `glslc`; ROCm requires a
compatible HIP toolkit, hipBLAS and rocBLAS. Set `AMDGPU_TARGETS` to the target
GPU architecture, not necessarily the build host's GPU. ROCm shared builds
need transcribe.cpp and ROCm libraries on the runtime loader path. Backend and
driver compatibility depends on the GPU, OS and toolkit. These options are
independent of `--no-gpu`, which forces CPU inference.

The link is static and self-contained by default. Two upstream features change
that posture: `transcribe-cpp/shared` links a shared `libtranscribe`, and
`transcribe-cpp/dynamic-backends` (implies `shared`) additionally builds each
ggml compute backend as a runtime-loaded module. The server registers those
modules itself at startup (`init_backends_default()`), which is a no-op in a
static build, so both postures work without a code change; a shared posture
does need the libraries on the loader path at runtime.

#### Mode 2 — patched/bundled checkout (`[patch.crates-io]`)

The same source build as mode 1, but the crates come from a git or local
checkout of transcribe.cpp instead of crates.io. Use this to pick up
upstream fixes that are not in a crates.io release yet, or to build against a
working copy of the library. Uncomment and adapt ONE of the two variants from
the example block at the bottom of `Cargo.toml` (uncommenting both is invalid
TOML — duplicate keys):

```toml
[patch.crates-io]
transcribe-cpp = { git = "https://github.com/handy-computer/transcribe.cpp", rev = "<commit>" }
transcribe-cpp-sys = { git = "https://github.com/handy-computer/transcribe.cpp", rev = "<commit>" }
```

or point at a local checkout (mind the upstream layout: the
`transcribe-cpp-sys` manifest sits at the transcribe.cpp repo root, the safe
wrapper lives in `bindings/rust/transcribe-cpp`):

```toml
[patch.crates-io]
transcribe-cpp = { path = "/path/to/transcribe.cpp/bindings/rust/transcribe-cpp" }
transcribe-cpp-sys = { path = "/path/to/transcribe.cpp" }
```

A patch only applies when the patched version satisfies the `[dependencies]`
requirement (currently `^0.6.0`). If the checkout carries an older or a
semver-incompatible version, bump the requirement in `Cargo.toml` to match —
otherwise cargo warns `patch ... was not used in the crate graph` and silently
keeps the crates.io version.

#### Mode 3 — system/prebuilt prefix (`TRANSCRIBE_DIR`)

Skip the vendored source build entirely and link an existing transcribe.cpp
install prefix (OPENSSL_DIR-style). Produce the prefix once from a
transcribe.cpp checkout:

```sh
cmake -B build -DTRANSCRIBE_INSTALL=ON -DTRANSCRIBE_BUILD_SHARED=ON
cmake --build build -j
cmake --install build --prefix /opt/transcribe
```

then build the server against it:

```sh
TRANSCRIBE_DIR=/opt/transcribe cargo build --release --features engine-transcribe
```

Notes:

- The prefix must contain the installed `lib*/transcribe-link.json` manifest;
  any `cmake --install` of a `TRANSCRIBE_INSTALL=ON` build provides it. The
  link line is reconstructed from the manifest, so static and shared prefixes
  both work.
- Build features (`transcribe-cpp/cuda`, `transcribe-cpp/vulkan`, ...) are
  inert in this mode: the prebuilt library already fixed its configuration
  (backends, static vs shared) and the manifest records it. Choose backends
  when configuring the prefix build instead (e.g. `-DGGML_CUDA=ON`).
- Shared prefixes (`TRANSCRIBE_BUILD_SHARED=ON`) need the prefix lib dir on
  the loader path at runtime, e.g. `LD_LIBRARY_PATH=/opt/transcribe/lib64`
  (or `lib`, depending on the platform). For systemd deployments uncomment
  the `Environment=LD_LIBRARY_PATH=...` line in
  `packaging/transcribe-server@.service`. Static prefixes (the upstream
  default) need nothing at runtime.
- `TRANSCRIBE_DIR` is supported by the crates.io release since
  `transcribe-cpp-sys` 0.2.3, so mode 3 no longer needs the mode 2 patch.
- The Rust crate and the library must agree on the public C ABI, and the
  bindings refuse a library whose base version differs from their own.
  0.6.0 added `metadata_only` to `transcribe_model_load_params` and
  `transcript_style` to the run params, so a 0.6.0 prefix needs
  `transcribe-cpp` 0.6.0. A prefix built from `main` after the 0.6.0 tag is
  the same ABI as long as the public header did not change.
- Since 0.5 the plain-data types (`RunOptions`, `Transcript`, errors) live in
  `transcribe-cpp-types`; `transcribe-cpp` re-exports them, so nothing changes
  for this crate.
- Model weights are memory-mapped by default. Replace a model file by writing
  a new file and renaming it over the old one: rewriting or truncating a file
  that a running server has mapped is undefined. `--no-mmap` (or
  `TRANSCRIBE_NO_MMAP=1`) forces a copy instead.

## Docker (Linux)

From a clean checkout, choose one image. The recipes build the real inference engine
from `Cargo.lock`, keep FFmpeg decoding enabled, and run as a non-root user.
No model or API key is baked into an image.

```sh
docker build -t transcribe-server:cpu .
docker build -f Dockerfile.cuda -t transcribe-server:cuda .
docker build -f Dockerfile.vulkan -t transcribe-server:vulkan .
docker build -f Dockerfile.rocm -t transcribe-server:rocm .
```

The CPU recipe does not require a GPU or tune the x86 instruction set to the
build host. The CUDA recipe requires no GPU at build time. It defaults to
compute capability 8.0 PTX and 8.6 native code. For another target supported
by the toolkit, set e.g. `--build-arg CUDA_ARCHITECTURES=89` (not `native`).
Running the CUDA image requires a compatible NVIDIA driver and NVIDIA
Container Toolkit on the host. Check visibility with
`docker run --rm --gpus all transcribe-server:cuda --list-devices`.

Place a compatible GGUF in `./models/model.gguf` (readable by UID 65532).
Set `TRANSCRIBE_API_KEY` in your environment, then run. A key file avoids
putting the secret in the container environment; the container runs as UID
65532, so give the file to that user and keep it private:

```sh
(umask 077; printf '%s\n' "$TRANSCRIBE_API_KEY" > api-keys)
sudo chown 65532:65532 api-keys

docker run --rm -p 127.0.0.1:8010:8010 \
  -e TRANSCRIBE_API_KEY_FILE=/keys/api-keys \
  --mount type=bind,src="$PWD/api-keys",dst=/keys/api-keys,readonly \
  --mount type=bind,src="$PWD/models",dst=/models,readonly \
  transcribe-server:cpu -m /models/model.gguf
```

Inline keys also work but need `-e TRANSCRIBE_ALLOW_INLINE_API_KEY=true`; they
are visible in the container environment.

For CUDA, add `--gpus all` before the image name and use `transcribe-server:cuda`.
Check `curl -fsS http://127.0.0.1:8010/health`, then try the transcription
example below. The server binds to all interfaces *inside* the container;
this example publishes it only on host loopback. In Compose, use `build: .`
for CPU, or `build: {context: ., dockerfile: Dockerfile.cuda}` and
`gpus: all` for NVIDIA (Compose 2.30+). A multiline `TRANSCRIBE_MODEL` or a
`TRANSCRIBE_MODEL_DIR` mount configures several models without overriding the
image entrypoint:

```yaml
services:
  transcribe:
    build: .
    ports:
      - "127.0.0.1:8010:8010"
    environment:
      TRANSCRIBE_MODEL: |
        ru=/models/gigaam-v3-e2e-rnnt-Q8_0.gguf
        en=/models/whisper-large-v3.gguf
      # Or scan a directory of .gguf files and symlinks instead:
      # TRANSCRIBE_MODEL_DIR: /models
    volumes:
      - ./models:/models:ro
```

### AMD/other Linux GPU containers

The Vulkan image builds against Debian trixie Vulkan headers and uses Mesa's
Vulkan driver in the container. The host must provide a compatible kernel DRM
driver and accessible render node. The ROCm image uses ROCm 6.4.4 on Ubuntu
24.04, targets linux/amd64 and defaults to `gfx1100`; rebuild for another GPU
with `--build-arg AMDGPU_TARGETS=gfx...`. It uses the ROCm development image at
runtime and is consequently large. ROCm also requires a compatible host
AMDGPU driver and `/dev/kfd`. Check vendor support for the combination; building
an image does not establish that every GPU or driver works. The container
recipes were exercised on a Radeon RX 7900 XT (`gfx1100`): Vulkan with Mesa
25.0.7 and ROCm 6.4.4 each enumerated the GPU and transcribed a Whisper sample.
This is not a compatibility claim for other hardware or drivers.

For a selected render node (adjust it to your GPU), the non-root container
needs access to its numeric host group. Add `/dev/kfd` and its group for ROCm:

```sh
render=/dev/dri/renderD128
docker run --rm --device "$render" --group-add "$(stat -c %g "$render")" \
  transcribe-server:vulkan --list-devices
docker run --rm --device "$render" --device /dev/kfd \
  --group-add "$(stat -c %g "$render")" --group-add "$(stat -c %g /dev/kfd)" \
  transcribe-server:rocm --list-devices
```

Add the same device and group options to the server invocation above. Device
indices can change: inspect `--list-devices` on each machine and do not persist
an index across process restarts. Check `--health-details` and the model-load
logs to detect CPU fallback. `/health` is unauthenticated, and `--health-details`
exposes backend and model identifiers; use it only where that disclosure is safe.
Permissions, device selection and driver versions
are host-specific; avoid `--privileged` as a workaround.

An opt-in end-to-end smoke test checks the actual backend reported by health and
a transcript substring (requires Docker, curl, Python 3, a readable GGUF and
speech recording):

```sh
RENDER_DEVICE=/dev/dri/renderD128 DEVICE_INDEX=0 tools/gpu-smoke.sh \
  vulkan transcribe-server:vulkan /path/to/model.gguf /path/to/speech.wav 'expected words'
# Substitute rocm and transcribe-server:rocm for the HIP image.
```

## Running

```sh
# Real engine: serve one model (alias derived from the file stem). Inline keys
# need --allow-inline-api-key: argv is visible in ps(1); prefer --api-key-file.
transcribe-server -m /var/lib/transcribe/models/gigaam-v3-e2e-rnnt-Q8_0.gguf \
    --api-key secret --allow-inline-api-key

# Multiple models with explicit aliases; the first one is the default
transcribe-server -m ru=/models/gigaam-v3.gguf -m en=/models/whisper-large-v3.gguf

# Fake engine (no model needed, echoes input length) for integration testing
transcribe-server --engine fake
```

### Selecting models

Models come from three sources, merged in this order: `-m`/`TRANSCRIBE_MODEL`
specs, `--model-file`/`TRANSCRIBE_MODEL_FILE` lines, then
`--model-dir`/`TRANSCRIBE_MODEL_DIR` entries. The first merged model is the
default when a request omits `model` or names an unknown alias. Every alias
must be unique (case-sensitively); a duplicate alias is a startup error naming
the alias and both paths.

`-m` accepts `"alias=path"` or a bare `"path"` (whose file stem becomes the
alias), repeated on the command line. Each value is also split on `;` and
newlines, with whitespace trimmed and empty segments dropped, so a single
`TRANSCRIBE_MODEL` environment variable can list several models. A path
containing `;` stays expressible in `--model-file`, where one trimmed,
non-empty line is one spec, never split on `;`. A spec in `-m` or
`--model-file` still splits at the first `=`: a path containing `=` needs
the `alias=path` form, and a bare path containing `=` is not expressible in
either. Lines are trimmed in both sources, and `--model-file` is line-based,
so a path with leading or trailing whitespace or an embedded newline is not
expressible anywhere.

`--model-dir` lists a single directory (not subdirectories), sorted
alphabetically by entry name. Regular files ending in `.gguf` (any ASCII case)
are picked up under their file stem. Symlinks support the pattern of throwing
chosen names into a directory that point at model files elsewhere:
`ln -s /models/gigaam-v3-Q8_0.gguf /srv/models/gigaam` serves that model under
the alias `gigaam`, whether the link's own name ends in `.gguf` or only its
resolved target does. Broken symlinks are a startup error; directories,
symlinks to directories and non-`.gguf` files are ignored. An unreadable
directory or one with no matching models is also a startup error.

Keep the model directory and model file writable only by the service account:
symlink targets and file lines are validated at startup but loaded later, so
a writable directory lets another user swap models under the server.

### CLI flags

Every flag can also be set through its environment variable (flag wins).

| Flag | Env | Default | Description |
| --- | --- | --- | --- |
| `--host` | `TRANSCRIBE_HOST` | `127.0.0.1` | Address to bind the HTTP server to |
| `--port` | `TRANSCRIBE_PORT` | `8010` | Port to listen on |
| `-m`, `--model` | `TRANSCRIBE_MODEL` | (none) | Model to serve: `alias=path` or `path` (repeatable; `;` and newlines split one value into several specs; first is the default model) |
| `--model-file` | `TRANSCRIBE_MODEL_FILE` | (none) | File with model specs, one per line; lines are trimmed and never split on `;` |
| `--model-dir` | `TRANSCRIBE_MODEL_DIR` | (none) | Directory scanned non-recursively for `.gguf` files (case-insensitive) or symlinks; alias is the entry's file stem |
| `-t`, `--threads` | `TRANSCRIBE_THREADS` | library default | Number of CPU threads for inference |
| `--parallel` | `TRANSCRIBE_PARALLEL` | `1` | Max number of transcriptions processed in parallel |
| `--api-key` | `TRANSCRIBE_API_KEY` | (none) | API key required in the Authorization header (repeatable; needs `--allow-inline-api-key`) |
| `--api-key-file` | `TRANSCRIBE_API_KEY_FILE` | (none) | File with API keys, one per line |
| `--allow-inline-api-key` | `TRANSCRIBE_ALLOW_INLINE_API_KEY` | off | Accept keys passed inline, which are visible in process arguments and the environment |
| `--health-details` | `TRANSCRIBE_HEALTH_DETAILS` | off | Add backend and model ids to the unauthenticated `/health` response |
| `--language` | `TRANSCRIBE_LANGUAGE` | auto-detect | Default transcription language |
| `--chunk-max-sec` | `TRANSCRIBE_CHUNK_MAX_SEC` | `25` | Max chunk length in seconds for long-form audio (lowered to the model's own limit when it reports a shorter one) |
| `--stream-window-sec` | `TRANSCRIBE_STREAM_WINDOW_SEC` | `5` | Commit window in seconds for WebSocket streaming; capped by `--chunk-max-sec` |
| `--stream-hop-sec` | `TRANSCRIBE_STREAM_HOP_SEC` | `1` | Interval between tentative WebSocket hypotheses |
| `--vad-threshold` | `TRANSCRIBE_VAD_THRESHOLD` | `0.01` | Energy VAD threshold for chunk splitting |
| `--vad-model` | `TRANSCRIBE_VAD_MODEL` | (none) | Silero VAD model (GGUF or whisper.cpp `.bin`); see [Skipping silence](#skipping-silence) |
| `--silero-threshold` | `TRANSCRIBE_SILERO_THRESHOLD` | `0.5` | Silero speech probability threshold, in `(0, 1]` |
| `--silero-min-override-threshold` | `TRANSCRIBE_SILERO_MIN_OVERRIDE_THRESHOLD` | `0.01` | Minimum threshold accepted from a per-request VAD override |
| `--vad-overrides` | `TRANSCRIBE_VAD_OVERRIDES` | `on` | Allow per-request VAD mode and parameter overrides; `off` rejects `vad` and `vad[...]` fields with `400` |
| `--silero-neg-threshold` | `TRANSCRIBE_SILERO_NEG_THRESHOLD` | `-1` | Silero exit threshold; `-1`, `auto`, or `none` uses the native automatic value |
| `--silero-min-speech-ms` | `TRANSCRIBE_SILERO_MIN_SPEECH_MS` | `250` | Minimum detected speech duration in milliseconds (0-60000) |
| `--silero-min-silence-ms` | `TRANSCRIBE_SILERO_MIN_SILENCE_MS` | `100` | Minimum silence duration in milliseconds (0-60000) |
| `--silero-speech-pad-ms` | `TRANSCRIBE_SILERO_SPEECH_PAD_MS` | `1000` | Speech padding in milliseconds (0-60000); less can remove pauses and change transcript text |
| `--silero-max-speech-ms` | `TRANSCRIBE_SILERO_MAX_SPEECH_MS` | `0` | Maximum speech duration in milliseconds (0-60000); `0` means unlimited |
| `--max-upload-mb` | `TRANSCRIBE_MAX_UPLOAD_MB` | `256` | Max upload size in megabytes ([why 256](#upload-size-and-memory)) |
| `--pnc` | `TRANSCRIBE_PNC` | model default | Punctuation and capitalization: `on` or `off` |
| `--itn` | `TRANSCRIBE_ITN` | model default | Inverse text normalization ("twenty five" -> "25"): `on` or `off` |
| `--no-gpu` | `TRANSCRIBE_NO_GPU` | off | Disable GPU inference |
| `--no-mmap` | none | off | Copy model weights instead of memory-mapping them; `TRANSCRIBE_NO_MMAP=1` also works |
| `--device` | (none) | (none) | Load models on this exact compute device index (see `--list-devices`). Flag only, no environment variable: indices are process-local (see "Linking modes") and must not outlive the process in a config file |
| `--list-devices` | (none) | off | Print the enumerated compute devices and exit, without loading a model |
| `--engine` | `TRANSCRIBE_ENGINE` | `transcribe` | Inference engine (`transcribe`, or `fake` for testing) |
| `--worker-mode` | `TRANSCRIBE_WORKER_MODE` | See below | On-demand launch mode (Unix): `supervised` or `direct` |
| `--idle-timeout` | `TRANSCRIBE_IDLE_TIMEOUT` | unset | Default seconds before an idle worker exits; `0` disables idle exit |
| `--idle-timeout-loaded` | `TRANSCRIBE_IDLE_TIMEOUT_LOADED` | inherit | Override idle seconds when models are loaded |
| `--idle-timeout-unloaded` | `TRANSCRIBE_IDLE_TIMEOUT_UNLOADED` | inherit | Override idle seconds when no models are loaded |
| `-v`, `--verbose` | `TRANSCRIBE_VERBOSE` | off | Verbose (debug) logging |

Logging uses `tracing`; `RUST_LOG` overrides the level chosen by `-v`.
Diagnostics from the native library (transcribe.cpp and ggml) are routed
into the same subscriber under the `transcribe_cpp` target, so
`RUST_LOG=info,transcribe_cpp=warn` keeps the model-load chatter out of the
server log.

### On-demand FFmpeg decoding (Linux)

The default `audio-ffmpeg` build still links the decoder directly. To defer
loading FFmpeg and its dependencies until the first upload that needs them,
package the decoder separately. For example, in a Linux image build:

```sh
cargo build --release --locked -p transcribe-decoder
install -Dm755 target/release/libtranscribe_decoder.so /opt/transcribe/lib/libtranscribe_decoder.so
cargo build --release --locked --no-default-features --features engine-transcribe,lazy-ffmpeg --bin transcribe-server
```

Ship both artifacts from the same revision, plus the usual FFmpeg runtime
libraries. To choose another trusted install location, set the absolute
`TRANSCRIBE_DECODER_PATH` **when compiling the server**. 16 kHz mono PCM16
or float32 WAV is decoded natively. Other formats load the plugin once per
process. A missing plugin leaves native WAV working but makes fallback
requests fail; it does not silently disable decoding.

### On-demand inference (Unix)

With no worker mode or timeout configured the server loads models eagerly,
as before. Specifying any timeout (even zero) opts into on-demand inference;
the default launch mode in that case is `supervised`.

`--idle-timeout` sets the default for both model states. A state-specific
setting overrides it regardless of argument order. An explicit `0` means
**never exit due to idleness in that state**. If neither value is set for a
state, its timeout is disabled. Model loading, active or queued inference, and
open transcription WebSockets are not idle time. Examples:

- `--idle-timeout 300`: exit after five idle minutes in either state.
- `--idle-timeout 300 --idle-timeout-unloaded 15`: retire a probe-only worker
  after 15 seconds, but keep loaded models for five idle minutes.
- `--worker-mode direct --idle-timeout-loaded 300`: one process binds and
  serves HTTP without forking. It waits indefinitely before the first load,
  then exits successfully after five loaded idle minutes. Pair this with a
  container restart policy such as `unless-stopped` to start a new unloaded
  server. Unlike supervised mode, the port may be unavailable during restart.

In supervised mode, a single-threaded supervisor
binds the public TCP socket once and sleeps without a worker until a TCP
connection is waiting. It then forks without accepting the connection. Only the
child starts an async runtime, accepts connections, and authenticates
requests. The first inference request loads the configured models in that
same child; concurrent requests wait for the same load. There is no HTTP
proxy or private socket directory.

An open transcription WebSocket keeps the models loaded until it closes.
When the timeout for its current state expires, the child drains its HTTP
connections and exits. The supervisor keeps the port
bound but does not fork again until another connection is waiting.
Idle keep-alive clients may need to reconnect. The worker reads the API
keys when it starts; restart the service to pick up changes to a key file.

To warm the worker without uploading audio, send a GET with the bare
`wakeup` query flag:

```sh
curl -fsS -H "Authorization: Bearer secret" \
  'http://127.0.0.1:8010/v1/models?wakeup'
```

This waits for the model list and resets the idle timer when it finishes.
The request requires the usual bearer key if authentication is configured.
Plain model listing returns configured aliases without loading the engine
or resetting the timer; the wake-up response includes the loaded model
metadata. Any connection, including a health probe, can start the HTTP
worker; `HEAD` requests and `/health` never load the models.
With on-demand inference enabled, `/health` (with `--health-details`) reports
`"backend":"on-demand"` and checks the listener, not model readiness.

## API

### Authentication

If at least one API key is configured, all `/v1/*` endpoints require
`Authorization: Bearer <key>`; `/health` is always open and by default returns
only `{"status":"ok"}`. With no keys configured, authentication is disabled
entirely (llama.cpp style).

Prefer `--api-key-file` (or a systemd credential): `--api-key` and
`TRANSCRIBE_API_KEY` are readable in `ps` and `/proc/<pid>/environ`, so they are
refused unless `--allow-inline-api-key` is also given.

Errors use the OpenAI JSON shape:

```json
{"error": {"message": "...", "type": "invalid_request_error"}}
```

### POST /v1/audio/transcriptions

OpenAI-compatible multipart transcription. Fields:

| Field | Required | Description |
| --- | --- | --- |
| `file` | yes | Audio file (WAV fast path; anything libav can decode: mp3, ogg, webm, m4a, ...) |
| `model` | no | Model alias; unknown or missing alias falls back to the default (first) model |
| `language` | no | Language hint (e.g. `ru`); default from `--language`, else auto-detect |
| `response_format` | no | `json` (default), `verbose_json` or `text` |
| `pnc` | no | Punctuation and capitalization: `on`/`off`; default from `--pnc` |
| `itn` | no | Inverse text normalization: `on`/`off`; default from `--itn` |
| `vad`, `vad[mode]` | no | Silero mode: `silero` or `energy`; default follows whether `--vad-model` is loaded |
| `vad[...]` | no | Per-request Silero overrides: `threshold`, `neg_threshold`, `min_speech_ms`, `min_silence_ms`, `speech_pad_ms`, `max_speech_ms`; requires Silero mode and a loaded VAD model |

Unknown extra fields (`temperature`, `prompt`, ...) are ignored, like the
OpenAI API does. Long audio is split into chunks at energy-VAD silence points
and the chunk transcripts are joined. A chunk is at most `--chunk-max-sec`
seconds, and always stays inside the loaded model's own maximum
(`max_audio_sec` in [`/v1/models`](#get-v1models)) when that is shorter.
Handing a model a longer chunk is not a soft failure: the families that
enforce the limit refuse the whole chunk, and the ones that do not transcribe
it at a quality they were never trained for and say so only in a log line.

GigaAM since transcribe.cpp 0.5 reports no maximum and encodes audio past its
25 s training window in overlapping windows internally, so `--chunk-max-sec`
is a policy choice there (partials for streaming, memory, parallelism), not a
model limit. On the Q8_0 CPU build the default 25 s chunker stayed faster than
one long-form run on FLEURS Russian audio: 3.57 s vs 3.82 s at 33.8 s, 7.24 s
vs 7.91 s at 68 s, 31.4 s vs 32.9 s at 5 min, 188.6 s vs 211.9 s at 30 min,
and 377.6 s vs 429.7 s at 60 min. Normalized WER was identical on the
reference clips. The default therefore
remains chunked: it keeps sentence punctuation at chunk starts, emits
partials, and lets cancellation land between chunks. Raise `--chunk-max-sec`
above the input length to ask for a single long-form run.

The multilingual variant `gigaam-multilingual-large-ctc` (ru, en, kk, ky, uz)
runs through the same path, but no GGUF is published: convert it with the
upstream converter first. A language hint accepts those five codes and does
not change the output.

`pnc` and `itn` are an extension over the OpenAI shape (which has no field for
either) and accept `on`/`off`, `true`/`false`, `1`/`0`, `yes`/`no`; anything
else is a 400. Language codes (`language`, `target_language`) are matched
case-insensitively and trimmed, so `EN` and `en` name the same language. Leaving both unset keeps each model family's shipped behavior,
which is what its published accuracy was measured with. They are runtime
switches only some families implement (the library is asked what the loaded
model supports): a request for one on a model without the switch is
transcribed with the family default rather than rejected, so a server holding
several families does not have to special-case them per request.

```sh
curl -s -H "Authorization: Bearer secret" \
  -F model=ru -F file=@speech.ogg \
  http://127.0.0.1:8010/v1/audio/transcriptions
# {"text":"..."}

curl -s -H "Authorization: Bearer secret" \
  -F file=@speech.wav -F response_format=text \
  http://127.0.0.1:8010/v1/audio/transcriptions
# plain text transcript
```

#### Skipping silence

Some models write words that nobody said when they are given noise or a long
pause. With `--vad-model`, only the parts of an upload that contain speech are
transcribed, and an upload without speech returns an empty text. Times in
`verbose_json` still count from the start of the file. `/v1/audio/stream` does
not use the Silero model and continues to use energy-based chunk splitting.
Server-wide Silero settings apply to `/v1/realtime` committed turns, but
Realtime start frames do not currently accept per-request `vad[...]` overrides.

Server-wide Silero parameters default to threshold `0.5`, negative threshold
`-1` (native automatic), minimum speech `250 ms`, minimum silence `100 ms`,
speech padding `1000 ms`, and unlimited maximum speech. Padding preserves up
to one second of pause on each side of a speech region; less padding can remove
pauses and change transcript text. Millisecond values must be between 0 and
60000 (0 for maximum speech means unlimited).

A request can override server-wide `--silero-*` values with bracket fields.
Request values take precedence. `--silero-min-override-threshold` sets the
minimum threshold a request may provide (default `0.01`); a lower request value
returns `400`. This floor applies only to request overrides, not the
server-wide `--silero-threshold`. Overrides return `400` if the request selects
Energy mode or no VAD model is loaded. `--vad-overrides off` rejects any request
containing a `vad` or `vad[...]` field with `400`, including `vad=energy`,
`vad=silero`, and `vad[mode]`; the default is `on`. OpenAI SDK `extra_body` nested values
produce these bracket fields on the wire:

```sh
curl -s -F file=@meeting.wav \
  -F 'vad=silero' -F 'vad[threshold]=0.6' \
  -F 'vad[min_silence_ms]=150' \
  http://127.0.0.1:8010/v1/audio/transcriptions
```

Unknown keys inside `vad[...]` return `400`. Unknown top-level multipart fields
remain ignored. This is the wire format produced by the OpenAI SDK's `extra_body`
argument for nested objects:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8010/v1", api_key="secret")
with open("meeting.wav", "rb") as audio:
    client.audio.transcriptions.create(
        file=audio,
        model="default",
        extra_body={
            "vad": {
                "mode": "silero",
                "threshold": 0.6,
                "speech_pad_ms": 50,
            }
        },
    )
```

The SDK serializes the nested `vad` object as fields such as `vad[mode]`,
`vad[threshold]`, and `vad[speech_pad_ms]`.
When a VAD model is loaded and overrides are enabled, `vad=energy` remains
request-selectable and disables Silero speech-region filtering for that request;
there is no server option to forbid this mode choice except
`--vad-overrides off`, which rejects all `vad` and `vad[...]` fields. The Silero threshold is distinct from
`--vad-threshold`, which controls the existing energy chunker.

#### `response_format=verbose_json`

Adds the timestamps the model produced, in the OpenAI `verbose_json` shape:

```json
{
  "task": "transcribe",
  "language": "ru",
  "duration": 41.28,
  "text": "...",
  "segments": [
    {"id": 0, "start": 0.0, "end": 4.32, "text": "..."},
    {"id": 1, "start": 4.32, "end": 9.8, "text": "..."}
  ],
  "words": [
    {"word": "...", "start": 0.04, "end": 0.36}
  ]
}
```

- Times are seconds from the start of the **file**, not of the chunk the
  segment happened to fall into: long audio is transcribed chunk by chunk and
  each chunk's times are shifted back by that chunk's offset.
- `duration` is the length of the decoded audio, which can differ slightly
  from the duration the container advertises.
- `segments` is always present. Models that report no segment rows of their
  own get one segment per chunk instead, spanning that chunk.
- `words` is present only when the model produced word rows. GigaAM produces
  token rows at 40 ms, not words; they are not mapped into `words` because a
  token is a subword or character, not a word. Whisper models report segments
  only. The server asks for the finest granularity the loaded model advertises
  and passes on whatever comes back.
- Per-token confidence is available from the library but is not exposed:
  the OpenAI shape has no field for it.

```sh
curl -s -H "Authorization: Bearer secret" \
  -F file=@meeting.wav -F response_format=verbose_json \
  http://127.0.0.1:8010/v1/audio/transcriptions
```

### POST /v1/audio/translations

The OpenAI translation route: the same request shape as
`/v1/audio/transcriptions`, but the model is asked to translate the speech
instead of transcribing it. `response_format=verbose_json` reports
`"task": "translate"`.

| Field | Required | Description |
| --- | --- | --- |
| `file` | yes | Audio file, as for transcriptions |
| `model` | no | Model alias |
| `target_language` | no | Language to translate into (extension, see below) |
| `language` | no | Hint for the language of the audio (extension) |
| `response_format` | no | `json` (default), `verbose_json` or `text` |
| `pnc`, `itn` | no | As for transcriptions |

The OpenAI API always translates into English and has neither field;
transcribe.cpp model families differ in what they can produce, so
`target_language` picks a target on families that offer a choice and
`language` hints at the source. Leaving both unset is the OpenAI behavior:
the model translates into whatever it was trained to produce (English, for
whisper).

A model that cannot translate at all, or that lists its targets and does not
list the requested one, is a 400 rather than a silently transcribed answer —
the caller asked for a translation and would otherwise get source-language
text back without knowing. The answer comes from the model alias alone, before
the upload is decoded. A model that advertises no target list has not claimed
it has none, so an explicit `target_language` is passed through to the library,
which knows what it accepts.

In `verbose_json`, `language` is the language of the text that came back: the
requested target, or the model's single advertised target when the request
named none, and `unknown` when neither says — which is what a model that
advertises no targets at all (whisper, which always produces English) reports
for a request that named none. It is never the detected source language, which
for a translation would label the answer wrongly.

```sh
curl -s -H "Authorization: Bearer secret" \
  -F file=@speech.ogg \
  http://127.0.0.1:8010/v1/audio/translations
```

#### Cancellation

A client that hangs up mid-request has its transcription aborted rather than
finished into a closed connection: the engine slot and the CPU it was holding
go back to requests that still have someone waiting. This needs the model
family to honor the library's abort callback; a family that does not runs to
completion as before.

The WebSocket endpoint aborts the same way when its connection drops, but only
between chunks -- the chunk being transcribed when the socket closed still
finishes.

#### Upload size and memory

`--max-upload-mb` defaults to 256. The sizing case is a full meeting or
lecture recording: one hour of 16 kHz mono 16-bit WAV — what a conference
recorder such as BigBlueButton hands over — is about 110 MB, so 256 MB covers
roughly two hours of the bulkiest input the server accepts. The same length in
a compressed container (opus, mp3, m4a) is an order of magnitude smaller, so
the limit only ever binds on raw WAV.

The limit is also the memory guard, because the request body is buffered
whole: the multipart field is collected into one buffer, and everything except
the 16 kHz mono WAV fast path is decoded from that buffer in memory. libav
reads a cursor that copies the buffer, so the body exists twice while a decode
runs; peak resident memory per in-flight upload is therefore about twice the
body size plus the decoded PCM (16 kHz mono f32 = 3.8 MB per minute, ~230 MB
per hour). A decode that libav never returns from is abandoned after two
minutes: its thread and both buffers stay alive until the codec returns
(bounded by the decode pool), and further uploads are refused with 503 once
that pool is full. Raise the limit only together with the RAM to back it.

### WS /v1/realtime

Transcription over the OpenAI Realtime API, for clients that record from a
microphone. Each committed turn uses the loaded server-wide Silero VAD model and
`--silero-*` / `TRANSCRIBE_SILERO_*` parameters; Realtime start frames do not
currently accept per-request `vad[...]` overrides. `?model=` picks the model.
Send `input_audio_buffer.append` events
with base64 PCM16 (16 kHz mono) and `input_audio_buffer.commit` when the speaker
is done; the text arrives as
`conversation.item.input_audio_transcription.completed`.

The server does not detect the end of speech itself, and it has nothing to
answer with: `response.create` is ignored.

As many sessions run at once as `--parallel` allows, and at least two. One more
is refused with 503.

### WS /v1/audio/stream

Streaming transcription over WebSocket. Control frames are JSON text:

```
client -> {"type":"start","model":"<alias>"?,"language":"ru"?,"pnc":true?,"itn":false?}
client -> binary PCM16LE mono 16 kHz frames (any framing)
client -> {"type":"stop"}
server -> {"type":"tentative","text":"...","committed":"...","tentative":"..."}  per hop
server -> {"type":"partial","text":"...","committed":"...","tentative":""}      per drained chunk
server -> {"type":"final","text":"...","committed":"...","tentative":""}        on stop, then closes
server -> {"type":"error","message":"..."}                                      on any error, then closes
```

`pnc` and `itn` are booleans here (the JSON frame has no reason to spell them
as words) and mean exactly what the `pnc`/`itn` multipart fields mean above,
including the fall back to `--pnc`/`--itn`.

Binary frames are only valid after `start` and must contain a whole number of
PCM16LE samples: a dangling odd byte is a protocol error.

If `/v1/models` reports `supports_streaming` for the resolved model, the
server feeds PCM straight into the family's native stream and uses the
model's own committed/tentative split; the fallback below is only for models
without one. GigaAM 0.5 has no native stream (its encoder is not causal), so
it always takes the fallback.

Streaming commits in windows of `min(--chunk-max-sec, --stream-window-sec)`
seconds, cut at a VAD-detected silence when there is one (otherwise at the
window edge). A `partial` frame is a committed chunk: its `text` is that
chunk's transcript, so a client that appends `partial.text` keeps the old
behaviour. `committed` is the frozen prefix for the whole session and
`tentative` is empty there.

Between commits, at most once per `--stream-hop-sec`, the server re-decodes
only the uncommitted tail and sends a `tentative` frame. Its `text` and
`tentative` are the volatile hypothesis, while `committed` is unchanged. This
is not a full re-decode of the session: the tail is bounded by the commit
window, so the cost per hop stays constant. A client that wants a flicker-free
display renders `committed + tentative` and ignores `tentative` frames if it
only knows the old protocol.

A word prefix that two consecutive tail hypotheses agree on is committed
before the window fills. When the model's timestamps place that prefix in the
audio, its samples are dropped and the prefix is sent as a `partial` frame
(just like a window chunk) so `partial.text` and `committed` both advance and
the next tail decode starts after it. Models that cannot place the prefix keep
it display-only in `committed` and keep the audio buffered.

On `stop`, the remainder is committed and `final.text` is `committed +` that
remainder, joined with a single space (empty chunk transcripts are skipped).

### GET /v1/models

OpenAI-style model list. The three OpenAI keys are always present; what the
library reports about each loaded model rides along with them, so a client can
pick a model by what it can do instead of by naming convention. A property the
model does not report is omitted rather than sent empty. In
[on-demand mode](#on-demand-inference-unix), a plain GET lists only the
configured aliases; add `?wakeup` for loaded model metadata.

```json
{"object":"list","data":[{
  "id":"ru","object":"model","owned_by":"transcribe-server",
  "arch":"gigaam","languages":["ru"],
  "supports_translate":false,
  "supports_long_form":true
}]}
```

| Key | Meaning |
| --- | --- |
| `arch` | Model architecture as the library names it (`gigaam`, `whisper`, ...) |
| `languages` | Language codes the model handles; absent when it enumerates none (typical for monolingual models) |
| `supports_translate` | Whether the model can translate at all |
| `translate_target_languages` | Targets it can translate into; absent means "whatever it was trained to produce" |
| `max_audio_sec` | Longest audio one inference call may take; absent when the model sets no limit of its own |
| `supports_streaming` | Present and true when the family implements the native incremental stream API |
| `supports_long_form` | Present and true when the model handles audio beyond its native window in one run |

### GET /health

Unauthenticated liveness endpoint. By default it says nothing about the
deployment:

```json
{"status":"ok"}
```

`--health-details` adds the backend and model ids:

```json
{"status":"ok","backend":"cuda","models":["ru"]}
```

Any client that can reach the port can read those, which is why they are
opt-in.

## Open WebUI

In Admin Panel -> Settings -> Audio -> Speech-to-Text:

- Speech-to-Text Engine: `openai`
- API Base URL: `http://host.containers.internal:8010/v1`
  (Open WebUI in a container reaching transcribe-server on the host; use the
  real host/port otherwise)
- API key: one of the configured keys (any non-empty value if auth is
  disabled)
- STT Model: a configured model alias (an unknown value falls back to the
  default model, so it can be left as-is)

Open WebUI sends standard OpenAI multipart requests (`file` + `model`), which
is exactly the contract above. If the server listens on `127.0.0.1` only, a
containerized Open WebUI needs the host gateway mapping
(`--add-host=host.containers.internal:host-gateway` for podman/docker).

## Deployment (systemd)

Host deployment in the same style as llama-server. Files in `packaging/`.
The unit is a systemd template (`transcribe-server@.service`): every instance
`<name>` is configured by `/etc/transcribe/<name>.env`, so several models can
run side by side on different ports. The env files are not shipped by the
packages — the administrator creates them, starting from the commented
`packaging/gigaam.env.example` (the ALT package installs it as documentation
under `/usr/share/doc/transcribe-server`).

The unit is hardened: it runs as a dynamic unprivileged user
(`DynamicUser=yes`, `NoNewPrivileges=true`, `ProtectSystem=strict`), so model
files under `/var/lib/transcribe/models` must be readable by that user
(world-readable models are fine).

API keys are optional. `/etc/transcribe/<name>.api-keys` (one key per line)
stays root-owned `0640` and systemd hands the service a copy via
`LoadCredential=`; the unit also carries `SetCredential=api-keys:\n`, which
systemd uses as the fallback when that file does not exist. So an instance
without a key file starts fine and serves anonymously — the default `127.0.0.1`
bind. Adding or removing the file only needs a restart of the instance.

The fallback value is a single newline rather than nothing on purpose: systemd
ignores a `SetCredential=` with an empty value outright, and the instance then
fails to start with `status=243/CREDENTIALS` when the key file is absent. A
newline is skipped by the key parser, so it configures no key.

```sh
# 1. Build and install the binary
cargo build --release --features engine-transcribe
install -m 755 target/release/transcribe-server /usr/bin/transcribe-server

# 2. Unit
install -m 644 packaging/transcribe-server@.service /etc/systemd/system/
systemctl daemon-reload

# 3. Per-instance config: environment file
mkdir -p /etc/transcribe /var/lib/transcribe/models
install -m 640 packaging/gigaam.env.example /etc/transcribe/gigaam.env
# edit /etc/transcribe/gigaam.env (model path, host, port)

# 4. Optional: require API keys for this instance (skip for anonymous access)
install -m 640 /dev/null /etc/transcribe/gigaam.api-keys
# put one API key per line into /etc/transcribe/gigaam.api-keys

# 5. Start
systemctl enable --now transcribe-server@gigaam
curl -s http://127.0.0.1:8010/health
```

A second instance is just another env file with a different
`TRANSCRIBE_PORT`:

```sh
# /etc/transcribe/whisper.env -> TRANSCRIBE_PORT=8011, Whisper model path
systemctl enable --now transcribe-server@whisper
```

## License

MIT — see [LICENSE](LICENSE).
