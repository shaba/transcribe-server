# NEWS

Notable changes per release. The release page on each forge is this file's
section for that tag, published by CI; see `tools/release-notes.sh`.

Written by hand: what matters in a release is usually the sentence a commit
list cannot produce -- which library version this one now requires, which
default changed under you. Commits carry the detail, this carries the point.

## 0.0.9

Built on transcribe.cpp 0.6.0, and requires it. Adds the OpenAI Realtime API,
Silero VAD speech detection, several models from one setting, and container
images for AMD GPUs.

### Requires

- `transcribe-cpp` 0.6.0 (libtranscribe 0.6.0), up from 0.5.2. Before 1.0 the
  Rust crate and the native library must share a base version: the bindings
  compare the two at the first model load and refuse a mismatch. A 0.0.9 server
  linked against a 0.5.x system prefix (`TRANSCRIBE_DIR`, mode 3 in the README
  "Linking modes") therefore fails every model load with a version mismatch.
  System packages must move to libtranscribe 0.6.0 together with this
  release; rebuild the prefix from the 0.6.0 tag, or from a later `main` as
  long as the public header did not change.
- Library 0.6.0 itself adds Cohere Transcribe 2, GigaAM Multilingual-v2
  (offline), a diarize streaming API and metadata-only model loads. The server
  serves the new model families like any other. The diarize API and
  metadata-only loads are not exposed through its HTTP or WebSocket API.
- Rust 1.93 or newer, as before.
- Unchanged system audio dependencies: libavformat / libavcodec / libavutil /
  libswresample.

### Breaking changes

- None for API clients, with one exception: `-m`/`TRANSCRIBE_MODEL` values are
  now split on `;` and newlines, so an existing value containing those
  characters needs `--model-file` instead. Everything else below is opt-in or
  additive; the library version bump above is the other break, and packagers
  and builders against a system prefix are the ones who see it.

### New

- `/v1/realtime`: transcription over the OpenAI Realtime API, for clients
  that record from a microphone. The client sends `input_audio_buffer.append`
  events with base64 PCM16 (16 kHz mono) and `input_audio_buffer.commit` at
  the end of each turn; the transcript arrives as a
  `conversation.item.input_audio_transcription.completed` event.
  `session.update` sets the transcription language. The server does not detect
  the end of speech itself and has no model to answer with, so
  `response.create` is ignored. As many sessions run at once as `--parallel`
  allows, and at least two; one more is refused with 503. Each session
  transcribes a turn in `--chunk-max-sec` chunks as the audio arrives, so it
  holds about one chunk at a time. Server-wide Silero settings apply to
  committed turns; `session.update` does not accept per-request `vad[...]`
  overrides.
- Silero VAD: `--vad-model` (or `TRANSCRIBE_VAD_MODEL`) loads a Silero VAD
  model, as GGUF or whisper.cpp `.bin`. Batch transcriptions then decode only
  the regions that contain speech: an upload without speech returns an empty
  text, and `verbose_json` times still count from the start of the file.
  Regions are padded, merged at short pauses and capped at two per chunk that
  the energy chunker would have produced, so one upload costs a bounded number
  of engine calls. The speech pass stops when the client disconnects.
  `/v1/audio/stream` keeps the energy chunker.
- Silero VAD parameters: `--silero-threshold`, `--silero-neg-threshold`,
  `--silero-min-speech-ms`, `--silero-min-silence-ms`, `--silero-speech-pad-ms`
  and `--silero-max-speech-ms` set the server-wide values, with
  `TRANSCRIBE_SILERO_*` as their environment variables. A request overrides
  them with multipart fields: `vad=silero` or `vad=energy` (equivalently,
  `vad[mode]`) selects the mode, and `vad[threshold]`, `vad[neg_threshold]`, `vad[min_speech_ms]`,
  `vad[min_silence_ms]`, `vad[speech_pad_ms]` and `vad[max_speech_ms]` set
  single parameters. `vad=silero` without a loaded VAD model is a 400, and so
  is a parameter override in Energy mode or without a loaded model. The OpenAI
  Python SDK sends these bracket fields when its `extra_body` carries a nested
  `vad` object. Two operator controls remain: `--vad-overrides off` rejects
  every `vad` and `vad[...]` field with 400, and
  `--silero-min-override-threshold` (default `0.01`) is the lowest threshold a
  request may send. Millisecond values must be from 0 to 60000. The server's
  default speech padding is 1000 ms rather than the native library's 30 ms:
  less padding can drop pauses and change the transcript.
- Several models can be configured from one setting. `-m`/`TRANSCRIBE_MODEL`
  values now
  also split on `;` and newlines, so one environment variable can list
  several models, which Compose users could not do before. `--model-file`
  reads one spec per line, like `--api-key-file`, and `--model-dir` scans a
  directory (not its subdirectories) for `.gguf` files and symlinks, taking
  the alias from the entry's own name. The three sources merge in that
  order; the first model is the default. A duplicate alias, or an empty
  alias or path, is a startup error.
- Container recipes for Vulkan and ROCm GPUs: `Dockerfile.vulkan` and
  `Dockerfile.rocm` join the CPU and CUDA recipes. The non-root container
  needs access to the host render node, and the ROCm image also needs
  `/dev/kfd`. `tools/gpu-smoke.sh` runs an image against a model and a
  recording and checks the backend that `/health` reports. The recipes were
  exercised on one Radeon RX 7900 XT; that is not a compatibility claim for
  other hardware or drivers.

## 0.0.8

### Requires

- `transcribe-cpp` 0.5.2 (libtranscribe 0.5.2). The 0.5.2 release added
  `device_uuid` to the device info struct, so the 0.5.1 bindings no longer
  match a 0.5.2 library; keep the crate and the native library on the same
  patch version. Builds against a system install (`TRANSCRIBE_DIR`) work as
  before (see "Linking modes" in the README).
- Rust 1.93 or newer, as before.
- Unchanged system audio dependencies: libavformat / libavcodec / libavutil /
  libswresample.

### Breaking changes

- Inline API keys are opt-in. `--api-key` and `TRANSCRIBE_API_KEY` are
  readable in `ps` and `/proc/<pid>/environ`, so the server refuses to start
  with them unless `--allow-inline-api-key` is also set. Use `--api-key-file`
  or a systemd credential instead.
- `/health` returns only `{"status":"ok"}`. The backend and model ids are
  behind the new `--health-details` flag: the endpoint is unauthenticated, so
  the default no longer tells a caller what is loaded. `/v1/models` is
  unchanged and still requires the bearer key when keys are configured.

### New

- Chunked WebSocket streaming commits an agreed word prefix before the commit
  window fills. When the model reports token timestamps, the prefix is placed
  in the audio, its samples are dropped, and the prefix is sent as a `partial`
  frame, so `partial.text` and `committed` both advance and the next tail
  decode starts after it. Models that cannot place the prefix keep it
  display-only and keep the audio buffered.
- A truncated or repetition-stopped decode now delivers the partial
  transcript it produced instead of closing with an empty final frame.

### Fixed

- A libav decode that never returns no longer holds a decode slot forever.
  The request gives up after two minutes, and a separate thread budget caps
  how many abandoned decodes can exist before new uploads are refused, so a
  crafted file cannot strand the shared blocking pool.
- The systemd unit sets `TimeoutStopSec=75` and `KillMode=mixed`, so a hung
  decode cannot keep an instance from stopping.

### Performance

- The chunked WebSocket fallback keeps the uncommitted tail in a shared
  buffer and hands the engine a range, instead of copying the whole tail on
  every tentative hop.

## 0.0.7

Internal refactoring; no user-facing behavior change.

### Changed

- The WebSocket handler has one receive/dispatch path and one frame
  constructor for both the native and chunked streams.
- Multipart handling is split into collection, validation, decode, chunking
  and rendering stages.
- The eager and on-demand routers share one body-limit/deadline/concurrency
  layer stack.
- Engine loading takes `LoadOptions` instead of five positional arguments;
  device lookup and validation are separate.
- The idle worker classifies its cached load attempt with `SlotState`, and
  `?wakeup` is parsed by axum's query extractor.
- One mutex-poison policy is used across the server.

### Performance

- The decoder reads uploads through `ffmpeg-next`'s in-memory `StreamIo`
  instead of writing every request to a tempfile. The decoder no longer
  depends on `tempfile` and a hard exit cannot leave an audio tempfile behind.

## 0.0.6

Patch release on top of 0.0.5.

### Changed

- Dependencies refreshed: tokio 1.54.1, clap 4.6.10, serde_json 1.0.154,
  thiserror 2.0.21, ffmpeg-next 9.1.0, libc 0.2.191, reqwest 0.13.5 and the
  rest of the lockfile.
- `--no-mmap` copies model weights into memory instead of memory-mapping them.
  `TRANSCRIBE_NO_MMAP=1` still works.
- `cargo check --no-default-features` no longer builds the decoder workspace
  member, so it really is an FFmpeg-free build. The decoder keeps its own
  clippy/test gates in CI.

### Security

- API keys are stored and compared as SHA-256 digests rather than plaintext.
- Container base images are pinned by digest; the CUDA build downloads a
  pinned `rustup-init` and verifies its SHA-256 instead of piping
  `sh.rustup.rs` into a root shell.

## 0.0.5

Built on transcribe.cpp 0.5.1. This jumps from 0.2: the Rust bindings split
their plain-data types into `transcribe-cpp-types`, model roles grew beyond
ASR, and GigaAM learned to window long audio internally.

### Requires

- `transcribe-cpp` 0.5.1 (libtranscribe 0.5.x); `transcribe-cpp-types` 0.5.1
  comes with it.
- Rust 1.93 or newer, as before.
- Unchanged system audio dependencies: libavformat / libavcodec / libavutil /
  libswresample.
- Model weights are memory-mapped by default. Replace a model file by writing
  a new file and renaming it over the old one; `TRANSCRIBE_NO_MMAP=1` forces a
  copy.

### New

- WebSocket streaming has a native path. A model whose `/v1/models` entry says
  `supports_streaming` is fed PCM directly; its committed/tentative split is
  sent as `partial` and `tentative` frames. Models without a native stream
  (GigaAM, whisper) use a bounded commit window: `--stream-window-sec`
  defaults to 5 s and `--stream-hop-sec` to 1 s, and only the uncommitted tail
  is re-decoded.
- GigaAM long-form input. transcribe.cpp 0.5 reports no audio maximum and
  encodes past the 25 s training window in overlapping windows internally.
  The default remains the external 25 s chunker: measured 5-14% faster than
  one long-form run from 33.8 s to 60 min with the same WER. Raise
  `--chunk-max-sec` above the input length to opt into one run.
- `/v1/models` reports `supports_streaming` and `supports_long_form`.
- On-demand inference: `--worker-mode`, `--idle-timeout`,
  `--idle-timeout-loaded` and `--idle-timeout-unloaded` keep the port bound
  without holding a model in memory between requests.
- Opt-in `lazy-ffmpeg` build: the FFmpeg fallback decoder is a shared plugin
  loaded on the first request that needs it.
- CPU and CUDA Docker images with a non-root user and a health check.

### Changed

- A native engine `Busy` answer is a 503; an ASR-incapable model is refused at
  load with `UnsupportedRole` instead of starting and failing every request.
- Decoded PCM containing NaN or infinity is rejected as a 400 before it
  reaches the engine.
- Request bodies have a ten-minute deadline and concurrent uploads are
  bounded; WebSockets have a start handshake timeout, an idle read timeout
  and a 4 MiB frame cap.
- `--features lazy-ffmpeg` must be combined with `--no-default-features`; the
  two decoder modes cannot be enabled together.

### Fixed

- A model-load failure is no longer reported as a generic 500 or echoed with
  its internal path; the detail stays in the log.
- The decoder plugin is opened with `O_NOFOLLOW`, checked for ownership and
  mode, and loaded through the verified descriptor on Linux.

## 0.0.4

Built on transcribe.cpp 0.2, and requires it: 0.2 removed the 0.1 device
symbols (`transcribe_backend_device_count` and friends), so this release links
against libtranscribe 0.2.x and will not link against 0.1.x.

### Requires

- `transcribe-cpp` 0.2.3 (libtranscribe 0.2.x)
- Unchanged system audio dependencies: libavformat / libavcodec / libavutil /
  libswresample. FFmpeg 7.1 and 8.1 are both supported.

### New

- `POST /v1/audio/translations`, the second OpenAI speech-to-text route. Beyond
  the OpenAI shape, which always translates into English, it accepts
  `target_language` and a `language` source hint; a model that cannot
  translate, or cannot translate into the requested target, is refused before
  the upload is decoded.
- `pnc` / `itn` toggles for punctuation-capitalization and inverse text
  normalization: `--pnc`/`--itn` set the deployment default, request fields
  (and the equivalent keys in the WebSocket start frame) override it per
  request. Unset keeps each model family's shipped behavior, and a family with
  no runtime switch is transcribed with its own default rather than refused.
- `GET /v1/models` reports what the library says about each loaded model:
  architecture, languages, translation targets, and the longest audio one call
  takes. A property the model does not report is omitted rather than sent
  empty.
- Chunking is bounded by the model's own window: `--chunk-max-sec` is lowered
  to the loaded model's maximum when that is shorter. Past that window a model
  either refuses the chunk outright or transcribes it at a quality it was never
  trained for.
- A client that hangs up mid-request has its run aborted, and its engine slot
  is released only when the run actually stops -- the slot no longer goes to
  the next request while the abandoned inference is still holding the model.
- `--device` and `--list-devices` for exact compute-device selection, which
  0.2's opaque device handles finally make expressible. An out-of-range index,
  or one that contradicts `--no-gpu`, is refused rather than silently falling
  back to automatic selection. `--device` is a flag with no environment
  variable on purpose: registry indices are rebuilt per process.
- libtranscribe and ggml diagnostics go through `tracing` under the
  `transcribe_cpp` target, so `RUST_LOG=info,transcribe_cpp=warn` quiets the
  model-load chatter.

### Also

- Dependencies refreshed: ffmpeg-next 9.0 (its resampler flush now drains
  buffered tail samples that used to be dropped), clap, thiserror,
  futures-util.
- `TRANSCRIBE_DIR` linking (mode 3 in the README) is in the crates.io release
  now, so building against a system libtranscribe no longer needs a downstream
  patch.

## 0.0.3

- Licensed MIT, copyright ALT Linux Team.

## 0.0.2

- `response_format=verbose_json` returns the timestamps the model produced, in
  the OpenAI shape: segments always, words when the model aligns them. Times
  are relative to the file, not to the chunk they fell into.
- The default upload limit is 256 MB, which covers roughly two hours of the
  bulkiest input the server accepts (16 kHz mono 16-bit WAV).

## 0.0.1

- First release: OpenAI-compatible `/v1/audio/transcriptions`, `/v1/models`
  and a WebSocket streaming endpoint on top of transcribe.cpp, with optional
  Bearer authentication and in-process audio decoding through system libav.
