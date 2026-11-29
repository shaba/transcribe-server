# Packaging notes

The service template is `transcribe-server@.service`; `gigaam.env.example` is
a starting point for `/etc/transcribe/<instance>.env`.

## Optional lazy FFmpeg decoder

The default build links FFmpeg (`audio-ffmpeg`). The alternative `lazy-ffmpeg`
build loads the fallback decoder as a shared plugin on the first request that
needs it, keeping libav out of the server's startup.

Build the two artifacts from the same revision:

```sh
cargo build --release --locked -p transcribe-decoder
install -Dm755 target/release/libtranscribe_decoder.so \
    /opt/transcribe/lib/libtranscribe_decoder.so

cargo build --release --locked --no-default-features \
    --features engine-transcribe,lazy-ffmpeg --bin transcribe-server
```

- The plugin exports the versioned entry point `ts_decode_16k_v1`.
- The default absolute path is `/opt/transcribe/lib/libtranscribe_decoder.so`.
  Set `TRANSCRIBE_DECODER_PATH` to another absolute path **when compiling the
  server**; it is not a runtime variable.
- `lazy-ffmpeg` requires `--no-default-features`; enabling both decoder modes
  is a compile error.
- 16 kHz mono PCM16/float32 WAV still uses the native fast path. If the plugin
  is missing, native WAV keeps working and other uploads return 500.
- The plugin file must be a regular file, owned by root or the service user,
  and not group/world-writable. On Linux the server opens it with
  `O_NOFOLLOW` and loads it through `/proc/self/fd`.

The runtime needs the usual FFmpeg shared libraries; the plugin does not
bundle them.
