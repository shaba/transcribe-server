FROM docker.io/library/rust:1.93-bookworm@sha256:1d33950f982ca6411f5e0ee4850be46e03f066f1a9efaeb41922a0e59497c9c2 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake libclang-dev libavcodec-dev libavformat-dev libavutil-dev libswresample-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY decoder ./decoder
# Don't tune the distributed binary for the build host's instruction set.
RUN TRANSCRIBE_CMAKE_ARGS="-DTRANSCRIBE_X86_CONSERVATIVE=ON -DGGML_NATIVE=OFF" \
    cargo build --release --locked --features engine-transcribe --bin transcribe-server

FROM docker.io/library/debian:bookworm-slim@sha256:311f7a192fd9a92b165a86b32fa3aae9005b11849bfb1db2d4fd784559ee464f
RUN apt-get update && apt-get install -y --no-install-recommends \
        libavcodec59 libavformat59 libavutil57 libswresample4 libstdc++6 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/target/release/transcribe-server /usr/local/bin/
USER 65532:65532
ENV TRANSCRIBE_HOST=0.0.0.0
EXPOSE 8010
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s \
    CMD curl -fsS http://127.0.0.1:8010/health || exit 1
ENTRYPOINT ["/usr/local/bin/transcribe-server"]
