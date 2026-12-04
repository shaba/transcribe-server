#!/usr/bin/env bash
# Opt-in GPU end-to-end test. No models or audio are downloaded.
set -euo pipefail
if [ "$#" -ne 5 ]; then
    echo "Usage: $0 vulkan|rocm IMAGE MODEL.gguf SPEECH.wav EXPECTED_TEXT" >&2
    exit 2
fi
backend=$1 image=$2 model=$(realpath "$3") audio=$(realpath "$4") expected=$5
case "$backend" in vulkan|rocm) ;; *) echo "Unknown backend: $backend" >&2; exit 2;; esac
if [ -z "$expected" ]; then echo "EXPECTED_TEXT must not be empty" >&2; exit 2; fi
render=${RENDER_DEVICE:-/dev/dri/renderD128}
device=${DEVICE_INDEX:-0}
args=(--device "$render" --group-add "$(stat -c %g "$render")")
if [ "$backend" = rocm ]; then
    args+=(--device /dev/kfd --group-add "$(stat -c %g /dev/kfd)")
fi
name="transcribe-gpu-smoke-$$"
container_id=
cleanup() { if [ -n "$container_id" ]; then docker rm -f "$container_id" >/dev/null 2>&1 || true; fi; }
trap cleanup EXIT
container_id=$(docker run -d --name "$name" "${args[@]}" -p 127.0.0.1::8010 \
    --mount "type=bind,src=$model,dst=/model.gguf,readonly" \
    "$image" -m /model.gguf --device "$device" --health-details)
port=$(docker port "$name" 8010/tcp | sed 's/.*://')
health=
for _ in $(seq 1 120); do
    if health=$(curl -fsS "http://127.0.0.1:$port/health" 2>/dev/null); then break; fi
    if [ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]; then
        docker logs "$name" >&2; exit 1
    fi
    sleep 1
done
if [ -z "$health" ]; then
    echo "Timed out waiting for GPU server health after 120 seconds" >&2
    docker logs "$name" >&2
    exit 1
fi
HEALTH="$health" BACKEND="$backend" python3 -c 'import json,os,re; h=json.loads(os.environ["HEALTH"]); assert h["status"] == "ok" and re.fullmatch(re.escape(os.environ["BACKEND"]) + r"[0-9]+", h["backend"], re.I), h'
response=$(curl -fsS --max-time 300 -F "file=@$audio" "http://127.0.0.1:$port/v1/audio/transcriptions")
RESPONSE="$response" EXPECTED="$expected" python3 -c 'import json,os; t=json.loads(os.environ["RESPONSE"])["text"]; assert os.environ["EXPECTED"].casefold() in t.casefold(), t; print("transcript:", t)'
printf 'PASS: %s backend and transcription\n' "$backend"
