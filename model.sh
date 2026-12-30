#!/usr/bin/env bash
# Starts the vision model on this computer. Only this computer can reach it.
#   bash model.sh          start it (the first time, it downloads about 3.4 GB)
#   bash model.sh logs     see what it's doing
#   bash model.sh stop     stop it and free the memory
# SteamOS: llama.cpp's own Vulkan container, run by Podman, which SteamOS comes with.
# Mac: llama.cpp and the model from `coop-player download vision`, or llama.cpp from Homebrew.
set -euo pipefail
name=coop-model
model=${COOP_MODEL:-unsloth/Qwen3.5-4B-GGUF:Q4_K_M}
options=(-hf "$model" -ngl 99 -c 8192 --parallel 1 --jinja --port 8080)

if [ "$(uname)" = Darwin ]; then
    cd "$(dirname "$0")"
    server=$(ls models/llama-*/llama-server 2>/dev/null | tail -1 || true)
    server=${server:-$(command -v llama-server || true)}
    if [ -z "$server" ]; then
        echo "This needs the model and llama.cpp. To get both: .venv/bin/coop-player download vision"
        exit 1
    fi
    if [ -z "${COOP_MODEL:-}" ] && [ -f models/Qwen3.5-4B-Q4_K_M.gguf ]; then
        options=(-m models/Qwen3.5-4B-Q4_K_M.gguf --mmproj models/mmproj-F16.gguf "${options[@]:2}")
    fi
    echo "Starting $model. Leave this window open, and press Ctrl+C to stop."
    exec "$server" "${options[@]}" --host 127.0.0.1
fi

if ! command -v podman >/dev/null; then
    echo "This needs Podman, which SteamOS normally includes."
    exit 1
fi
case ${1:-start} in
    stop) podman stop "$name" ;;
    logs) podman logs --tail 40 -f "$name" ;;
    start)
        podman run -d --replace --name "$name" --device /dev/dri \
            -p 127.0.0.1:8080:8080 -v coop-models:/models -e LLAMA_CACHE=/models \
            ghcr.io/ggml-org/llama.cpp:server-vulkan "${options[@]}" --host 0.0.0.0 >/dev/null
        echo "Starting $model. Watch it with: bash model.sh logs"
        ;;
    *)
        echo "Use: bash model.sh [stop|logs]"
        exit 1
        ;;
esac
