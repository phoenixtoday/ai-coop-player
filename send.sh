#!/usr/bin/env bash
# Copies this project from the Mac to the Steam Machine (or Steam Deck) over your home network.
#   bash send.sh deck@192.168.0.50 --setup     the first time
#   bash send.sh deck@192.168.0.50             after you change something
set -euo pipefail
cd "$(dirname "$0")"
if [ $# -lt 1 ]; then
    echo "Give the machine's address, like: bash send.sh deck@192.168.0.50 --setup"
    exit 1
fi
where=$1
export COPYFILE_DISABLE=1 # keep Mac-only helper files out
tar -czf - --exclude ./.venv --exclude ./.git --exclude ./screenshots --exclude ./feed --exclude ./models \
    --exclude '*.egg-info' --exclude __pycache__ --exclude '.*_cache' . |
    ssh "$where" 'mkdir -p ai-coop-player && tar -xzf - -C ai-coop-player'
echo "Copied to the ai-coop-player folder in its home folder."
if [ "${2:-}" = "--setup" ]; then
    ssh -t "$where" 'cd ai-coop-player && bash setup.sh'
fi
