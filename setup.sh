#!/usr/bin/env bash
# Sets up the project on a Mac, a Steam Machine or a Steam Deck: bash setup.sh
# Everything goes into this folder (.venv). Nothing on the system is changed.
set -euo pipefail
cd "$(dirname "$0")"

python=""
for name in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$name" >/dev/null 2>&1 &&
        "$name" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
        python=$name
        break
    fi
done
if [ -z "$python" ]; then
    echo "This needs Python 3.10 or newer, and the one here is older or missing."
    [ "$(uname)" = Darwin ] && echo "On a Mac, run: brew install python   (or get it from python.org)"
    exit 1
fi

echo "1/3  Making a private Python folder with $("$python" --version)"
"$python" -m venv .venv
echo "2/3  Installing what the project needs (a minute or two)"
.venv/bin/python -m pip install --quiet --disable-pip-version-check -e ".[dev]"
echo "3/3  Checking that it works"
.venv/bin/python -m pytest -q -m "not slow"

echo
if [ "$(uname)" = Darwin ]; then
    cat <<'NEXT'
Ready. Next:

  1. See it play: docs/MAC.md, "The practice ship".
  2. Put it on your Steam Machine: docs/STEAMOS.md.
  3. Go on in Claude Code: open this folder and paste the message from START_HERE.md.
NEXT
else
    cat <<'NEXT'
Ready. Next, on this machine:

  bash model.sh                                          start the vision model
  .venv/bin/coop-player feed --capture gamescope --ask 5   with a game running

docs/STEAMOS.md explains what you should see.
NEXT
fi
