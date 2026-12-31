"""Fetches the models into the project's `models` folder and checks every file it gets."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import NamedTuple

EARS = "sherpa-onnx-moonshine-base-en-quantized-2026-02-27"  # MIT
VAD = "silero_vad.onnx"  # MIT
VOICE = "vits-piper-en_US-kristin-medium-int8"  # public domain recordings
VISION, VISION_EYES = "Qwen3.5-4B-Q4_K_M.gguf", "mmproj-F16.gguf"  # Apache-2.0

SPEECH = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
QWEN = "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main"
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13810"


class File(NamedTuple):
    url: str
    sha256: str
    makes: str  # what exists in the folder once this is done
    megabytes: int


VOICE_FILES = [
    File(
        f"{SPEECH}/asr-models/{EARS}.tar.bz2",
        "43232c1d13013d37317163baec3135bd771a186a4356f28c889bab453bb0e891", EARS, 111,
    ),
    File(
        f"{SPEECH}/asr-models/{VAD}",
        "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6", VAD, 1,
    ),
    File(
        f"{SPEECH}/tts-models/{VOICE}.tar.bz2",
        "16289d7ee8e6b2311a0a0af6531a55f498f82499644a1bb6fddb991fe6fa950c", VOICE, 21,
    ),
]  # fmt: skip
VISION_FILES = [
    File(
        f"{QWEN}/{VISION}",
        "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4", VISION, 2740,
    ),
    File(
        f"{QWEN}/{VISION_EYES}",
        "cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864", VISION_EYES, 672,
    ),
]  # fmt: skip
MAC_SERVER = File(
    f"{LLAMA}/llama-b13810-bin-macos-arm64.tar.gz",
    "cd053a6d0989273f9527c96f09f9de423dabf3940d7a9f6f1572f6f0f812c192", "llama-b13810", 17,
)  # fmt: skip


def folder() -> Path:
    if path := os.environ.get("COOP_MODELS"):
        return Path(path)
    return Path(__file__).resolve().parents[3] / "models"


def have_voice() -> bool:
    return all((folder() / f.makes).exists() for f in VOICE_FILES)


def wanted(what: str) -> list[File]:
    files = VOICE_FILES if what in ("voice", "all") else []
    if what in ("vision", "all"):
        if sys.platform != "darwin":  # model.sh gets its own there, inside a container
            print("On SteamOS and Linux, `bash model.sh` downloads the vision model.")
        else:
            files = [*files, *VISION_FILES]
            if platform.machine() == "arm64":
                files = [*files, MAC_SERVER]
    return files


def fetch(file: File, where: Path) -> bool:
    """Downloads, checks and unpacks one file. False if it was there already."""
    if (where / file.makes).exists():
        return False
    where.mkdir(parents=True, exist_ok=True)
    part = where / (file.makes + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(file.url, timeout=60) as r, part.open("wb") as out:
        while block := r.read(1 << 20):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != file.sha256:
        part.unlink()
        raise RuntimeError(f"{file.url} isn't the file we expected, so it was thrown away")
    if file.url.endswith((".tar.bz2", ".tar.gz")):
        with tarfile.open(part) as tar:
            tar.extractall(where, filter="data")
        part.unlink()
    else:
        part.replace(where / file.makes)
    return True


def download(what: str = "all") -> None:
    for file in wanted(what):
        print(f"{file.makes} ({file.megabytes} MB)...", flush=True)
        print("  done" if fetch(file, folder()) else "  already here", flush=True)
