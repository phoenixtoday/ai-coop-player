"""Ears and a voice, on the processor and on this computer. Sound is never saved or sent.

Speech is found by Silero VAD, understood by Moonshine and spoken by a Piper voice, all through
sherpa-onnx. English only for now.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

from .downloads import EARS, VAD, VOICE, folder

RATE, BLOCK = 16000, 512
LEAD = 0.3  # seconds before a sentence that we keep, since its first sound is easily cut off
ECHO = 0.4  # seconds after speaking before we trust the microphone again


class Transcriber:
    """Sound in, sentences out."""

    def __init__(self, where: Path | None = None) -> None:
        import sherpa_onnx as so

        where = where or folder()
        ears = where / EARS
        self._words = so.OfflineRecognizer.from_moonshine_v2(
            encoder=str(ears / "encoder_model.ort"),
            decoder=str(ears / "decoder_model_merged.ort"),
            tokens=str(ears / "tokens.txt"),
            num_threads=2,
        )
        silero = so.SileroVadModelConfig(
            model=str(where / VAD), min_silence_duration=0.45, max_speech_duration=12
        )
        config = so.VadModelConfig(silero_vad=silero, sample_rate=RATE)
        self._vad = so.VoiceActivityDetector(config, buffer_size_in_seconds=30)
        self._recent = np.zeros(0, np.float32)
        self._end = 0  # how many samples we've had, which is where _recent ends

    def feed(self, sound: np.ndarray) -> list[str]:
        """Takes 512 samples at 16 kHz. Returns whatever sentences just ended."""
        self._recent = np.concatenate([self._recent, sound])[-20 * RATE :]
        self._end += len(sound)
        self._vad.accept_waveform(sound)
        out = []
        while not self._vad.empty():
            stream = self._words.create_stream()
            part = self._vad.front
            end = part.start + len(part.samples)
            first = self._end - len(self._recent)
            begin = max(0, part.start - int(LEAD * RATE) - first)
            stream.accept_waveform(RATE, self._recent[begin : end - first])
            self._vad.pop()
            self._words.decode_stream(stream)
            if text := stream.result.text.strip():
                out.append(text)
        return out

    @property
    def hearing(self) -> bool:
        return self._vad.is_speech_detected()

    def reset(self) -> None:
        self._vad.reset()
        self._recent, self._end = np.zeros(0, np.float32), 0


class Voice:
    """Says lines one after another in the background."""

    def __init__(self, where: Path | None = None, play=None, steady: bool = False) -> None:
        import sherpa_onnx as so

        voice = (where or folder()) / VOICE
        vits = so.OfflineTtsVitsModelConfig(
            model=str(next(voice.glob("*.onnx"))),
            lexicon="",
            tokens=str(voice / "tokens.txt"),
            data_dir=str(voice / "espeak-ng-data"),
            **({"noise_scale": 0.0, "noise_scale_w": 0.0} if steady else {}),  # the same every time
        )
        model = so.OfflineTtsModelConfig(vits=vits, num_threads=2)
        self._tts = so.OfflineTts(so.OfflineTtsConfig(model=model))
        self._play = play or play_sound
        self.finished = lambda: None  # called after each line
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._until = float("inf") * -1
        self._busy = False
        self.errors: list[str] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def make(self, line: str) -> tuple[np.ndarray, int]:
        sound = self._tts.generate(line)
        return np.asarray(sound.samples, np.float32), sound.sample_rate

    def say(self, line: str) -> None:
        self._busy = True
        self._lines.put(line)

    @property
    def speaking(self) -> bool:
        """True until our own voice has died away, so the ears don't hear it as yours."""
        return self._busy or time.monotonic() < self._until

    def _run(self) -> None:
        while (line := self._lines.get()) is not None:
            try:
                self._play(*self.make(line))
            except Exception as exc:
                self.errors.append(f"{type(exc).__name__}: {exc}")
            self._until = time.monotonic() + ECHO
            self._busy = not self._lines.empty()
            self.finished()

    def close(self, wait: float = 5.0) -> None:
        """Finishes what it was saying, then stops."""
        self._lines.put(None)
        self._thread.join(wait)


def play_sound(sound: np.ndarray, rate: int) -> None:
    players = (
        [["afplay"]] if sys.platform == "darwin" else [["pw-play"], ["paplay"], ["aplay", "-q"]]
    )
    player = next((p for p in players if shutil.which(p[0])), None)
    if player is None:
        raise RuntimeError("found nothing to play sound with (pw-play, paplay or aplay)")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "line.wav"
        with wave.open(str(path), "wb") as w:
            w.setparams((1, 2, rate, 0, "NONE", ""))
            w.writeframes((np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes())
        subprocess.run([*player, str(path)], check=True, timeout=60, capture_output=True)


def microphone():
    """Blocks of sound from the default microphone. macOS asks for permission the first time."""
    if sys.platform == "darwin":
        import sounddevice

        with sounddevice.InputStream(RATE, BLOCK, channels=1, dtype="float32") as mic:
            while True:
                yield mic.read(BLOCK)[0][:, 0].copy()
    form = f"audio/x-raw,format=S16LE,rate={RATE},channels=1"
    if shutil.which("parec"):
        command = ["parec", "--raw", f"--rate={RATE}", "--channels=1", "--format=s16le",
                   "--latency-msec=30"]  # fmt: skip
    elif shutil.which("gst-launch-1.0"):
        command = ["gst-launch-1.0", "-q", "pulsesrc", "!", "audioconvert", "!", "audioresample",
                   "!", form, "!", "fdsink", "fd=1"]  # fmt: skip
    else:
        raise RuntimeError("found nothing to record with (parec or gst-launch-1.0)")
    mic = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while len(raw := mic.stdout.read(BLOCK * 2)) == BLOCK * 2:
            yield np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        raise RuntimeError("the microphone stopped")
    finally:
        mic.kill()


class Ears:
    """Listens in the background and calls `heard` with each sentence."""

    def __init__(self, heard, voice: Voice | None = None, source=None, transcriber=None) -> None:
        self.heard, self.voice, self.error = heard, voice, ""
        self._source = source or microphone
        self._words = transcriber or Transcriber()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        deaf = False
        try:
            for block in self._source():
                if self._stop.is_set():
                    return
                if self.voice and self.voice.speaking:
                    deaf = True
                    continue
                if deaf:
                    self._words.reset()
                    deaf = False
                for text in self._words.feed(block):
                    self.heard(text)
        except Exception as exc:
            self.error = str(exc)
            print(f"I can't hear you: {exc}", flush=True)

    @property
    def hearing(self) -> bool:
        return self._words.hearing

    def close(self) -> None:
        self._stop.set()
