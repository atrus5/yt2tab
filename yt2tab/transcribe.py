"""Audio-to-notes transcription: GAPS guitar model or Spotify Basic Pitch."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Callable

from .models import Note

Progress = Callable[[str], None]

GUITAR_BASIC_PITCH = (60.0, 2000.0)  # ~B1 up to ~B6


def _noop(msg: str) -> None:
    pass


def transcribe_gaps(wav_path: Path, device: str = "auto", progress: Progress = _noop) -> list[Note]:
    from . import gaps

    if device in ("auto", "", None):
        device = gaps.default_device()
    progress(f"loading GAPS guitar model on {device} (weights download on first run)...")
    notes: list[Note] = []
    for onset, offset, pitch, velocity in gaps.predict(wav_path, device=device):
        if offset <= onset:
            continue
        notes.append(Note(start=onset, end=offset, pitch=int(pitch), velocity=float(velocity)))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def transcribe_basic_pitch(wav_path: Path, progress: Progress = _noop) -> list[Note]:
    from basic_pitch.inference import predict

    progress("running Spotify Basic Pitch (ONNX)...")
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        _, _, raw = predict(
            str(wav_path),
            minimum_frequency=GUITAR_BASIC_PITCH[0],
            maximum_frequency=GUITAR_BASIC_PITCH[1],
        )
    notes: list[Note] = []
    for event in raw:
        start, end, pitch, amplitude = float(event[0]), float(event[1]), int(event[2]), float(event[3])
        if end <= start:
            continue
        notes.append(Note(start=start, end=end, pitch=pitch, velocity=amplitude))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def load_or_transcribe(
    wav_path: Path,
    cache_path: Path,
    engine: str = "auto",
    device: str = "auto",
    progress: Progress = _noop,
) -> tuple[list[Note], str]:
    """Return (notes, engine_used). Caches raw notes as JSON."""
    engine = (engine or "auto").lower()
    if cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            notes = [Note.from_dict(n) for n in data.get("notes", [])]
            used = data.get("engine", engine)
            progress(f"reusing cached notes: {cache_path.name} ({len(notes)} notes, {used})")
            return notes, used
        except Exception:
            pass

    used = "gaps"
    if engine in ("auto", "gaps"):
        try:
            notes = transcribe_gaps(wav_path, device=device, progress=progress)
        except Exception as err:
            if engine == "gaps":
                raise
            progress(f"GAPS model failed ({err}); falling back to Basic Pitch")
            notes = transcribe_basic_pitch(wav_path, progress=progress)
            used = "basic-pitch"
    elif engine == "basic-pitch":
        notes = transcribe_basic_pitch(wav_path, progress=progress)
        used = "basic-pitch"
    else:
        raise ValueError(f"unknown engine: {engine!r} (use auto, gaps or basic-pitch)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"engine": used, "notes": [n.to_dict() for n in notes]}),
        encoding="utf-8",
    )
    progress(f"transcribed {len(notes)} notes with {used}")
    return notes, used
