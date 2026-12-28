"""Beat grid detection and rhythm quantization."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .models import Grid, Note, QuantizedNote

Progress = Callable[[str], None]


def _noop(msg: str) -> None:
    pass


def _constant_beats(anchor: float, interval: float, duration: float) -> list[float]:
    count = max(2, int(np.ceil((duration - anchor) / interval)) + 2)
    return [float(anchor + i * interval) for i in range(count)]


def build_grid(
    audio_path: Path,
    duration: float,
    bpm: float | None = None,
    beats_per_bar: int = 4,
    subdivision: int = 4,
    anchor: float | None = None,
    progress: Progress = _noop,
) -> Grid:
    """Build a slot grid (16th notes by default) from detected beats or a fixed BPM."""
    import librosa

    if beats_per_bar < 1:
        raise ValueError("beats_per_bar must be >= 1")
    if subdivision < 1:
        raise ValueError("subdivision must be >= 1")

    if bpm:
        bpm = float(bpm)
        interval = 60.0 / bpm
        base = float(anchor) if anchor is not None else 0.0
        beats = _constant_beats(base, interval, duration)
        progress(f"using fixed tempo {bpm:g} BPM")
    else:
        progress("tracking beats with librosa...")
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
        tempo, beat_times = librosa.beat.beat_track(
            y=y, sr=sr, units="time", trim=False, tightness=100
        )
        beats = [float(t) for t in np.atleast_1d(beat_times)]
        tempo_value = float(np.atleast_1d(tempo)[0]) if tempo is not None else 0.0
        if len(beats) < 2 or not np.isfinite(tempo_value) or tempo_value <= 0:
            bpm = 120.0
            interval = 60.0 / bpm
            base = float(anchor) if anchor is not None else 0.0
            beats = _constant_beats(base, interval, duration)
            progress("beat tracker found too little; using 120 BPM")
        else:
            diffs = np.diff(beats)
            diffs = diffs[diffs > 0.05]
            median_interval = float(np.median(diffs)) if diffs.size else 60.0 / tempo_value
            bpm = 60.0 / median_interval
            interval = median_interval
            # Extend the grid to the end of the song.
            while beats[-1] < duration + interval:
                beats.append(beats[-1] + interval)
            # If notes start before the first beat, prepend beats backwards.
            if anchor is not None:
                while beats[0] - interval >= anchor - 0.25 * interval and beats[0] > 0.0:
                    beats.insert(0, beats[0] - interval)
            progress(f"detected tempo about {bpm:.1f} BPM ({len(beats)} beats). If this is half/double the real tempo, pass --bpm."),

    slot_times: list[float] = []
    for i, beat in enumerate(beats):
        if i + 1 < len(beats):
            step = (beats[i + 1] - beat) / subdivision
        else:
            step = interval / subdivision
        if step <= 1e-4:
            continue
        for k in range(subdivision):
            t = beat + k * step
            slot_times.append(float(t))
            if t > duration + 4 * interval:
                break
    if not slot_times:
        slot_times = [0.0]
    return Grid(
        slot_times=slot_times,
        bpm=float(bpm),
        beats_per_bar=int(beats_per_bar),
        beat_unit=4,
        subdivision=int(subdivision),
        beats=[float(b) for b in beats],
    )


def quantize_notes(
    notes: list[Note],
    grid: Grid,
    tuning: list[int],
    capo: int = 0,
    max_fret: int = 22,
    min_note_ms: float = 60.0,
    min_velocity: float = 0.1,
    max_polyphony: int = 6,
    progress: Progress = _noop,
) -> dict[int, list[QuantizedNote]]:
    """Filter notes to the playable range and snap them to grid slots."""
    slots = np.asarray(grid.slot_times, dtype=float)
    low_pitch = tuning[0] + capo
    high_pitch = tuning[-1] + capo + max_fret

    def nearest_slot(t: float) -> int:
        idx = int(np.searchsorted(slots, t))
        if idx <= 0:
            return 0
        if idx >= len(slots):
            return len(slots) - 1
        before, after = slots[idx - 1], slots[idx]
        return idx - 1 if (t - before) <= (after - t) else idx

    grouped: dict[int, dict[int, QuantizedNote]] = {}
    kept = 0
    for note in notes:
        if note.end - note.start < min_note_ms / 1000.0:
            continue
        if note.velocity < min_velocity:
            continue
        if note.pitch < low_pitch or note.pitch > high_pitch:
            continue
        start_slot = nearest_slot(note.start)
        end_slot = nearest_slot(note.end)
        dur_slots = max(1, end_slot - start_slot)
        frame = grouped.setdefault(start_slot, {})
        existing = frame.get(note.pitch)
        if existing is None or note.velocity > existing.velocity:
            frame[note.pitch] = QuantizedNote(
                pitch=note.pitch, velocity=note.velocity, slot=start_slot, dur_slots=dur_slots
            )
        kept += 1

    result: dict[int, list[QuantizedNote]] = {}
    dropped_polyphony = 0
    for slot in sorted(grouped):
        frame = list(grouped[slot].values())
        if len(frame) > max_polyphony:
            dropped_polyphony += len(frame) - max_polyphony
            frame = sorted(frame, key=lambda q: q.velocity, reverse=True)[:max_polyphony]
        result[slot] = sorted(frame, key=lambda q: q.pitch)
    progress(
        f"quantized {len(notes)} raw notes -> {kept} usable notes in {len(result)} slots "
        f"(range {low_pitch}-{high_pitch})"
    )
    if dropped_polyphony:
        progress(f"dropped {dropped_polyphony} extra notes above {max_polyphony}-note polyphony")
    return result
