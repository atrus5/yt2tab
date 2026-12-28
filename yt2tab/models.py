"""Small data types shared by the yt2tab pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass
class Note:
    start: float
    end: float
    pitch: int
    velocity: float = 0.7

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Note":
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            pitch=int(data["pitch"]),
            velocity=float(data.get("velocity", 0.7)),
        )


@dataclass
class Grid:
    """Beat grid. Slot = one subdivision cell (16th note by default)."""

    slot_times: list[float]
    bpm: float
    beats_per_bar: int
    beat_unit: int
    subdivision: int
    beats: list[float] = field(default_factory=list)

    @property
    def slots_per_bar(self) -> int:
        return self.beats_per_bar * self.subdivision

    @property
    def slot_duration(self) -> float:
        if len(self.slot_times) >= 2:
            return self.slot_times[1] - self.slot_times[0]
        return 60.0 / max(self.bpm, 1.0) / self.subdivision


@dataclass
class QuantizedNote:
    pitch: int
    velocity: float
    slot: int
    dur_slots: int


@dataclass
class PlacedNote:
    string: int  # index in tuning list: 0 = lowest string, len-1 = highest
    fret: int
    pitch: int
    velocity: float = 0.7
    dur_slots: int = 1


@dataclass
class TabScore:
    title: str
    artist: str
    source: str
    tuning: list[int]  # MIDI pitches, low to high
    tuning_names: list[str]
    capo: int
    bpm: float
    beats_per_bar: int
    beat_unit: int
    subdivision: int
    measures: list[list[list[PlacedNote]]]  # [bar][slot][notes]
    slot_times: list[float]
    engine: str = ""
    loop_duration: float = 0.0

    @property
    def slots_per_bar(self) -> int:
        return self.beats_per_bar * self.subdivision

    @property
    def slot_duration(self) -> float:
        if len(self.slot_times) >= 2:
            return self.slot_times[1] - self.slot_times[0]
        return 60.0 / max(self.bpm, 1.0) / self.subdivision

    def slot_end_time(self, slot_end: int) -> float:
        if slot_end < len(self.slot_times):
            return self.slot_times[slot_end]
        return self.slot_times[-1] + self.slot_duration * (slot_end - (len(self.slot_times) - 1))

    def count_notes(self) -> int:
        return sum(len(slot) for bar in self.measures for slot in bar)


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def parse_tuning(spec: str) -> list[int]:
    """Parse a tuning from low string to high string.

    Accepts compact names ("EADGBE", "DADGBE", "CGCFAD", "EbAbDbGbBbEb")
    or spaced pitches with octaves ("E2 A2 D3 G3 B3 E4" / "B1 E2 A2 D3 G3 B3 E4").
    """
    spec = spec.strip()
    if not spec:
        raise ValueError("empty tuning")
    tokens = [t for t in spec.replace(",", " ").split() if t]
    if len(tokens) == 1:
        compact = tokens[0]
        parsed: list[str] = []
        i = 0
        while i < len(compact):
            letter = compact[i].upper()
            if letter not in SEMITONES:
                raise ValueError(f"bad note in tuning: {compact!r}")
            token = letter
            i += 1
            if i < len(compact) and compact[i] in "b#":
                token += compact[i]
                i += 1
            parsed.append(token)
        tokens = parsed

    names: list[tuple[int, int | None]] = []
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        letter = tok[0].upper()
        if letter not in SEMITONES:
            raise ValueError(f"bad note in tuning: {tok!r}")
        rest = tok[1:]
        semitone = SEMITONES[letter]
        while rest and rest[0] in "b#":
            semitone += 1 if rest[0] == "#" else -1
            rest = rest[1:]
        octave = int(rest) if rest else None
        names.append((semitone, octave))

    if not 4 <= len(names) <= 8:
        raise ValueError(f"tuning must have 4 to 8 strings, got {len(names)}")

    result: list[int] = []
    prev = -1
    for index, (semitone, octave) in enumerate(names):
        if octave is not None:
            midi = 12 * (octave + 1) + semitone
        else:
            base_octave = 2
            # 7/8-string guitars usually start on B1 or F#1, not B2.
            if index == 0 and len(names) >= 7 and semitone >= 11:
                base_octave = 1
            octave_try = base_octave
            midi = 12 * (octave_try + 1) + semitone
            while midi <= prev:
                octave_try += 1
                midi = 12 * (octave_try + 1) + semitone
        result.append(midi)
        prev = midi
    return result


def tuning_display_names(tuning: list[int]) -> list[str]:
    """Names low -> high, e.g. ['E2', 'A2', 'D3', 'G3', 'B3', 'E4']."""
    return [midi_to_name(m) for m in tuning]
