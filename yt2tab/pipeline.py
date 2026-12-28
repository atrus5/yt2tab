"""Orchestrate download -> separation -> transcription -> tab -> exports."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .download import is_url, prepare_audio, sanitize_name
from .export import write_ascii_tab, write_midi, write_musicxml
from .export_gp5 import write_gp5
from .fretboard import assign_frets
from .models import Grid, PlacedNote, TabScore, parse_tuning, tuning_display_names
from .rhythm import build_grid, quantize_notes
from .separate import separate_guitar
from .transcribe import load_or_transcribe

Progress = Callable[[str], None]


def _default_progress(message: str) -> None:
    print(f"[yt2tab] {message}", flush=True)


class PipelineError(RuntimeError):
    pass


@dataclass
class Options:
    source: str
    out_dir: Path | None = None
    work_dir: Path | None = None
    separate: bool = True
    demucs_model: str = "htdemucs_6s"
    device: str = "auto"
    engine: str = "auto"
    tuning: str = "EADGBE"
    capo: int = 0
    bpm: float | None = None
    beats_per_bar: int = 4
    subdivision: int = 4
    max_fret: int = 22
    max_span: int = 4
    max_polyphony: int = 6
    min_velocity: float = 0.1
    min_note_ms: float = 60.0
    midi_program: int = 27
    start: float | None = None
    end: float | None = None
    cookies: str | None = None
    cookies_from_browser: str | None = None
    force_transcribe: bool = False


def _source_key(source: str) -> str:
    if is_url(source):
        match = re.search(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{6,})", source)
        if match:
            return match.group(1)
        return "url_" + hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]
    return sanitize_name(Path(source).stem, "audio")


def _resolve_device(device: str) -> str:
    if device in ("auto", "", None):
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return device


def run_pipeline(options: Options, progress: Progress = _default_progress) -> dict:
    started = time.time()
    timings: dict[str, float] = {}

    try:
        tuning = parse_tuning(options.tuning)
    except ValueError as err:
        raise PipelineError(str(err)) from err
    if options.subdivision not in (1, 2, 4):
        raise PipelineError("subdivision must be 1, 2 or 4 (quarter, eighth or sixteenth grid)")
    if options.beats_per_bar < 1:
        raise PipelineError("beats-per-bar must be at least 1")

    key = _source_key(options.source)
    work_dir = Path(options.work_dir) if options.work_dir else Path("work") / key
    work_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(options.device)

    # 1. Audio -----------------------------------------------------------
    t0 = time.time()
    try:
        audio = prepare_audio(
            options.source,
            work_dir,
            start=options.start,
            end=options.end,
            cookies=options.cookies,
            cookies_from_browser=options.cookies_from_browser,
            progress=progress,
        )
    except (RuntimeError, FileNotFoundError) as err:
        raise PipelineError(str(err)) from err
    timings["audio"] = round(time.time() - t0, 2)

    # 2. Guitar stem -----------------------------------------------------
    t0 = time.time()
    if options.separate:
        try:
            guitar_wav = separate_guitar(
                audio.audio_path,
                work_dir,
                model=options.demucs_model,
                device=device,
                progress=progress,
            )
        except Exception as err:
            raise PipelineError(
                f"Demucs separation failed: {err}\n"
                "Use --no-separate for a clean solo guitar recording."
            ) from err
    else:
        guitar_wav = audio.audio_path
        progress("skipping stem separation (--no-separate)")
    timings["separation"] = round(time.time() - t0, 2)

    # 3. Transcription ---------------------------------------------------
    t0 = time.time()
    cache_path = work_dir / f"notes_{options.engine}.json"
    if options.force_transcribe and cache_path.is_file():
        cache_path.unlink()
    try:
        notes, engine_used = load_or_transcribe(
            guitar_wav,
            cache_path,
            engine=options.engine,
            device=device,
            progress=progress,
        )
    except Exception as err:
        raise PipelineError(f"transcription failed: {err}") from err
    if not notes:
        raise PipelineError("no notes were detected in the guitar track")
    timings["transcription"] = round(time.time() - t0, 2)

    # 4. Grid + quantization --------------------------------------------
    t0 = time.time()
    first_onset = min(n.start for n in notes)
    grid = build_grid(
        audio.audio_path,
        duration=audio.duration,
        bpm=options.bpl,
        beats_per_bar=options.beats_per_bar,
        subdivision=options.subdivision,
        anchor=first_onset,
        progress=progress,
    )
    quantized = quantize_notes(
        notes,
        grid,
        tuning=tuning,
        capo=options.capo,
        max_fret=options.max_fret,
        min_note_ms=options.min_note_ms,
        min_velocity=options.min_velocity,
        max_polyphony=options.max_polyphony,
        progress=progress,
    )
    if not quantized:
        raise PipelineError(
            "no playable notes after filtering. Try lowering --min-velocity / --min-note-ms "
            "or give the right --tuning."
        )
    timings["analysis"] = round(time.time() - t0, 2)

    # 5. Fretboard assignment -------------------------------------------
    t0 = time.time()
    placed = assign_frets(
        quantized,
        tuning=tuning,
        capo=options.capo,
        max_fret=options.max_fret,
        max_span=options.max_span,
        progress=progress,
    )
    timings["fretting"] = round(time.time() - t0, 2)

    # 6. Build bars ------------------------------------------------------
    spb = grid.slots_per_bar
    max_slot = max(placed) if placed else 0
    n_bars = max(1, (max_slot + 1 + spb - 1) // spb)
    measures: list[list[list[PlacedNote]]] = []
    for bar_index in range(n_bars):
        bar: list[list[PlacedNote]] = []
        for slot_offset in range(spb):
            bar.append(placed.get(bar_index * spb + slot_offset, []))
        measures.append(bar)

    score = TabScore(
        title=audio.title or "Unknown",
        artist=audio.artist or "",
        source=audio.source,
        tuning=tuning,
        tuning_names=tuning_display_names(tuning),
        capo=options.capo,
        bpm=grid.bpm,
        beats_per_bar=grid.beats_per_bar,
        beat_unit=grid.beat_unit,
        subdivision=grid.subdivision,
        measures=measures,
        slot_times=grid.slot_times,
        engine=engine_used,
    )

    # 7. Export ----------------------------------------------------------
    t0 = time.time()
    base_name = sanitize_name(audio.title, audio.video_id or key)
    out_dir = Path(options.out_dir) if options.out_dir else Path("out") / base_name
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "ascii_tab": write_ascii_tab(score, out_dir / "guitar.tab.txt"),
        "gp5": write_gp5(score, out_dir / "guitar.gp5", program=options.midi_program),
        "midi": write_midi(score, out_dir / "guitar.mid", program=options.midi_program),
        "musicxml": write_musicxml(score, out_dir / "guitar.musicxml"),
    }
    timings["export"] = round(time.time() - t0, 2)
    timings["total"] = round(time.time() - started, 2)

    summary = {
        "title": score.title,
        "artist": score.artist,
        "source": score.source,
        "work_dir": str(work_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "audio_duration_s": round(audio.duration, 2),
        "bpm": round(score.bpm, 2),
        "time_signature": f"{score.beats_per_bar}/{score.beat_unit}",
        "subdivision": score.subdivision,
        "tuning": score.tuning_names,
        "tuning_midi": score.tuning,
        "capo": score.capo,
        "engine": engine_used,
        "raw_notes": len(notes),
        "notes_in_tab": score.count_notes(),
        "bars": len(score.measures),
        "timings_s": timings,
        "outputs": {name: str(Path(p).resolve()) for name, p in outputs.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    progress(
        f"done: {summary['notes_in_tab']} notes, {summary['bars']} bars, "
        f"{summary['bpm']} BPM, engine {engine_used} in {timings['total']}s"
    )
    return summary
