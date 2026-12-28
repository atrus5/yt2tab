"""Command line interface for yt2tab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .pipeline import Options, PipelineError, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="yt2tab",
        description=(
            "Turn a YouTube video (or local audio/video file) into guitar tablature: "
            "ASCII tab, Guitar Pro .gp5, MIDI and MusicXML."
        ),
    )
    ap.add_argument("source", help="YouTube URL or path to an audio/video file")
    ap.add_argument("-o", "--out", help="output folder (default: out/<title>)")
    ap.add_argument("-w", "--work", help="working folder for audio, stems and note cache")
    ap.add_argument("--version", action="version", version=f"yt2tab {__version__}")

    ap.add_argument("--no-separate", action="store_true",
                    help="skip Demucs stem separation (use for solo guitar recordings)")
    ap.add_argument("--demucs-model", default="htdemucs_6s",
                    choices=["htdemucs_6s", "htdemucs", "htdemucs_ft"],
                    help="Demucs model (default: htdemucs_6s, which has a guitar stem)")
    ap.add_argument("--engine", default="auto", choices=["auto", "gaps", "basic-pitch"],
                    help="note transcription model (default: auto = GAPS guitar model)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="run neural models on CPU or CUDA GPU (default: auto)")
    ap.add_argument("--force-transcribe", action="store_true",
                    help="ignore the cached note list and run the model again")

    ap.add_argument("--tuning", default="EADGBE",
                    help="tuning, low to high (default EADGBE; e.g. DADGBE, EbAbDbGbBbEb, 'E2 A2 D3 G3 B3 E4')")
    ap.add_argument("--capo", type=int, default=0, help="capo fret (default 0)")
    ap.add_argument("--bpm", type=float, help="force tempo in BPM (use if detected tempo is half/double)")
    ap.add_argument("--beats-per-bar", type=int, default=4, help="time signature numerator (default 4)")
    ap.add_argument("--subdivision", type=int, default=4, choices=[1, 2, 4],
                    help="grid per beat: 1=quarter, 2=eighth, 4=sixteenth (default 4)")
    ap.add_argument("--max-fret", type=int, default=22, help="highest fret to use (default 22)")
    ap.add_argument("--max-span", type=int, default=4, help="max fret span inside one chord (default 4)")
    ap.add_argument("--max-polyphony", type=int, default=6, help="max notes at the same moment (default 6)")
    ap.add_argument("--min-velocity", type=float, default=0.1,
                    help="drop notes with model velocity below this (default 0.1)")
    ap.add_argument("--min-note-ms", type=float, default=60.0,
                    help="drop notes shorter than this (default 60 ms)")
    ap.add_argument("--midi-program", type=int, default=27,
                    help="General MIDI program (default 27 = Electric Guitar clean; 25 = acoustic)")

    ap.add_argument("--start", type=float, help="start time in seconds (for a preview clip)")
    ap.add_argument("--end", type=float, help="end time in seconds")
    ap.add_argument("--cookies", help="cookies.txt file for yt-dlp (age/login restricted videos)")
    ap.add_argument("--cookies-from-browser",
                    help="read YouTube cookies from a browser: chrome, firefox, edge, brave, chromium")
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    options = Options(
        source=args.source,
        out_dir=Path(args.out) if args.out else None,
        work_dir=Path(args.work) if args.work else None,
        separate=not args.no_separate,
        demucs_model=args.demucs_model,
        device=args.device,
        engine=args.engine,
        tuning=args.tuning,
        capo=args.capo,
        bpm=args.bpm,
        beats_per_bar=args.beats_per_bar,
        subdivision=args.subdivision,
        max_fret=args.max_fret,
        max_span=args.max_span,
        max_polyphony=args.max_polyphony,
        min_velocity=args.min_velocity,
        min_note_ms=args.min_note_ms,
        midi_program=args.midi_program,
        start=args.start,
        end=args.end,
        cookies=args.cookies,
        cookies_from_browser=args.cookies_from_browser,
        force_transcribe=args.force_transcribe,
    )
    try:
        summary = run_pipeline(options)
    except PipelineError as err:
        print(f"[yt2tab] ERROR: {err}", file=sys.stderr)
        return 1
    except FileNotFoundError as err:
        print(f"[yt2tab] ERROR: {err}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[yt2tab] interrupted", file=sys.stderr)
        return 130

    print("\nOutput files:")
    for name, path in summary["outputs"].items():
        print(f"  {name:10s} {path}")
    print(f"  {'summary':10s} {Path(summary['out_dir']) / 'summary.json'}")
    print(
        f"\n{summary['title']} — {summary['artist'] or 'Unknown'}\n"
        f"{summary['notes_in_tab']} notes, {summary['bars']} bars, "
        f"{summary['bpm']} BPM, {summary['time_signature']}, "
        f"tuning {' '.join(summary['tuning'])}, engine {summary['engine']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
