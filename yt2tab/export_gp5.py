"""Guitar Pro 5 export for a TabScore."""

from __future__ import annotations

from pathlib import Path

from .models import TabScore


# ------------------------------------------------------------------- GP5 ----


def _gp_duration_plan(subdivision: int) -> list[tuple[int, int, bool]]:
    """(slots, gp Duration value, dotted) from longest to shortest."""
    plans = [
        (4 * subdivision, 1, False),      # whole
        (3 * subdivision, 2, True),       # dotted half
        (2 * subdivision, 2, False),      # half
    ]
    if subdivision % 2 == 0:
        plans.append((3 * subdivision // 2, 4, True))  # dotted quarter
    plans.append((subdivision, 4, False))  # quarter
    if subdivision % 4 == 0:
        plans.append((3 * subdivision // 4, 8, True))  # dotted eighth
    if subdivision % 2 == 0:
        plans.append((subdivision // 2, 8, False))  # eighth
    if subdivision % 4 == 0:
        plans.append((subdivision // 4, 16, False))  # sixteenth
    return sorted(plans, key=lambda x: -x[0])


def _gp_split_rests(slots: int, subdivision: int) -> list[tuple[int, int, bool]]:
    plans = _gp_duration_plan(subdivision)
    result: list[tuple[int, int, bool]] = []
    remaining = slots
    while remaining > 0:
        for value, duration_value, dotted in plans:
            if value <= remaining:
                result.append((value, duration_value, dotted))
                remaining -= value
                break
        else:
            result.append((remaining, 16 if subdivision >= 4 else 8, False))
            remaining = 0
    return result


def write_gp5(score: TabScore, path: Path, program: int = 27) -> Path:
    import guitarpro as gp

    song = gp.Song()
    song.title = score.title
    song.artist = score.artist
    song.tempo = int(round(score.bpm))
    song.tempoName = ""
    ts = gp.TimeSignature(numerator=score.beats_per_bar)
    measure_len = ts.numerator * ts.denominator.time
    n_bars = len(score.measures)
    spb = score.slots_per_bar

    # Build measure headers and one track of guitar measures.
    song.measureHeaders = []
    track = gp.Track(song)
    track.number = 1
    track.name = "Guitar"
    track.channel.instrument = int(program)
    track.channel.volume = 100
    track.strings = [
        gp.GuitarString(number=idx + 1, value=midi)
        for idx, midi in enumerate(reversed(score.tuning))
    ]
    track.measures = []
    song.tracks = [track]

    for bar_index in range(n_bars):
        header = gp.MeasureHeader(
            number=bar_index + 1,
            start=bar_index * measure_len,
            timeSignature=gp.TimeSignature(numerator=score.beats_per_bar),
        )
        song.addMeasureHeader(header)
        measure = gp.Measure(track, header)
        track.measures.append(measure)

    for bar_index, bar in enumerate(score.measures):
        measure = track.measures[bar_index]
        voice = measure.voices[0]
        slot = 0
        while slot < spb:
            notes = bar[slot]
            if not notes:
                run = 0
                while slot + run < spb and not bar[slot + run]:
                    run += 1
                for units, duration_value, dotted in _gp_split_rests(run, score.subdivision):
                    beat = gp.Beat(
                        voice,
                        duration=gp.Duration(value=duration_value, isDotted=dotted),
                        status=gp.BeatStatus.rest,
                    )
                    voice.beats.append(beat)
                slot += run
                continue
            beat = gp.Beat(
                voice,
                duration=gp.Duration(value=4 * score.subdivision, isDotted=False),
                status=gp.BeatStatus.normal,
            )
            for note in notes:
                gp_note = gp.Note(
                    beat=beat,
                    value=int(note.fret),
                    string=len(score.tuning) - note.string,
                    velocity=int(max(1, min(127, round(30 + 97 * float(note.velocity))))),
                )
                gp_note.type = gp.NoteType.normal
                beat.notes.append(gp_note)
            voice.beats.append(beat)
            slot += 1

    with path.open("wb") as handle:
        gp.write(song, handle, version=(5, 1, 0))
    return path
