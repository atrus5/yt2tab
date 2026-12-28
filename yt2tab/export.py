"""Export a TabScore as ASCII tab, Guitar Pro 5, MIDI and MusicXML."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from .models import PlacedNote, TabScore, midi_to_name

# Standard durations expressed in grid slots (for subdivision=4: 16th notes).
# (slots, display type, dotted)
_TYPE_TABLE = {
    4: [  # 16th-note grid: 16/12/8/6/4/3/2/1 slots
        (16, "whole", 0), (12, "half", 1), (8, "half", 0), (6, "quarter", 1),
        (4, "quarter", 0), (3, "eighth", 1), (2, "eighth", 0), (1, "16th", 0),
    ],
    2: [  # 8th-note grid: 8/6/4/3/2/1 slots
        (8, "whole", 0), (6, "half", 1), (4, "half", 0), (3, "quarter", 1),
        (2, "quarter", 0), (1, "eighth", 0),
    ],
    1: [  # quarter-note grid
        (4, "whole", 0), (3, "half", 1), (2, "half", 0), (1, "quarter", 0),
    ],
}


def _decompose_slots(slots: int, subdivision: int) -> list[tuple[int, str, int]]:
    """Split a slot count into standard note values (greedy)."""
    table = _TYPE_TABLE.get(subdivision)
    if table is None:
        result = []
        remaining = slots
        while remaining > 0:
            for value, name, dots in sorted(_TYPE_TABLE[4], key=lambda x: -x[0]):
                units = value * subdivision // 4
                if units <= 0:
                    continue
                if units <= remaining:
                    result.append((units, name, dots))
                    remaining -= units
                    break
            else:
                result.append((1, "16th" if subdivision >= 4 else "eighth", 0))
                remaining -= 1
        return result
    result: list[tuple[int, str, int]] = []
    remaining = slots
    while remaining > 0:
        for value, name, dots in table:
            if value <= remaining:
                result.append((value, name, dots))
                remaining -= value
                break
        else:
            break
    return result


# ---------------------------------------------------------------- ASCII ----


def _ascii_cell(fret: int | None) -> str:
    if fret is None:
        return "---"
    text = str(fret)
    if len(text) == 1:
        return f"-{text}-"
    return f"-{text}"


def _label_for(midi: int) -> str:
    name = midi_to_name(midi)
    return name[:-1]


def render_ascii_tab(score: TabScore) -> str:
    out: list[str] = []
    tuning_text = " ".join(midi_to_name(m) for m in score.tuning)
    out.append(f"Title: {score.title}")
    out.append(f"Artist: {score.artist or 'Unknown'}")
    out.append(f"Source: {score.source}")
    out.append(f"Tuning: {tuning_text} (low to high)   Capo: {score.capo}")
    out.append(
        f"Tempo: {score.bpm:.1f} BPM   Time: {score.beats_per_bar}/{score.beat_unit}   "
        f"Grid: 1/{score.beat_unit * score.subdivision} notes"
    )
    out.append(f"Engine: {score.engine or 'n/a'}   Notes: {score.count_notes()}   Bars: {len(score.measures)}")
    out.append("AI-generated draft tablature. Check the frets and rhythm by ear.")
    out.append("")
    labels_high_to_low = [_label_for(m) for m in reversed(score.tuning)]
    prefix_width = max(len(lbl) for lbl in labels_high_to_low) + 2  # label + "|"
    spb = score.slots_per_bar
    beat_line = " " * prefix_width + "".join(
        f"{beat + 1}".ljust(score.subdivision * 3) for beat in range(score.beats_per_bar)
    ).rstrip()

    for bar_index, bar in enumerate(score.measures, start=1):
        out.append(f"{' ' * prefix_width}[{bar_index}]")
        out.append(beat_line)
        for display_index in reversed(range(len(score.tuning))):
            cells = []
            for slot in range(spb):
                note = next((n for n in bar[slot] if n.string == display_index), None)
                cells.append(_ascii_cell(note.fret if note is not None else None))
            label = _label_for(score.tuning[display_index])
            out.append(f"{label:<{prefix_width - 1}}|{''.join(cells)}|")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def write_ascii_tab(score: TabScore, path: Path) -> Path:
    path.write_text(render_ascii_tab(score), encoding="utf-8")
    return path


# ------------------------------------------------------------------ MIDI ----


def _note_end_slot(score: TabScore, bar_index: int, slot_index: int, note: PlacedNote) -> int:
    """Quantized end slot, clipped at the next note on the same string."""
    spb = score.slots_per_bar
    global_slot = bar_index * spb + slot_index
    end_slot = global_slot + max(1, note.dur_slots)
    total_slots = len(score.measures) * spb
    end_slot = min(end_slot, total_slots)
    # Do not let a note sustain across a re-pluck of the same string.
    for later in range(global_slot + 1, end_slot):
        b_idx, s_idx = divmod(later, spb)
        bar = score.measures[b_idx]
        if any(n.string == note.string for n in bar[s_idx]):
            return later
    return end_slot


def write_midi(score: TabScore, path: Path, program: int = 27) -> Path:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(score.bpm))
    try:
        pm.time_signature_changes.append(
            pretty_midi.TimeSignature(int(score.beats_per_bar), int(score.beat_unit), 0.0)
        )
    except Exception:
        pass
    instrument = pretty_midi.Instrument(program=int(program), name="Guitar")
    spb = score.slots_per_bar
    for bar_index, bar in enumerate(score.measures):
        for slot_index, notes in enumerate(bar):
            for note in notes:
                gslot = bar_index * spb + slot_index
                start = score.slot_times[gslot] if gslot < len(score.slot_times) else score.slot_end_time(gslot)
                end = score.slot_end_time(_note_end_slot(score, bar_index, slot_index, note))
                if end <= start:
                    end = start + score.slot_duration
                velocity = int(max(20, min(127, round(30 + 97 * float(note.velocity)))))
                instrument.notes.append(
                    pretty_midi.Note(velocity=velocity, pitch=int(note.pitch), start=float(start), end=float(end))
                )
    pm.instruments.append(instrument)
    pm.write(str(path))
    return path


# ------------------------------------------------------------ MusicXML ------


_PITCH_SPELL = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]


def _pitch_xml(midi: int) -> str:
    step, alter = _PITCH_SPELL[midi % 12]
    octave = midi // 12 - 1
    alter_xml = "<alter>1</alter>" if alter else ""
    return f"<pitch><step>{step}</step>{alter_xml}<octave>{octave}</octave></pitch>"


def _xml_note_attrs(note: PlacedNote, n_strings: int) -> str:
    return (
        _pitch_xml(note.pitch)
        + f"<duration>1</duration>"
        + f"<voice>1</voice>"
        + f"<type>16th</type>"
        + f"<notations><technical><string>{n_strings - note.string}</string>"
        + f"<fret>{note.fret}</fret></technical></notations>"
    )


def render_musicxml(score: TabScore) -> str:
    spb = score.slots_per_bar
    divisions = score.subdivision  # units per quarter note
    lines: list[str] = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append(
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">'
    )
    lines.append('<score-partwise version="4.0">')
    lines.append(f"  <work><work-title>{xml_escape(score.title)}</work-title></work>")
    lines.append("  <identification>")
    if score.artist:
        lines.append(f'    <creator type="composer">{xml_escape(score.artist)}</creator>')
    lines.append("    <encoding><software>yt2tab</software></encoding>")
    lines.append("  </identification>")
    lines.append("  <part-list>")
    lines.append('    <score-part id="P1">')
    lines.append("      <part-name>Guitar</part-name>")
    lines.append('      <score-instrument id="I1"><instrument-name>Electric Guitar</instrument-name></score-instrument>')
    lines.append(
        '      <midi-instrument id="I1"><midi-channel>1</midi-channel>'
        "<midi-program>28</midi-program></midi-instrument>"
    )
    lines.append("    </score-part>")
    lines.append("  </part-list>")
    lines.append('  <part id="P1">')

    n_strings = len(score.tuning)
    for bar_index, bar in enumerate(score.measures):
        lines.append(f'    <measure number="{bar_index + 1}">')
        if bar_index == 0:
            lines.append("      <attributes>")
            lines.append(f"        <divisions>{divisions}</divisions>")
            lines.append("        <key><fifths>0</fifths></key>")
            lines.append(
                f"        <time><beats>{score.beats_per_bar}</beats><beat-type>{score.beat_unit}</beat-type></time>"
            )
            lines.append("        <clef><sign>TAB</sign><line>5</line></clef>")
            lines.append("        <staff-details>")
            lines.append(f"          <staff-lines>{n_strings}</staff-lines>")
            for line_no, midi in enumerate(score.tuning, start=1):
                step, alter = _PITCH_SPELL[midi % 12]
                octave = midi // 12 - 1
                alter_xml = f"<tuning-alter>{1 if alter else 0}</tuning-alter>" if alter else ""
                lines.append(
                    f'          <staff-tuning line="{line_no}"><tuning-step>{step}</tuning-step>'
                    f"{alter_xml}<tuning-octave>{octave}</tuning-octave></staff-tuning>"
                )
            lines.append("        </staff-details>")
            lines.append("      </attributes>")
            lines.append(
                "      <direction placement=\"above\"><direction-type><metronome>"
                "<beat-unit>quarter</beat-unit>"
                f"<per-minute>{score.bpm:.0f}</per-minute></metronome></direction-type>"
                f'<sound tempo="{score.bpm:.2f}"/></direction>'
            )

        slot = 0
        while slot < spb:
            event = bar[slot]
            if not event:
                run = 0
                while slot + run < spb and not bar[slot + run]:
                    run += 1
                pieces = _decompose_slots(run, score.subdivision)
                for units, type_name, dots in pieces:
                    lines.append("      <note>")
                    lines.append("        <rest/>")
                    lines.append(f"        <duration>{units}</duration>")
                    lines.append("        <voice>1</voice>")
                    lines.append(f"        <type>{type_name}</type>")
                    if dots:
                        lines.append("        <dot/>" * dots)
                    lines.append("      </note>")
                slot += run
                continue

            # Find the next slot that has an event so chords do not overlap.
            next_event = slot + 1
            while next_event < spb and not bar[next_event]:
                next_event += 1
            desired = max(n.dur_slots for n in event)
            length = max(1, min(desired, next_event - slot, spb - slot))
            pieces = _decompose_slots(length, score.subdivision)
            for piece_index, (units, type_name, dots) in enumerate(pieces):
                is_first = piece_index == 0
                is_last = piece_index == len(pieces) - 1
                for note_index, note in enumerate(event):
                    lines.append("      <note>")
                    if note_index > 0:
                        lines.append("        <chord/>")
                    lines.append(f"        {_pitch_xml(note.pitch)}")
                    lines.append(f"        <duration>{units}</duration>")
                    if not is_last:
                        lines.append('        <tie type="start"/>')
                    if not is_first:
                        lines.append('        <tie type="stop"/>')
                    lines.append("        <voice>1</voice>")
                    lines.append(f"        <type>{type_name}</type>")
                    if dots:
                        lines.append("        <dot/>" * dots)
                    tied = []
                    if not is_last:
                        tied.append('<tied type="start"/>')
                    if not is_first:
                        tied.append('<tied type="stop"/>')
                    lines.append(
                        "        <notations>"
                        + "".join(tied)
                        + f"<technical><string>{n_strings - note.string}</string><fret>{note.fret}</fret></technical>"
                        + "</notations>"
                    )
                    lines.append("      </note>")
            slot += length

        if bar_index == len(score.measures) - 1:
            lines.append('      <barline location="right"><bar-style>light-heavy</bar-style></barline>')
        lines.append("    </measure>")
    lines.append("  </part>")
    lines.append("</score-partwise>")
    return "\n".join(lines) + "\n"


def write_musicxml(score: TabScore, path: Path) -> Path:
    path.write_text(render_musicxml(score), encoding="utf-8")
    return path
