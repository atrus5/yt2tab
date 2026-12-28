# yt2tab

Turn a YouTube video (or a local audio/video file) into guitar tablature for the
whole song. It separates the guitar from the mix, finds the notes, picks playable
string/fret positions, snaps them to the beat, and writes editable tab files.

## What you get

For `guitar` in the output folder:

| File | What it is |
| --- | --- |
| `guitar.tab.txt` | Plain ASCII 6-line tab, one bar per row, with beat counts, tuning, capo, tempo |
| `guitar.gp5` | Guitar Pro 5 file. Open it in TuxGuitar, Guitar Pro, MuseScore or Songsterr-style players |
| `guitar.musicxml` | MusicXML with a TAB staff (opens in MuseScore, Guitar Pro, etc.) |
| `guitar.mid` | MIDI of the guitar part (for playback in any MIDI player) |
| `summary.json` | Tempo, tuning, note count, timings and output paths |

Work files (audio, stems, raw notes cache) are kept in `work/<video-id>/` so a
second run with other options is fast.

## How it works

```
YouTube URL / file
      | yt-dlp + ffmpeg
      v
  audio.wav (44.1 kHz)
      | Demucs htdemucs_6s (guitar / bass / drums / vocals / piano / other)
      v
  guitar stem
      | GAPS guitar CRNN (Riley et al. 2024), fallback: Spotify Basic Pitch
      v
  note events (onset, offset, MIDI pitch, velocity)
      | librosa beat tracking + 16th-note grid quantization
      v
  quantized notes per slot
      | beam-search Viterbi fretboard solver (hand movement, fret span, open strings)
      v
  tab -> ASCII, Guitar Pro 5, MIDI, MusicXML
```

All models run locally on your machine. There is no account and no server.

## Install

Needs Python 3.10+, `ffmpeg` on PATH, about 4 GB free disk space (PyTorch CPU,
Demucs + model weights) and 4 GB RAM or more. A CUDA GPU is optional and much faster.

Tested on Linux with Python 3.12 / PyTorch 2.16 CPU.

```bash
# Ubuntu/Debian
sudo apt install ffmpeg python3-venv

./setup.sh          # creates .venv, installs CPU PyTorch and dependencies

.venv/bin/yt2tab --help
```

Manual install:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install --no-deps basic-pitch==0.4.0     # ONNX backend, avoids TensorFlow
pip install -e . --no-deps
```

First run downloads model weights automatically: Demucs `htdemucs_6s` (about 100 MB)
and `guitar-gaps.pth` (about 99 MB, sha256 checked) from Hugging Face.

## Usage

```bash
# Full song from YouTube
.venv/bin/yt2tab "https://www.youtube.com/watch?v=VIDEO_ID"

# Pick an output folder and a tuning
.venv/bin/yt2tab "https://youtu.be/VIDEO_ID" -o out/my_song --tuning DADGBE

# Short preview of a long video (seconds)
.venv/bin/yt2tab "https://youtu.be/VIDEO_ID" --start 0 --end 30 -o out/preview

# Solo guitar recording: skip stem separation (much faster)
.venv/bin/yt2tab solo_guitar.wav --no-separate

# Force tempo if the tracker finds half or double tempo
.venv/bin/yt2tab song.wav --bpm 126

# 3/4 waltz, eighth-note grid, capo 2, acoustic MIDI sound
.venv/bin/yt2tab song.mp3 --beats-per-bar 3 --subdivision 2 --capo 2 --midi-program 25

# YouTube asks to sign in ("confirm you're not a bot")
.venv/bin/yt2tab "https://youtu.be/VIDEO_ID" --cookies-from-browser chrome
.venv/bin/yt2tab "https://youtu.be/VIDEO_ID" --cookies cookies.txt
```

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--no-separate` | off | Skip Demucs (use for a clean solo guitar track) |
| `--demucs-model` | `htdemucs_6s` | `htdemucs_6s` has a guitar stem; `htdemucs`, `htdemucs_ft` are faster/4-stem |
| `--engine` | `auto` | `gaps` (guitar model), `basic-pitch`, or `auto` (GAPS with Basic Pitch fallback) |
| `--device` | `auto` | `cpu` or `cuda` |
| `--tuning` | `EADGBE` | Low to high. Also `DADGBE`, `EbAbDbGbBbEb`, `CGCFAD`, `BEADGBE`, or `"E2 A2 D3 G3 B3 E4"` |
| `--capo` | `0` | Capo fret |
| `--bpm` | auto | Force tempo (fixes half/double tempo errors from beat tracking) |
| `--beats-per-bar` | `4` | Time signature numerator (`3` for 3/4) |
| `--subdivision` | `4` | Grid per beat: `4` = 16ths, `2` = 8ths, `1` = quarters |
| `--max-fret` | `22` | Highest fret the solver may use |
| `--max-span` | `4` | Max fret distance inside one chord |
| `--max-polyphony` | `6` | Max notes at the same moment |
| `--min-velocity` | `0.1` | Drop quiet phantom notes |
| `--min-note-ms` | `60` | Drop very short notes |
| `--midi-program` | `27` | MIDI instrument (27 clean electric, 25 acoustic, 30 distorted) |
| `--start` / `--end` | - | Trim the audio in seconds before analysis |
| `--cookies` / `--cookies-from-browser` | - | Pass YouTube login cookies to yt-dlp |
| `--force-transcribe` | off | Ignore the cached note list and run the model again |

## What I tested

- **Synthetic guitar clip** (6.8 s): GAPS found the notes, the ASCII tab matched
  the input riff and an open E-minor chord, and GP5, MIDI and MusicXML all parsed
  back correctly. Demucs separation also ran on this clip (about 31 s total on 2 CPU).
- **Real acoustic guitar** (Jason Shaw - *Solo Acoustic Guitar*, CC BY 3.0 US,
  Wikimedia Commons, first 35 s): auto tempo 99.4 BPM, 176 notes, 15 bars, about
  62 s on 2 CPU with `--no-separate`. All exports parsed back correctly. Example
  output is in the run output folder.
- **YouTube download**: not fully tested here. This cloud machine got YouTube's
  "Sign in to confirm you're not a bot" check on the download step. yt-dlp did
  read video info, and the same code path works on a normal home connection.
  On your computer, if you see that error, use `--cookies-from-browser chrome`
  or export a `cookies.txt`. Direct URLs and local files were tested.

## Limits (read this)

- This is an **AI draft, not a perfect tab**. On full band mixes the note accuracy
  is roughly 0.6-0.8 F1 with open models. Always check by ear.
- **One guitar track**: rhythm and lead guitar come from the same Demucs stem and
  are merged into one part. There is no separate rhythm/lead split, no vocals,
  bass, drums or piano track.
- **No technique detection**: bends, slides, hammer-ons, pull-offs, harmonics,
  palm mutes and vibrato are not written. Every note is a plain fret number.
- **Rhythm is quantized** to a straight grid (default 16th notes). Swing, triplets
  and tempo changes are approximate. Beat tracking can pick double or half tempo:
  pass `--bpm`.
- **Bar lines follow the detected beat grid**, so the first bar may be a pickup
  or shifted by a 16th. There is no automatic downbeat/bar-phase detection.
- **Speed on CPU**: Demucs is the slow part. A 3-minute full mix on 2 CPU cores
  can take 10+ minutes. With `--no-separate` it is much faster. Use `--device cuda`
  if you have an NVIDIA GPU.
- **GP5 playback durations**: each scored event is written as a 16th-note beat
  (rests are merged into longer rests). Frets, strings and the rhythmic grid are
  correct; sustained note lengths are full in the MIDI file.
- **YouTube**: only download content you have the right to use. YouTube's terms
  and copyright rules still apply.

## Credits and licenses

This project builds on open work:

- **GAPS guitar model** — Riley, Edwards & Dixon, *High Resolution Guitar
  Transcription via Domain Adaptation* (ICASSP 2024), checkpoint
  `guitar-gaps.pth` from [xavriley/midi-transcription-models](https://huggingface.co/xavriley/midi-transcription-models) (MIT).
- **Network + regression decoding** — rewritten from Kong et al.,
  [piano_transcription](https://github.com/qiuqiangkong/piano_transcription) (MIT).
- **Pipeline reference** — [aguilasa/tabgen](https://github.com/aguilasa/tabgen) (MIT).
  `yt2tab/gaps.py` is adapted from its Riley transcriber.
- **Source separation** — [Demucs](https://github.com/adefossez/demucs) (MIT).
- **Fallback transcription** — [Spotify Basic Pitch](https://github.com/spotify/basic-pitch) (Apache-2.0).
- **Audio analysis** — [librosa](https://librosa.org) (ISC).
- **Score I/O** — [PyGuitarPro](https://github.com/Perlence/PyGuitarPro) (LGPL-3.0),
  [pretty_midi](https://github.com/craffel/pretty-midi) (MIT),
  [music21](https://www.music21.org) (BSD-3-Clause, used in tests), and
  [yt-dlp](https://github.com/yt-dlp/yt-dlp) (Unlicense).

Check the model weight licenses before commercial use. Some research checkpoints
have non-commercial terms.

Test audio credits: *Jason Shaw - Solo Acoustic Guitar* (CC BY 3.0 US) via
Wikimedia Commons; example output is in the run output folder.
