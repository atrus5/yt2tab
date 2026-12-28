"""Get audio from YouTube (or another URL) or a local file."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

Progress = Callable[[str], None]


def _noop(msg: str) -> None:
    pass


@dataclass
class AudioInfo:
    audio_path: Path
    title: str
    artist: str
    source: str
    video_id: str
    duration: float


def is_url(source: str) -> bool:
    return bool(re.match(r"^https?://", source.strip(), re.I))


def sanitize_name(name: str, fallback: str = "song") -> str:
    name = re.sub(r"[^\w\-. ()]+", "", name, flags=re.UNICODE).strip().strip(".")
    name = re.sub(r"\s+", " ", name)
    return name[:80] or fallback


def _run_ffmpeg(src: Path, dst: Path, start: float | None, end: float | None) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    if start is not None:
        cmd += ["-ss", str(max(0.0, start))]
    if end is not None:
        cmd += ["-to", str(end)]
    cmd += ["-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {src}:\n{proc.stderr.strip()[-800:]}")


def _duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def _parse_browser(spec: str):
    # yt-dlp expects a tuple: (browser, profile, keyring, container)
    parts = [p.strip() for p in spec.split(":") if p.strip() != ""]
    return tuple(parts) if parts else None


def prepare_audio(
    source: str,
    work_dir: Path,
    start: float | None = None,
    end: float | None = None,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
    progress: Progress = _noop,
) -> AudioInfo:
    """Download/convert the source into work_dir/audio.wav (44.1 kHz stereo)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    wav_path = work_dir / "audio.wav"
    info_path = work_dir / "info.json"

    if wav_path.is_file() and info_path.is_file():
        try:
            data = json.loads(info_path.read_text(encoding="utf-8"))
            if data.get("start") == start and data.get("end") == end:
                progress(f"reusing audio: {wav_path}")
                return AudioInfo(
                    audio_path=wav_path,
                    title=data.get("title", "Unknown"),
                    artist=data.get("artist", ""),
                    source=data.get("source", source),
                    video_id=data.get("video_id", "audio"),
                    duration=_duration(wav_path),
                )
        except Exception:
            pass

    if is_url(source):
        import yt_dlp

        progress(f"downloading audio from {source} ...")
        download_dir = work_dir / "download"
        download_dir.mkdir(parents=True, exist_ok=True)
        opts: dict = {
            "format": "bestaudio/best",
            "outtmpl": str(download_dir / "%(id)s.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "noprogress": True,
            "retries": 3,
        }
        if cookies:
            opts["cookiefile"] = cookies
        if cookies_from_browser:
            opts["cookiesfrombrowser"] = _parse_browser(cookies_from_browser)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(source, download=True)
        except Exception as err:
            raise RuntimeError(
                "Audio download failed. For YouTube: update yt-dlp, or pass "
                "--cookies-from-browser chrome / --cookies cookies.txt.\n"
                f"Details: {err}"
            ) from err
        if info is None:
            raise RuntimeError("yt-dlp returned no info for this URL")
        if "entries" in info:
            entries = [e for e in info.get("entries") or [] if e]
            if not entries:
                raise RuntimeError("no downloadable video found at this URL")
            info = entries[0]
        video_id = str(info.get("id") or "audio")
        title = info.get("title") or video_id
        artist = info.get("artist") or info.get("uploader") or info.get("channel") or ""
        raw_path = Path(info.get("requested_downloads", [{}])[0].get("filepath", ""))
        if not raw_path.is_file():
            candidates = sorted(download_dir.glob(f"{video_id}.*"))
            if not candidates:
                raise RuntimeError("downloaded audio file not found")
            raw_path = candidates[0]
    else:
        local = Path(source).expanduser()
        if not local.is_file():
            raise FileNotFoundError(f"input file not found: {source}")
        video_id = sanitize_name(local.stem, "audio")
        title = local.stem
        artist = ""
        raw_path = local
        progress(f"using local file: {local}")

    _run_ffmpeg(raw_path, wav_path, start, end)
    duration = _duration(wav_path)
    payload = {
        "title": title,
        "artist": artist,
        "source": source,
        "video_id": video_id,
        "start": start,
        "end": end,
        "duration": duration,
    }
    info_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    progress(f"audio ready: {duration:.1f}s, title: {title}")
    return AudioInfo(wav_path, title, artist, source, video_id, duration)
