"""Isolate the guitar stem with Demucs (htdemucs_6s)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

Progress = Callable[[str], None]


def _noop(msg: str) -> None:
    pass


def separate_guitar(
    wav_path: Path,
    work_dir: Path,
    model: str = "htdemucs_6s",
    device: str = "cpu",
    progress: Progress = _noop,
) -> Path:
    """Return path to the isolated guitar stem (cached in work_dir/stems)."""
    stems_dir = work_dir / "stems"
    stem_path = stems_dir / f"{model}_guitar.wav"
    if stem_path.is_file() and stem_path.stat().st_size > 1000:
        progress(f"reusing guitar stem: {stem_path}")
        return stem_path

    # htdemucs / htdemucs_ft have no dedicated guitar stem; use "other".
    want = "guitar" if model.startswith("htdemucs_6s") else "other"
    progress(f"separating stems with Demucs {model} on {device} (slow on CPU)...")
    from demucs.api import Separator
    import soundfile as sf

    separator = Separator(model=model, device=device, shifts=1, overlap=0.25, split=True, progress=False)
    _, outputs = separator.separate_audio_file(wav_path)
    stems_dir.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    for name, tensor in outputs.items():
        array = tensor.detach().cpu().numpy().T  # (samples, channels)
        sf.write(str(stems_dir / f"{model}_{name}.wav"), array, separator.samplerate)
        saved.append(name)

    source_name = want if want in outputs else ("other" if "other" in outputs else next(iter(outputs)))
    chosen = stems_dir / f"{model}_{source_name}.wav"
    if chosen != stem_path:
        shutil.copyfile(chosen, stem_path)
    progress(f"stems saved: {', '.join(saved)}; using '{source_name}' as guitar")
    return stem_path
