"""Guitar transcription with the Riley et al. CRNN on GAPS weights.

Checkpoint: ``guitar-gaps.pth`` from https://huggingface.co/xavriley/midi-transcription-models
(MIT), pinned to one revision and checked against its sha256.

Model: "High Resolution Guitar Transcription via Domain Adaptation" (Riley,
Edwards & Dixon, ICASSP 2024), trained on GAPS (Riley et al., ISMIR 2024).

The network definition and regression post-processing are rewritten from
Kong et al., "High-resolution Piano Transcription with Pedals by Regressing
Onset and Offset Times" (https://github.com/qiuqiangkong/piano_transcription,
MIT License, Copyright (c) 2020 Qiuqiang Kong), keeping layer names and
numerics. The log-mel front end is torchlibrosa (MIT).

Adapted from tabgen (https://github.com/aguilasa/tabgen, MIT License).
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

WEIGHTS_REPO_ID = "xavriley/midi-transcription-models"
WEIGHTS_FILENAME = "guitar-gaps.pth"
WEIGHTS_REVISION = "b7bec65a2b860aca72856b0feef58b5df407b777"
WEIGHTS_SHA256 = "65483e7c0e340a90415b15b520687587698c8c728f5fa470a205f13ee45c6513"

SAMPLE_RATE = 16000
FRAMES_PER_SECOND = 100
CLASSES_NUM = 88
BEGIN_NOTE = 21  # MIDI pitch of class 0 (A0)
SEGMENT_SECONDS = 10
BATCH_SIZE = 4

ONSET_THRESHOLD = 0.3
OFFSET_THRESHOLD = 0.3
FRAME_THRESHOLD = 0.1
ONSET_NEIGHBOUR = 2
OFFSET_NEIGHBOUR = 4
MAX_NOTE_FRAMES = 600

RawRileyNote = tuple[float, float, int, float]


class ModelError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_path() -> Path:
    from huggingface_hub import hf_hub_download

    try:
        path = Path(
            hf_hub_download(WEIGHTS_REPO_ID, WEIGHTS_FILENAME, revision=WEIGHTS_REVISION)
        )
    except Exception as err:  # network / hub errors
        raise ModelError(f"cannot fetch {WEIGHTS_FILENAME}: {err}") from err
    actual = _sha256(path)
    if actual != WEIGHTS_SHA256:
        raise ModelError(f"{path} has sha256 {actual}, expected {WEIGHTS_SHA256}")
    return path


def _torch_modules() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torchlibrosa.stft import LogmelFilterBank, Spectrogram

    class ConvBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, momentum: float):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3),
                                   stride=(1, 1), padding=(1, 1), bias=False)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3),
                                   stride=(1, 1), padding=(1, 1), bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels, momentum)
            self.bn2 = nn.BatchNorm2d(out_channels, momentum)

        def forward(self, x, pool_size=(1, 2)):
            x = F.relu_(self.bn1(self.conv1(x)))
            x = F.relu_(self.bn2(self.conv2(x)))
            return F.avg_pool2d(x, kernel_size=pool_size)

    class AcousticModelCRnn8Dropout(nn.Module):
        def __init__(self, classes_num: int, midfeat: int, momentum: float):
            super().__init__()
            self.conv_block1 = ConvBlock(1, 48, momentum)
            self.conv_block2 = ConvBlock(48, 64, momentum)
            self.conv_block3 = ConvBlock(64, 96, momentum)
            self.conv_block4 = ConvBlock(96, 128, momentum)
            self.fc5 = nn.Linear(midfeat, 768, bias=False)
            self.bn5 = nn.BatchNorm1d(768, momentum=momentum)
            self.gru = nn.GRU(input_size=768, hidden_size=256, num_layers=2,
                              bias=True, batch_first=True, dropout=0.0,
                              bidirectional=True)
            self.fc = nn.Linear(512, classes_num, bias=True)

        def forward(self, x):
            x = self.conv_block1(x)
            x = self.conv_block2(x)
            x = self.conv_block3(x)
            x = self.conv_block4(x)
            x = x.transpose(1, 2).flatten(2)
            x = F.relu(self.bn5(self.fc5(x).transpose(1, 2)).transpose(1, 2))
            x, _ = self.gru(x)
            return torch.sigmoid(self.fc(x))

    class RegressOnsetOffsetFrameVelocityCRNN(nn.Module):
        def __init__(self, classes_num: int = CLASSES_NUM):
            super().__init__()
            window_size = 2048
            mel_bins = 229
            midfeat = 1792
            momentum = 0.01
            self.spectrogram_extractor = Spectrogram(
                n_fft=window_size, hop_length=SAMPLE_RATE // FRAMES_PER_SECOND,
                win_length=window_size, window="hann", center=True,
                pad_mode="reflect", freeze_parameters=True,
            )
            self.logmel_extractor = LogmelFilterBank(
                sr=SAMPLE_RATE, n_fft=window_size, n_mels=mel_bins, fmin=30,
                fmax=SAMPLE_RATE // 2, ref=1.0, amin=1e-10, top_db=None,
                freeze_parameters=True,
            )
            self.bn0 = nn.BatchNorm2d(mel_bins, momentum)
            self.frame_model = AcousticModelCRnn8Dropout(classes_num, midfeat, momentum)
            self.reg_onset_model = AcousticModelCRnn8Dropout(classes_num, midfeat, momentum)
            self.reg_offset_model = AcousticModelCRnn8Dropout(classes_num, midfeat, momentum)
            self.velocity_model = AcousticModelCRnn8Dropout(classes_num, midfeat, momentum)
            self.reg_onset_gru = nn.GRU(input_size=classes_num * 2, hidden_size=256,
                                        num_layers=1, bias=True, batch_first=True,
                                        dropout=0.0, bidirectional=True)
            self.reg_onset_fc = nn.Linear(512, classes_num, bias=True)
            self.frame_gru = nn.GRU(input_size=classes_num * 3, hidden_size=256,
                                    num_layers=1, bias=True, batch_first=True,
                                    dropout=0.0, bidirectional=True)
            self.frame_fc = nn.Linear(512, classes_num, bias=True)

        def forward(self, waveform):
            x = self.spectrogram_extractor(waveform)
            x = self.logmel_extractor(x)
            x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
            frame_output = self.frame_model(x)
            reg_onset_output = self.reg_onset_model(x)
            reg_offset_output = self.reg_offset_model(x)
            velocity_output = self.velocity_model(x)

            x = torch.cat(
                (reg_onset_output, (reg_onset_output ** 0.5) * velocity_output), dim=2
            )
            x, _ = self.reg_onset_gru(x)
            reg_onset_output = torch.sigmoid(self.reg_onset_fc(x))

            x = torch.cat((frame_output, reg_onset_output, reg_offset_output), dim=2)
            x, _ = self.frame_gru(x)
            frame_output = torch.sigmoid(self.frame_fc(x))
            return {
                "reg_onset_output": reg_onset_output,
                "reg_offset_output": reg_offset_output,
                "frame_output": frame_output,
                "velocity_output": velocity_output,
            }

    return {"RegressOnsetOffsetFrameVelocityCRNN": RegressOnsetOffsetFrameVelocityCRNN}


def build_model():
    return _torch_modules()["RegressOnsetOffsetFrameVelocityCRNN"]()


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=2)
def load_model(device: str):
    import torch

    path = weights_path()
    checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    model = build_model()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    model.eval()
    return model


def _enframe(audio, segment_samples: int):
    import numpy as np

    assert audio.shape[1] % segment_samples == 0
    batch = []
    pointer = 0
    while pointer + segment_samples <= audio.shape[1]:
        batch.append(audio[:, pointer: pointer + segment_samples])
        pointer += segment_samples // 2
    return np.concatenate(batch, axis=0)


def _deframe(x):
    import numpy as np

    if x.shape[0] == 1:
        return x[0]
    x = x[:, 0:-1, :]
    n, frames, _ = x.shape
    assert frames % 4 == 0
    parts = [x[0, 0: int(frames * 0.75)]]
    for i in range(1, n - 1):
        parts.append(x[i, int(frames * 0.25): int(frames * 0.75)])
    parts.append(x[-1, int(frames * 0.25):])
    return np.concatenate(parts, axis=0)


def frame_outputs(model, audio, batch_size: int = BATCH_SIZE) -> dict[str, Any]:
    import numpy as np
    import torch

    segment_samples = SEGMENT_SECONDS * SAMPLE_RATE
    audio = np.asarray(audio)[None, :]
    audio_len = audio.shape[1]
    pad_len = int(np.ceil(audio_len / segment_samples)) * segment_samples - audio_len
    audio = np.concatenate((audio, np.zeros((1, pad_len))), axis=1)
    segments = _enframe(audio, segment_samples)

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    collected: dict[str, list] = {}
    with torch.no_grad():
        for start in range(0, len(segments), batch_size):
            batch = torch.tensor(
                segments[start: start + batch_size], dtype=torch.float32
            ).to(device)
            for key, value in model(batch).items():
                collected.setdefault(key, []).append(value.detach().cpu().numpy())
    return {
        key: _deframe(np.concatenate(values, axis=0))
        for key, values in collected.items()
    }


def _binarize_regression(reg_output, threshold: float, neighbour: int):
    import numpy as np

    x = reg_output
    frames = x.shape[0]
    binary = np.zeros_like(x)
    shift = np.zeros_like(x)
    if frames <= 2 * neighbour:
        return binary, shift
    n = np.arange(neighbour, frames - neighbour)
    peak = x[n] > threshold
    for i in range(neighbour):
        peak &= ~(x[n - i] < x[n - i - 1])
        peak &= ~(x[n + i] < x[n + i + 1])
    rows, cols = np.nonzero(peak)
    rows = rows + neighbour
    prev, cur, nxt = x[rows - 1, cols], x[rows, cols], x[rows + 1, cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        shift_values = np.where(
            prev > nxt, (nxt - prev) / (cur - nxt) / 2, (nxt - prev) / (cur - prev) / 2
        )
    binary[rows, cols] = 1
    shift[rows, cols] = shift_values
    return binary, shift


def _detect_note_frames(frame_output, onset_output, onset_shift_output,
                        offset_output, offset_shift_output, velocity_output,
                        frame_threshold: float) -> list[list[float]]:
    output = []
    bgn = None
    frame_disappear = None
    offset_occur = None
    last = onset_output.shape[0] - 1
    for i in range(onset_output.shape[0]):
        if onset_output[i] == 1:
            if bgn:
                fin = max(i - 1, 0)
                output.append([bgn, fin, onset_shift_output[bgn], 0,
                               velocity_output[bgn]])
                frame_disappear, offset_occur = None, None
            bgn = i
        if bgn and i > bgn:
            if frame_output[i] <= frame_threshold and not frame_disappear:
                frame_disappear = i
            if offset_output[i] == 1 and not offset_occur:
                offset_occur = i
            if frame_disappear:
                if offset_occur and offset_occur - bgn > frame_disappear - offset_occur:
                    fin = offset_occur
                else:
                    fin = frame_disappear
                output.append([bgn, fin, onset_shift_output[bgn],
                               offset_shift_output[fin], velocity_output[bgn]])
                bgn, frame_disappear, offset_occur = None, None, None
            if bgn and (i - bgn >= MAX_NOTE_FRAMES or i == last):
                fin = i
                output.append([bgn, fin, onset_shift_output[bgn],
                               offset_shift_output[fin], velocity_output[bgn]])
                bgn, frame_disappear, offset_occur = None, None, None
    output.sort(key=lambda row: row[0])
    return output


def outputs_to_notes(outputs: dict[str, Any]) -> list[RawRileyNote]:
    import numpy as np

    onset, onset_shift = _binarize_regression(
        outputs["reg_onset_output"], ONSET_THRESHOLD, ONSET_NEIGHBOUR
    )
    offset, offset_shift = _binarize_regression(
        outputs["reg_offset_output"], OFFSET_THRESHOLD, OFFSET_NEIGHBOUR
    )
    frame = outputs["frame_output"]
    velocity = outputs["velocity_output"]
    rows: list[list[float]] = []
    pitches: list[int] = []
    for k in range(frame.shape[-1]):
        if not onset[:, k].any():
            continue
        found = _detect_note_frames(
            frame[:, k], onset[:, k], onset_shift[:, k], offset[:, k],
            offset_shift[:, k], velocity[:, k], FRAME_THRESHOLD,
        )
        rows += found
        pitches += [k + BEGIN_NOTE] * len(found)
    if not rows:
        return []
    table = np.array(rows)
    onsets = (table[:, 0] + table[:, 2]) / FRAMES_PER_SECOND
    offsets = (table[:, 1] + table[:, 3]) / FRAMES_PER_SECOND
    stacked = np.stack(
        (onsets, offsets, np.array(pitches), table[:, 4]), axis=-1
    ).astype(np.float32)
    return [
        (float(on), float(off), int(pitch), float(vel))
        for on, off, pitch, vel in stacked
    ]


def predict(audio_path: Path, device: str | None = None) -> list[RawRileyNote]:
    """Run the pinned Riley/GAPS model on an audio file (16 kHz mono)."""
    import librosa

    model = load_model(device or default_device())
    samples, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    if samples.size == 0:
        return []
    return outputs_to_notes(frame_outputs(model, samples))
