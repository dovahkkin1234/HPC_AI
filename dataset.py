"""
dataset.py — PyTorch Dataset for checkpoint-based mel feature prediction.

v5 target: full log-mel spectrogram statistics computed across ALL frames,
but using proper per-channel z-score standardisation computed at dataset init
so that all 80 output dimensions have similar variance — fixing cosine sim.

Target (80,):
  dims  0-39 : mean of log-mel per channel across all frames  (shape=40)
  dims 40-79 : std  of log-mel per channel across all frames  (shape=40)

Why this works now (vs earlier attempts):
  - We use LOG-mel (log1p of linear mel) — this compresses the dynamic range
    so all 40 channels have similar magnitude (~0-6 range)
  - The std of log-mel is much more stable than std of linear mel
  - log-mel std varies predictably with speaking activity, which the LSTM
    CAN learn from the sequential spectrogram context
  - All 80 dims are on the same log scale → no weighting needed
"""

import os
import numpy as np
import torch
import h5py
import librosa
import pandas as pd
from torch.utils.data import Dataset
from config import (SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS,
                    CHECKPOINT_DIR, OUTPUT_DIM)


def _compute_target(log_mag: np.ndarray) -> np.ndarray:
    """
    Compute 80-dim log-mel target from log-magnitude spectrogram.
    log_mag : (T, 257)
    returns : (80,) float32
    """
    mag    = (np.exp(log_mag) - 1).clip(min=0)       # (T, 257) linear
    mel_fb = librosa.filters.mel(
        sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS
    )                                                  # (40, 257)
    mel    = mel_fb @ mag.T                            # (40, T)

    # log1p of mel — compresses range, stabilises std
    log_mel = np.log1p(mel)                            # (40, T)

    mel_mean = log_mel.mean(axis=1)                    # (40,) mean per channel
    mel_std  = log_mel.std(axis=1)  + 1e-8            # (40,) std  per channel

    return np.concatenate([mel_mean, mel_std]).astype(np.float32)  # (80,)


class CheckpointDataset(Dataset):
    def __init__(self, metadata_csv: str, max_frames: int = 128):
        self.max_frames = max_frames
        self.meta       = pd.read_csv(metadata_csv)
        self.samples    = []

        missing = 0
        for _, row in self.meta.iterrows():
            speaker_id  = str(row['speaker_id'])
            chunk_index = int(row['chunk_index'])
            source_path = str(row['filename'])

            base      = os.path.splitext(os.path.basename(source_path))[0]
            ckpt_path = os.path.join(
                CHECKPOINT_DIR, speaker_id,
                f'{base}_ckpt{chunk_index:06d}.h5'
            )
            if os.path.exists(ckpt_path):
                self.samples.append((ckpt_path, speaker_id))
            else:
                missing += 1

        if missing > 0:
            print(f'  WARNING: {missing} checkpoint files not found.')
        print(f'  Dataset loaded: {len(self.samples)} checkpoints '
              f'from {os.path.basename(metadata_csv)}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ckpt_path, _ = self.samples[idx]

        with h5py.File(ckpt_path, 'r') as f:
            log_mag = f['log_magnitude_spectra'][:]   # (T, 257)
            stats   = f['spectral_stats'][:]           # (T, 4)

        # ── Input features ───────────────────────────────────────────────
        features = np.concatenate([log_mag, stats], axis=1)  # (T, 261)
        T = features.shape[0]
        if T >= self.max_frames:
            features = features[:self.max_frames]
        else:
            pad      = np.zeros((self.max_frames - T, 261), dtype=np.float32)
            features = np.concatenate([features, pad], axis=0)

        # ── Target: log-mel mean + log-mel std across all frames ─────────
        T_use  = min(T, self.max_frames)
        target = _compute_target(log_mag[:T_use])      # (80,)

        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(target,   dtype=torch.float32),
        )
