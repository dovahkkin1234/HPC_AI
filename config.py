"""
config.py — Single source of truth for all pipeline parameters. v5
"""

import os

# ── Reproducibility ────────────────────────────────────────────────────────
SEED = 42

# ── Audio ──────────────────────────────────────────────────────────────────
SAMPLE_RATE    = 16000
CHUNK_DURATION = 3.0
HOP_DURATION   = 0.5
CHUNK_SAMPLES  = int(SAMPLE_RATE * CHUNK_DURATION)
HOP_SAMPLES    = int(SAMPLE_RATE * HOP_DURATION)

# ── STFT / spectral ────────────────────────────────────────────────────────
N_FFT        = 512
HOP_LENGTH   = 160
WIN_LENGTH   = 400
N_MELS       = 40
N_MFCC       = 13
PRE_EMPHASIS = 0.97

# ── Hardware ───────────────────────────────────────────────────────────────
# N_CPU_WORKERS=2 for Windows (paging file limit).
# Change to 16 on Linux / cloud nodes.
N_CPU_WORKERS   = 2
GPU_BATCH_STFT  = 512
GPU_BATCH_TRAIN = 128
USE_AMP         = True

# ── Model ──────────────────────────────────────────────────────────────────
INPUT_DIM  = 261   # 257 freq bins + 4 spectral stats
HIDDEN_DIM = 256
OUTPUT_DIM = 80    # 40 log-mel mean + 40 log-mel std (over all frames)
EMBED_DIM  = 128   # Phase 5

# ── Training ───────────────────────────────────────────────────────────────
NUM_EPOCHS          = 100
EARLY_STOP_PATIENCE = 15
LR                  = 1e-3
WEIGHT_DECAY        = 1e-4

# ── Accuracy thresholds ────────────────────────────────────────────────────
THRESHOLD_RMSE      = 0.05
THRESHOLD_MAE       = 0.03
THRESHOLD_COS_SIM   = 0.90
THRESHOLD_R2        = 0.85
THRESHOLD_BASELINE  = 15.0

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, 'data')
RAW_DIR         = os.path.join(DATA_DIR, 'raw')
PROCESSED_DIR   = os.path.join(DATA_DIR, 'processed')
CHECKPOINT_DIR  = os.path.join(BASE_DIR, 'checkpoints')
MODEL_DIR       = os.path.join(BASE_DIR, 'saved_models')
PLOT_DIR        = os.path.join(BASE_DIR, 'plots')
LOG_DIR         = os.path.join(BASE_DIR, 'logs')

# ── Dataset ────────────────────────────────────────────────────────────────
VCTK_ROOT = os.path.join(RAW_DIR, 'wav48_silence_trimmed')

# ── MPI ────────────────────────────────────────────────────────────────────
MPI_RANKS = 4
