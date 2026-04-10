# AI–HPC Hybrid Project
## Checkpoint-Driven AI Acceleration of Distributed Spectral Feature Extraction in Large-Scale Audio Signal Processing Pipelines

**Course:** High-Performance Computing  
**Hardware:** ASUS TUF F16 — RTX 5060 Ti (8 GB VRAM) · i7-14650HX (16 cores / 24 threads)  
**Environment:** `conda activate aihpc` (Python 3.11, PyTorch 2.10 + CUDA 12.8)

---

## Project Summary

This project builds a **Checkpoint-Driven AI–HPC hybrid system** for audio spectral feature extraction and forensic speaker recognition.

**Core idea:** The HPC pipeline computes expensive Short-Time Fourier Transforms (STFT) in parallel using all CPU cores and the GPU. The intermediate spectral state (the *checkpoint*) is saved to HDF5 disk. An AI model (2-layer LSTM) then *predicts* downstream log-mel filterbank statistics from the checkpoint — skipping the full feature computation during inference while maintaining accuracy within defined tolerances.

---

## Quick Start (Reproduce from Scratch)

```bash
# 1. Create environment
conda env create -f environment.yml
conda activate aihpc

# 2. Verify GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 3. Run hardware benchmarks
python benchmark_cpu.py
python benchmark_gpu.py

# 4. Prepare dataset — VCTK (extract VCTK-Corpus-0.92.zip into data/raw/ first)
python prepare_dataset.py --dataset vctk

# 5. Run HPC pipeline (builds HDF5 checkpoints)
#    Single-process (Windows / debug):
python hpc_pipeline.py --split train
python hpc_pipeline.py --split val
python hpc_pipeline.py --split test
#    MPI across nodes (Linux / cloud):
mpiexec -n 4 python hpc_pipeline.py --split train

# 6. Train AI model
python train.py

# 7. Evaluate
python evaluate.py
```

---

## Project Structure

```
HPC_AI/
├── config.py                 # All parameters — single source of truth (v5)
├── prepare_dataset.py        # Phase 1: preprocess VCTK audio → .npy chunks
├── benchmark_cpu.py          # Phase 0: CPU throughput baseline
├── benchmark_gpu.py          # Phase 0: GPU STFT throughput baseline
├── monitor_gpu.py            # Utility: live GPU temperature / VRAM monitor
├── generate_synthetic_data.py# Utility: generate synthetic .wav for testing
├── hpc_pipeline.py           # Phase 2: MPI-aware parallel STFT → HDF5 checkpoint
├── pipeline_benchmark.py     # Phase 2: checkpoint validity + throughput check
├── model.py                  # Phase 3: SpectralPredictorLSTM / CNN-LSTM
├── train.py                  # Phase 3: AMP training loop (v5)
├── dataset.py                # Phase 3: CheckpointDataset — log-mel target (v5)
├── evaluate.py               # Phase 4: metrics + all 5 plots (v5)
│
├── data/
│   ├── raw/                  # Raw VCTK .flac files (wav48_silence_trimmed/)
│   ├── processed/            # Segmented .npy audio chunks (per speaker)
│   ├── synthetic_wav/        # Synthetic audio for pipeline testing
│   ├── metadata_all.csv      # All 27,399 chunks: filename, speaker_id, duration
│   ├── metadata_train.csv    # Speaker-disjoint train split (89 speakers)
│   ├── metadata_val.csv      # Speaker-disjoint validation split (11 speakers)
│   └── metadata_test.csv     # Speaker-disjoint test split (10 speakers)
│
├── checkpoints/              # 27,399 HDF5 checkpoint files — 110 speaker dirs
├── saved_models/             # Trained .pth weights (best_model.pth)
├── plots/                    # All 5 visualisation PNGs (Phase 4 output)
├── logs/                     # Timing logs, benchmark results, accuracy report
│
├── environment.yml           # Pinned conda environment
├── requirements.txt          # Pip fallback
├── AI_HPC_Implementation_Plan.docx  # Design document
└── README.md                 # This file
```

---

## Hardware Utilisation Summary (Phase 0 Results)

| Component | Spec | Role |
|-----------|------|------|
| CPU i7-14650HX | 16 cores (8P+8E) / 24 threads | Audio ingestion, framing, spectral stats |
| GPU RTX 5060 Ti | 8.55 GB VRAM, CUDA 12.8 | Batched STFT, AI model training |
| GPU STFT throughput | **136,140 segs/sec** (batch=512, 0.415 GB VRAM) | Phase 2 |
| GPU VRAM headroom | ~8.1 GB free during STFT | Large training batches remain safe |

---

## Checkpoint Design

The checkpoint is the bridge between HPC and AI. It is saved **after GPU STFT** and **before mel-filterbank computation**.

| Field | Shape | Description |
|-------|-------|-------------|
| `log_magnitude_spectra` | (N_frames, 257) | `log1p` magnitude STFT output, float32 |
| `spectral_stats` | (N_frames, 4) | Centroid, rolloff, bandwidth, flatness |

**AI model input:** `(128, 261)` — 128 frames × (257 freq bins + 4 spectral stats)  
**AI model output:** `(80,)` — log-mel mean (dims 0–39) + log-mel std (dims 40–79) across all frames

Using **log-mel** (log1p of linear mel) compresses the dynamic range so all 40 channels sit on a uniform scale (~0–6), making MSE loss and LSTM prediction well-conditioned.

---

## Key Parameters (see `config.py` v5)

| Parameter | Value | Note |
|-----------|-------|------|
| `SAMPLE_RATE` | 16,000 Hz | Standard for speech |
| `CHUNK_DURATION` | 3.0 s | 48,000 samples per segment |
| `HOP_DURATION` | 0.5 s | Overlap between segments |
| `N_FFT` | 512 | 257 unique freq bins |
| `HOP_LENGTH` | 160 | 10 ms at 16 kHz |
| `WIN_LENGTH` | 400 | 25 ms at 16 kHz |
| `N_MELS` | 40 | Mel filterbank channels |
| `GPU_BATCH_STFT` | 512 | Optimal from Phase 0 benchmark |
| `GPU_BATCH_TRAIN` | 128 | Safe at float16 AMP |
| `N_CPU_WORKERS` | 2 (Windows) / 16 (Linux) | Windows paging file limit; change to 16 on Linux/cloud |
| `NUM_EPOCHS` | 100 | Up from 50 in v4 |
| `EARLY_STOP_PATIENCE` | 15 | Up from 10 in v4 |
| `LR` | 1e-3 | Up from 3e-4 in v4 (faster early convergence) |
| `WEIGHT_DECAY` | 1e-4 | AdamW regularisation |

### Accuracy Thresholds (defined in `config.py`, used by `evaluate.py`)

| Metric | Threshold |
|--------|-----------|
| `THRESHOLD_RMSE` | < 0.05 |
| `THRESHOLD_MAE` | < 0.03 |
| `THRESHOLD_COS_SIM` | > 0.90 |
| `THRESHOLD_R2` | > 0.85 |
| `THRESHOLD_BASELINE` | > 15% improvement over Ridge |

---

## Dataset

**VCTK Corpus 0.92** — used for all phases
- 110 speakers (p225–p376, s5), diverse British English accents
- Source: `VCTK-Corpus-0.92.zip` (~11.7 GB) — extract into `data/raw/wav48_silence_trimmed/`
- Preprocessed with `prepare_dataset.py --dataset vctk` (mic1 recordings only)
- Resampled to 16 kHz, normalised to −3 dBFS, segmented into 3 s chunks with 0.5 s hop

| Split | Speakers | Chunks |
|-------|----------|--------|
| Train | 89 | 22,392 |
| Val | 11 | 2,805 |
| Test | 10 | 2,202 |
| **Total** | **110** | **27,399** |

Splits are **speaker-disjoint** — no speaker appears in more than one split.

---

## v5 Changes (2026-04-10)

### `config.py`
- `NUM_EPOCHS` 50 → **100**, `EARLY_STOP_PATIENCE` 10 → **15**, `LR` 3e-4 → **1e-3**
- `N_CPU_WORKERS = 2` on Windows (paging file limit); set to 16 on Linux/cloud nodes
- Accuracy thresholds (`THRESHOLD_RMSE`, etc.) are now named constants imported by `evaluate.py`
- `OUTPUT_DIM = 80` described as 40 log-mel mean + 40 log-mel std

### `dataset.py`
- **Target reformulated:** now uses **log-mel mean + log-mel std** (`log1p` of linear mel) rather than normalised linear mel. This puts all 80 output dimensions on a uniform scale, fixing poor R² and Ridge comparison.
- Standalone `_compute_target(log_mag)` helper function extracted for clarity

### `train.py`
- Migrated AMP to `torch.amp.autocast('cuda')` / `GradScaler('cuda')` (removes `FutureWarning`)
- `num_workers=0` enforced (Windows multiprocessing safety)

### `evaluate.py`
- **Ridge baseline vectorised:** replaced 22,392 sequential HDF5 reads with batched `DataLoader` pass — reduces baseline computation from hours to seconds
- Thresholds now read from `config.py` (single source of truth)
- Report file written with explicit `encoding='utf-8'` (Windows cp1252 fix)
- Summary prints pass/fail count and overall result grade

---

## Phases

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Hardware Profiling & Baseline | ✅ Complete |
| 1 | Dataset Preparation (VCTK, 27,399 chunks) | ✅ Complete |
| 2 | HPC Pipeline → 27,399 HDF5 checkpoints | ✅ Complete (0 invalid) |
| 3 | AI Model Training (LSTM, log-mel target) | ✅ Complete (100 epochs, v5) |
| 4 | Validation & Reproducibility | 🔄 In progress |
| 5 | Forensic Speaker Extension (EER/PLDA) | ❌ Not started |
