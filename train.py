"""
train.py — Phase 3: AI Model Training (v5)

Changes from v4:
  - Plain MSELoss on log-mel targets (uniform scale, no weighting needed)
  - num_workers=0 (Windows-safe)
  - Clean AMP syntax (no FutureWarning)
"""

import os, time, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from model   import SpectralPredictorLSTM
from dataset import CheckpointDataset
from config  import (
    SEED, MODEL_DIR, LOG_DIR, DATA_DIR,
    GPU_BATCH_TRAIN, NUM_EPOCHS, EARLY_STOP_PATIENCE,
    LR, WEIGHT_DECAY,
)

torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR,   exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Training on : {device}')
if device.type == 'cuda':
    print(f'GPU         : {torch.cuda.get_device_name(0)}')

# ── Datasets ───────────────────────────────────────────────────────────────
print('\nLoading datasets...')
train_ds = CheckpointDataset(os.path.join(DATA_DIR, 'metadata_train.csv'))
val_ds   = CheckpointDataset(os.path.join(DATA_DIR, 'metadata_val.csv'))

if len(train_ds) == 0:
    raise RuntimeError('No training samples found. Run hpc_pipeline.py first.')

train_loader = DataLoader(train_ds, batch_size=GPU_BATCH_TRAIN,
                          shuffle=True, num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=GPU_BATCH_TRAIN,
                          shuffle=False, num_workers=0, pin_memory=True)
print(f'Train : {len(train_ds)} | Val : {len(val_ds)}')

# ── Model ──────────────────────────────────────────────────────────────────
model     = SpectralPredictorLSTM().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
criterion = nn.MSELoss()
scaler    = GradScaler('cuda')

print(f'Parameters  : {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
print(f'LR={LR}  |  epochs={NUM_EPOCHS}  |  patience={EARLY_STOP_PATIENCE}')
print('=' * 65)

best_val_loss = float('inf')
patience_ctr  = 0
train_losses, val_losses = [], []

for epoch in range(NUM_EPOCHS):
    t0 = time.perf_counter()

    # ── Train ──────────────────────────────────────────────────────────
    model.train()
    epoch_loss = 0.0
    for x, y in train_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast('cuda'):
            pred = model(x)
            loss = criterion(pred, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss += loss.item()

    avg_train = epoch_loss / len(train_loader)
    train_losses.append(avg_train)

    # ── Validate ───────────────────────────────────────────────────────
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast('cuda'):
                pred = model(x)
                loss = criterion(pred, y)
            val_loss += loss.item()

    avg_val = val_loss / max(len(val_loader), 1)
    val_losses.append(avg_val)
    scheduler.step(avg_val)

    print(f'Epoch {epoch+1:03d}/{NUM_EPOCHS} | '
          f'Train: {avg_train:.6f} | Val: {avg_val:.6f} | '
          f'{time.perf_counter()-t0:.1f}s')

    if avg_val < best_val_loss:
        best_val_loss = avg_val
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'best_model.pth'))
        patience_ctr = 0
        print(f'          ✓ Best model saved (val={best_val_loss:.6f})')
    else:
        patience_ctr += 1
        if patience_ctr >= EARLY_STOP_PATIENCE:
            print(f'\nEarly stopping at epoch {epoch+1}')
            break

with open(os.path.join(LOG_DIR, 'training_losses.json'), 'w') as f:
    json.dump({'train': train_losses, 'val': val_losses}, f, indent=2)

print(f'\n{"=" * 65}')
print(f'Done. Best val loss: {best_val_loss:.6f}')
print(f'Model: {os.path.join(MODEL_DIR, "best_model.pth")}')
print('Next: python evaluate.py')
