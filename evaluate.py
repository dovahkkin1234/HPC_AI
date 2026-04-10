"""
evaluate.py — Phase 4: Validation, Accuracy Report & All 5 Plots (v5)

Fixes vs v4:
  - Plot save path uses os.path.join(PLOT_DIR, ...) correctly
  - Creates PLOT_DIR if it doesn't exist
  - UTF-8 report file (Windows cp1252 fix)
  - Fast Ridge baseline (vectorised, not sequential h5py reads)
  - num_workers=0 (Windows-safe)
"""

import os, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data  import DataLoader
from sklearn.metrics   import r2_score
from sklearn.linear_model import Ridge

from model   import SpectralPredictorLSTM
from dataset import CheckpointDataset
from config  import (
    MODEL_DIR, PLOT_DIR, LOG_DIR, DATA_DIR,
    GPU_BATCH_TRAIN, SEED,
    THRESHOLD_RMSE, THRESHOLD_MAE,
    THRESHOLD_COS_SIM, THRESHOLD_R2, THRESHOLD_BASELINE,
)

# ── Make sure output dirs exist ────────────────────────────────────────────
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(LOG_DIR,  exist_ok=True)
print(f'Plots will be saved to: {PLOT_DIR}')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Evaluating on: {device}')

# ── Load model ─────────────────────────────────────────────────────────────
model_path = os.path.join(MODEL_DIR, 'best_model.pth')
if not os.path.exists(model_path):
    raise FileNotFoundError(f'Model not found: {model_path}\nRun train.py first.')

model = SpectralPredictorLSTM().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print(f'Model loaded: {model_path}')

# ── Test dataset ───────────────────────────────────────────────────────────
print('\nLoading test dataset...')
test_ds = CheckpointDataset(os.path.join(DATA_DIR, 'metadata_test.csv'))
test_loader = DataLoader(test_ds, batch_size=GPU_BATCH_TRAIN,
                         shuffle=False, num_workers=0, pin_memory=True)

# ── LSTM inference ─────────────────────────────────────────────────────────
print('Running LSTM inference...')
all_preds, all_targets = [], []
with torch.no_grad():
    for x, y in test_loader:
        pred = model(x.to(device)).cpu().numpy()
        all_preds.append(pred)
        all_targets.append(y.numpy())

preds   = np.concatenate(all_preds)    # (N_test, 80)
targets = np.concatenate(all_targets)  # (N_test, 80)

# ── Metrics ────────────────────────────────────────────────────────────────
rmse    = float(np.sqrt(((preds - targets)**2).mean()))
mae     = float(np.abs(preds - targets).mean())
r2      = float(r2_score(targets, preds))
n_p     = np.linalg.norm(preds,   axis=1, keepdims=True) + 1e-8
n_t     = np.linalg.norm(targets, axis=1, keepdims=True) + 1e-8
cos_sim = float(((preds/n_p)*(targets/n_t)).sum(axis=1).mean())

# ── Ridge baseline (fast — vectorised batch loading) ──────────────────────
print('Training Ridge baseline (fast)...')
train_ds = CheckpointDataset(os.path.join(DATA_DIR, 'metadata_train.csv'))
train_loader_r = DataLoader(train_ds, batch_size=512,
                             shuffle=False, num_workers=0, pin_memory=False)

X_tr, y_tr, X_te = [], [], []
with torch.no_grad():
    for x, y in train_loader_r:
        X_tr.append(x.mean(dim=1).numpy())   # mean over time axis → (B, 261)
        y_tr.append(y.numpy())
    for x, _ in test_loader:
        X_te.append(x.mean(dim=1).numpy())

X_train = np.concatenate(X_tr)
y_train = np.concatenate(y_tr)
X_test  = np.concatenate(X_te)

ridge       = Ridge(alpha=1.0, random_state=SEED).fit(X_train, y_train)
ridge_preds = ridge.predict(X_test)
ridge_rmse  = float(np.sqrt(((ridge_preds - targets)**2).mean()))
improvement = (ridge_rmse - rmse) / ridge_rmse * 100

# ── Accuracy report ────────────────────────────────────────────────────────
def flag(val, thr, higher=False):
    ok = val >= thr if higher else val <= thr
    return 'PASS' if ok else 'FAIL'

report = f"""
ACCURACY REPORT
===============
Dataset      : VCTK (109 speakers, real speech)
Test samples : {len(test_ds)}
Target       : log-mel mean + log-mel std across all frames, shape (80,)

LSTM  RMSE       : {rmse:.4f}    (target < {THRESHOLD_RMSE})  {flag(rmse, THRESHOLD_RMSE)}
LSTM  MAE        : {mae:.4f}    (target < {THRESHOLD_MAE})  {flag(mae, THRESHOLD_MAE)}
LSTM  Cosine Sim : {cos_sim:.4f}    (target > {THRESHOLD_COS_SIM})  {flag(cos_sim, THRESHOLD_COS_SIM, higher=True)}
LSTM  R2 Score   : {r2:.4f}    (target > {THRESHOLD_R2})  {flag(r2, THRESHOLD_R2, higher=True)}

Ridge RMSE       : {ridge_rmse:.4f}
LSTM vs Ridge    : {improvement:.1f}%  (target > {THRESHOLD_BASELINE}%)  {flag(-improvement, -THRESHOLD_BASELINE)}
"""
print(report)

report_path = os.path.join(LOG_DIR, 'accuracy_report.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)
print(f'Report saved: {report_path}')

# ════════════════════════════════════════════════════════════════════════════
# PLOT 1 — Loss curves
# ════════════════════════════════════════════════════════════════════════════
curves_path = os.path.join(LOG_DIR, 'training_losses.json')
p1 = os.path.join(PLOT_DIR, 'loss_curves.png')
if os.path.exists(curves_path):
    with open(curves_path) as f:
        L = json.load(f)
    plt.figure(figsize=(10, 5))
    plt.plot(L['train'], label='Train Loss',      color='steelblue', lw=2)
    plt.plot(L['val'],   label='Validation Loss', color='orange',    lw=2)
    plt.xlabel('Epoch'); plt.ylabel('MSE Loss')
    plt.title('Training & Validation Loss Curves')
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(p1, dpi=150); plt.close()
    print(f'Plot 1 saved: {p1}')
else:
    print('Plot 1 skipped: training_losses.json not found')

# ════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Predicted vs HPC (3 samples)
# ════════════════════════════════════════════════════════════════════════════
p2 = os.path.join(PLOT_DIR, 'spectrogram_overlay.png')
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
for i in range(3):
    axes[i,0].bar(range(80), targets[i], alpha=0.7,
                  label='HPC Ground Truth', color='steelblue')
    axes[i,0].bar(range(80), preds[i],    alpha=0.7,
                  label='AI Predicted',    color='orange')
    axes[i,0].set_title(f'Sample {i+1} — Feature Comparison')
    axes[i,0].set_xlabel('Dim (0-39: log-mel mean | 40-79: log-mel std)')
    axes[i,0].legend(fontsize=8)

    lim = max(targets[i].max(), preds[i].max()) * 1.05
    axes[i,1].scatter(targets[i], preds[i], alpha=0.6, s=20, color='steelblue')
    axes[i,1].plot([0, lim], [0, lim], 'r--', lw=1, label='Perfect prediction')
    axes[i,1].set_xlabel('HPC Target'); axes[i,1].set_ylabel('AI Prediction')
    axes[i,1].set_title(f'Sample {i+1} — Scatter (ideal = diagonal)')
    axes[i,1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(p2, dpi=150); plt.close()
print(f'Plot 2 saved: {p2}')

# ════════════════════════════════════════════════════════════════════════════
# PLOT 3 — Error distribution histogram
# ════════════════════════════════════════════════════════════════════════════
p3 = os.path.join(PLOT_DIR, 'error_histogram.png')
per_rmse = np.sqrt(((preds - targets)**2).mean(axis=1))
plt.figure(figsize=(10, 5))
plt.hist(per_rmse, bins=50, color='steelblue', edgecolor='white', alpha=0.85)
plt.axvline(rmse,            color='red',   linestyle='--',
            label=f'Mean RMSE: {rmse:.4f}')
plt.axvline(THRESHOLD_RMSE, color='green', linestyle='--',
            label=f'Target: {THRESHOLD_RMSE}')
plt.xlabel('Per-sample RMSE'); plt.ylabel('Count')
plt.title('Error Distribution — Test Set')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(p3, dpi=150); plt.close()
print(f'Plot 3 saved: {p3}')

# ════════════════════════════════════════════════════════════════════════════
# PLOT 4 — Metric comparison bar chart
# ════════════════════════════════════════════════════════════════════════════
p4 = os.path.join(PLOT_DIR, 'metric_comparison.png')
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

b0 = axes[0].bar(['LSTM', 'Ridge', 'Threshold'],
                  [rmse, ridge_rmse, THRESHOLD_RMSE],
                  color=['steelblue', 'orange', 'green'],
                  alpha=0.85, edgecolor='white')
axes[0].set_title('RMSE Comparison (lower is better)')
axes[0].set_ylabel('RMSE')
for bar, v in zip(b0, [rmse, ridge_rmse, THRESHOLD_RMSE]):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.0002,
                 f'{v:.4f}', ha='center', fontsize=9)

b1 = axes[1].bar(['LSTM', 'Threshold'],
                  [cos_sim, THRESHOLD_COS_SIM],
                  color=['steelblue', 'green'],
                  alpha=0.85, edgecolor='white')
axes[1].set_title('Cosine Similarity (higher is better)')
axes[1].set_ylabel('Cosine Similarity'); axes[1].set_ylim(0, 1.05)
for bar, v in zip(b1, [cos_sim, THRESHOLD_COS_SIM]):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.01,
                 f'{v:.4f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig(p4, dpi=150); plt.close()
print(f'Plot 4 saved: {p4}')

# ════════════════════════════════════════════════════════════════════════════
# PLOT 5 — Per-dimension MAE
# ════════════════════════════════════════════════════════════════════════════
p5 = os.path.join(PLOT_DIR, 'feature_deviation.png')
per_dim = np.abs(preds - targets).mean(axis=0)
colors  = ['steelblue'] * 40 + ['darkorange'] * 40
plt.figure(figsize=(14, 5))
plt.bar(range(80), per_dim, color=colors, alpha=0.85)
plt.axhline(THRESHOLD_MAE, color='red', linestyle='--',
            label=f'Target MAE: {THRESHOLD_MAE}')
plt.axvline(39.5, color='gray', linestyle=':', alpha=0.7,
            label='Mean | Std boundary')
plt.xlabel('Output Dim (blue 0-39: log-mel mean | orange 40-79: log-mel std)')
plt.ylabel('MAE'); plt.title('Per-Dimension MAE Across 80 Output Features')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig(p5, dpi=150); plt.close()
print(f'Plot 5 saved: {p5}')

# ── Final summary ──────────────────────────────────────────────────────────
passes = sum([
    rmse    <= THRESHOLD_RMSE,
    mae     <= THRESHOLD_MAE,
    cos_sim >= THRESHOLD_COS_SIM,
    r2      >= THRESHOLD_R2,
    improvement >= THRESHOLD_BASELINE,
])
print(f'\n{"=" * 55}')
print(f'Metrics passing : {passes}/5')
print(f'RMSE            : {rmse:.4f}  ({"PASS" if rmse <= THRESHOLD_RMSE else "FAIL"})')
print(f'MAE             : {mae:.4f}  ({"PASS" if mae <= THRESHOLD_MAE else "FAIL"})')
print(f'Cosine Sim      : {cos_sim:.4f}  ({"PASS" if cos_sim >= THRESHOLD_COS_SIM else "FAIL"})')
print(f'R2 Score        : {r2:.4f}  ({"PASS" if r2 >= THRESHOLD_R2 else "FAIL"})')
print(f'vs Ridge        : {improvement:.1f}%  ({"PASS" if improvement >= THRESHOLD_BASELINE else "FAIL"})')
print(f'{"=" * 55}')
if passes == 5:
    print('Result: FULL PASS')
elif passes >= 3:
    print('Result: STRONG PARTIAL PASS')
else:
    print('Result: NEEDS IMPROVEMENT')
