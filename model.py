# model.py
import torch
import torch.nn as nn


class SpectralPredictorLSTM(nn.Module):
    """
    2-layer LSTM that predicts mel filterbank statistics
    from log-magnitude spectrogram checkpoints.

    Input  : (batch, max_frames, 261) — 257 freq bins + 4 spectral stats
    Output : (batch, 80)              — mean + std of 40 mel channels
    """
    def __init__(self, input_dim=261, hidden_dim=256, output_dim=80):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim,
            num_layers=2, batch_first=True, dropout=0.2,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])   # use last timestep


class SpectralPredictorCNNLSTM(nn.Module):
    """
    1D-CNN + LSTM hybrid. Faster than pure LSTM; use if training is slow.

    Input  : (batch, max_frames, 261)
    Output : (batch, 80)
    """
    def __init__(self, input_dim=261, hidden_dim=256, output_dim=80):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(128, hidden_dim, num_layers=1, batch_first=True)
        self.fc   = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):                        # x: (B, T, F)
        x   = self.cnn(x.permute(0, 2, 1)).permute(0, 2, 1)  # (B, T, 128)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])
