"""Reproduction of the MSP-Conversation projection and bidirectional recurrent head."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTM(nn.Module):
    def __init__(self, feature_dim=1024, projection_dim=512, hidden_size=256,
                 dropout=0.5, output_dim=3, num_layers=2):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, projection_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(projection_dim, projection_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(projection_dim, projection_dim), nn.ReLU(),
        )
        self.recurrent = nn.LSTM(
            projection_dim, hidden_size, num_layers=num_layers, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0, batch_first=True,
        )
        self.output = nn.Linear(2 * hidden_size, output_dim)

    def forward(self, features, lengths, valid_mask):
        """Return [batch, time, attributes] predictions for right-padded windows."""
        lengths = lengths.cpu()
        width = features.size(1)
        if (lengths <= 0).any() or (lengths > width).any():
            raise ValueError("Invalid sequence lengths")
        expected = torch.arange(width) < lengths[:, None]
        if not torch.equal(expected, valid_mask.cpu()):
            raise ValueError("Use right padding and valid_mask, not a supervision mask")

        # Include both halves of each overlap as context. Only the loss uses
        # midpoint ownership. Packing skips padding in both LSTM directions.
        packed = pack_padded_sequence(
            self.projection(features), lengths, batch_first=True, enforce_sorted=False
        )
        # Omitting initial states starts each window with zero hidden and cell states.
        encoded, _ = self.recurrent(packed)
        padded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=width)
        return self.output(padded).masked_fill(~expected.to(features.device)[..., None], 0)
