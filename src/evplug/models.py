"""Model definitions and the vehicle-level data split."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit

from evplug.config import SEED, TEST_SIZE


def split_by_vehicle(vehicle_ids, test_size: float = TEST_SIZE, seed: int = SEED):
    """Split rows into train / val / test so that no vehicle appears in two sets.

    `test_size` of the vehicles are held out, then divided evenly into
    validation and test. Returns an array of "train" / "val" / "test" labels.
    """
    vehicle_ids = np.asarray(vehicle_ids)
    idx = np.arange(len(vehicle_ids))
    tr, rest = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
                    .split(idx, groups=vehicle_ids))
    va_r, te_r = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
                      .split(rest, groups=vehicle_ids[rest]))
    split = np.empty(len(vehicle_ids), dtype=object)
    split[tr], split[rest[va_r]], split[rest[te_r]] = "train", "val", "test"
    return split


class PlugGRU(nn.Module):
    """Two-layer GRU over a vehicle's daily history, joined with same-day features.

    s: (batch, days, seq_features) - one row per past day
    h: (batch, head_features)      - today's pre-18:00 and static features
    Returns one logit per vehicle-night.
    """

    def __init__(self, f_seq: int, f_head: int, hid: int = 64):
        super().__init__()
        self.gru = nn.GRU(f_seq, hid, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hid + f_head, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, s: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        _, z = self.gru(s)
        return self.head(torch.cat([z[-1], h], 1)).squeeze(1)
