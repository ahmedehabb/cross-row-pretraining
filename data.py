"""
Fair Data Preparation for Grid2D vs Standard NTP.

Guarantees that for any step `step_idx`:
  - We sample the EXACT SAME `N_docs` contiguous spans of length `K * L + 1`.
  - `ntp_L` sees them as (N_docs * K, L) independent chunks (zero cross-row interaction).
  - `ntp_2L` sees them as (N_docs, K * L) full sequences.
  - `grid2d_*` sees them as (N_docs, K * L) folded into (K, L) with the 2D mask.

Every single mode sees the EXACT SAME tokens in the EXACT SAME order on every step!
"""

import os
import urllib.request
import torch


TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_tiny_shakespeare(data_dir: str) -> tuple[torch.Tensor, torch.Tensor, int]:
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "tinyshakespeare.txt")
    if not os.path.exists(path):
        print(f"Downloading TinyShakespeare to {path}...")
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    return train_data, val_data, len(chars)


class FairStreamSampler:
    """
    Deterministic sampler so every model variant sees the EXACT same token spans
    at every step, isolating architecture/objective effects from data ordering.
    """

    def __init__(self, data: torch.Tensor, N_docs: int, K: int, L: int, seed: int = 42):
        self.data = data
        self.N_docs = N_docs
        self.K = K
        self.L = L
        self.span_len = K * L
        self.seed = seed
        self.max_start = len(data) - self.span_len - 1
        assert self.max_start > 0, "Dataset too small for span_len!"

    def get_batch(self, step: int, mode: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator()
        g.manual_seed(self.seed + step * 1009)
        starts = torch.randint(0, self.max_start, (self.N_docs,), generator=g)

        offsets = torch.arange(self.span_len + 1).unsqueeze(0)  # (1, K*L + 1)
        spans = self.data[starts.unsqueeze(1) + offsets]        # (N_docs, K*L + 1)

        x = spans[:, :-1]  # (N_docs, K*L)
        y = spans[:, 1:]   # (N_docs, K*L)

        if mode == "ntp_L":
            # Split each K*L span into K independent rows of length L
            # Note: y[:, r*L + L - 1] is still the true next token x_{(r+1)*L} (standard chunking!)
            x = x.reshape(self.N_docs * self.K, self.L)
            y = y.reshape(self.N_docs * self.K, self.L)
        elif mode in ("ntp_2L", "grid2d_ntp", "grid2d_ntp_fim"):
            # Keep as (N_docs, K*L)
            pass
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return x.to(device), y.to(device)
