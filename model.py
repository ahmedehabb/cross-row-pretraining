"""
Grid2D-LLM: 2D Folded-Batch Attention (r' <= r AND c' <= c) with Dual NTP + FIM.

Supports 4 fair comparison modes on the exact same token budget per step (N * K * L):
  - 'ntp_L'          : Standard chunked NTP, shape (N*K, L), causal mask within L
  - 'ntp_2L'         : Full-context NTP, shape (N, K*L), full causal mask across K*L
  - 'grid2d_ntp'     : 2D folded-batch (N, K, L), mask (r' <= r & c' <= c), NTP only
  - 'grid2d_ntp_fim' : 2D folded-batch (N, K, L), mask (r' <= r & c' <= c), NTP + FIM
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    L: int = 64          # chunk length per row
    K: int = 2           # number of folded rows (effective span = K * L)
    dropout: float = 0.0
    rope_theta: float = 10000.0
    fim_weight: float = 0.5


def build_rope_cache(max_seq_len: int, head_dim: int, theta: float = 10000.0, device=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, n_head, T, head_dim), cos/sin: (T, head_dim/2)
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def build_grid2d_mask(K: int, L: int, device=None) -> torch.Tensor:
    """
    Boolean mask of shape (K*L, K*L) where True means ALLOWED to attend.
    Token index i = r * L + c attends to j = r' * L + c' iff (r' <= r) AND (c' <= c).
    """
    T = K * L
    idx = torch.arange(T, device=device)
    rows = idx // L
    cols = idx % L
    allow = (rows.unsqueeze(0) <= rows.unsqueeze(1)) & (cols.unsqueeze(0) <= cols.unsqueeze(1))
    return allow


def build_causal_mask(T: int, device=None) -> torch.Tensor:
    return torch.tril(torch.ones((T, T), dtype=torch.bool, device=device))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # attn_mask: bool (T, T), True = attend. Convert to additive float mask for MPS compatibility.
        float_mask = torch.zeros((T, T), dtype=q.dtype, device=q.device)
        float_mask.masked_fill_(~attn_mask, float("-inf"))

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=float_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = 4 * cfg.n_embd
        self.fc1 = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cos, sin, attn_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class Grid2DGPT(nn.Module):
    def __init__(self, cfg: GPTConfig, use_fim_head: bool = False):
        super().__init__()
        self.cfg = cfg
        self.use_fim_head = use_fim_head
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying

        if use_fim_head:
            # Lightweight projection into the SAME tied unembedding (minimal extra params)
            self.fim_proj = nn.Sequential(
                nn.Linear(cfg.n_embd, cfg.n_embd, bias=False),
                nn.GELU(),
                RMSNorm(cfg.n_embd),
            )
        else:
            self.fim_proj = None

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_hidden(self, idx: torch.Tensor, mask_type: str = "causal", K: int = None, L: int = None) -> torch.Tensor:
        B, T = idx.shape
        device = idx.device
        cos, sin = build_rope_cache(T, self.cfg.n_embd // self.cfg.n_head, self.cfg.rope_theta, device=device)

        if mask_type == "causal":
            attn_mask = build_causal_mask(T, device=device)
        elif mask_type == "grid2d":
            K = K or self.cfg.K
            L = L or self.cfg.L
            assert T == K * L, f"Expected T={K*L}, got {T}"
            attn_mask = build_grid2d_mask(K, L, device=device)
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")

        x = self.wte(idx)
        for blk in self.blocks:
            x = blk(x, cos, sin, attn_mask)
        return self.ln_f(x)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor = None,
        mask_type: str = "causal",
        compute_fim: bool = False,
        K: int = None,
        L: int = None,
    ):
        """
        idx:     (B, T) input token ids
        targets: (B, T) next-token targets (idx shifted by 1 in the original stream)
        """
        h = self.forward_hidden(idx, mask_type=mask_type, K=K, L=L)
        logits = self.lm_head(h)

        if targets is None:
            return logits, {}

        ntp_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        metrics = {"ntp_loss": ntp_loss.item()}
        total_loss = ntp_loss

        if compute_fim and self.fim_proj is not None:
            K = K or self.cfg.K
            L = L or self.cfg.L
            # Reshape hidden states & inputs to (B, K, L, ...)
            B = idx.shape[0]
            h_grid = h.view(B, K, L, -1)
            idx_grid = idx.view(B, K, L)

            # For every row r >= 1 and col l in 0..L-2:
            # h_grid[:, r, l] has receptive field rows 0..r up to col l (NEVER sees row r-1, col l+1!)
            # Predict the start of the missing gap in the previous row: idx_grid[:, r-1, l+1]
            h_fim = h_grid[:, 1:, :-1, :]              # (B, K-1, L-1, C)
            fim_targets = idx_grid[:, :-1, 1:]         # (B, K-1, L-1)

            fim_logits = self.lm_head(self.fim_proj(h_fim))
            fim_loss = F.cross_entropy(fim_logits.reshape(-1, fim_logits.size(-1)), fim_targets.reshape(-1))
            total_loss = ntp_loss + self.cfg.fim_weight * fim_loss
            metrics["fim_loss"] = fim_loss.item()

            with torch.no_grad():
                fim_acc = (fim_logits.argmax(dim=-1) == fim_targets).float().mean().item()
                metrics["fim_acc"] = fim_acc

        metrics["total_loss"] = total_loss.item()
        return total_loss, metrics


def analyze_flops_and_kv(cfg: GPTConfig, mode: str, N_docs: int) -> dict:
    """
    Exact analytical FLOPs (forward pass, 2*M*N per matmul) and KV-cache stats
    for a single step containing the EXACT SAME N_docs * K * L tokens.
    """
    L, K, D, n_layer = cfg.L, cfg.K, cfg.n_embd, cfg.n_layer
    total_tokens = N_docs * K * L

    # Per-token linear FLOPs per layer: QKV (3*D^2) + Out (D^2) + MLP (8*D^2) = 12*D^2 -> 24*D^2 FLOPs
    linear_flops = n_layer * total_tokens * (24 * D * D)
    # LM head FLOPs: 2 * total_tokens * D * vocab
    head_flops = 2 * total_tokens * D * cfg.vocab_size
    if mode == "grid2d_ntp_fim":
        fim_tokens = N_docs * (K - 1) * (L - 1)
        head_flops += 2 * fim_tokens * (D * D + D * cfg.vocab_size)

    # Exact active attention pairs (q, k) per layer across the batch:
    if mode == "ntp_L":
        # N_docs * K independent causal chunks of length L
        active_pairs = N_docs * K * (L * (L + 1) // 2)
        kv_cache_tokens_per_seq = L
    elif mode == "ntp_2L":
        # N_docs full causal sequences of length K*L
        T = K * L
        active_pairs = N_docs * (T * (T + 1) // 2)
        kv_cache_tokens_per_seq = T
    elif mode in ("grid2d_ntp", "grid2d_ntp_fim"):
        # Mask: r' <= r AND c' <= c
        # Number of valid (r', r) pairs = K*(K+1)/2; number of valid (c', c) pairs = L*(L+1)/2
        active_pairs = N_docs * (K * (K + 1) // 2) * (L * (L + 1) // 2)
        kv_cache_tokens_per_seq = K * L
    else:
        raise ValueError(mode)

    # Attention FLOPs per active (q, k) pair: QK^T (2*D) + AV (2*D) = 4*D FLOPs
    attn_flops = n_layer * active_pairs * (4 * D)
    total_fwd_flops = linear_flops + head_flops + attn_flops

    # KV cache size per sequence in fp16 (2 bytes): 2 (K,V) * n_layer * kv_tokens * D * 2 bytes
    kv_bytes_per_seq = 2 * n_layer * kv_cache_tokens_per_seq * D * 2

    return {
        "mode": mode,
        "tokens_per_step": total_tokens,
        "active_attn_pairs": active_pairs,
        "attn_flops_M": attn_flops / 1e6,
        "total_fwd_flops_M": total_fwd_flops / 1e6,
        "kv_kb_per_seq_fp16": kv_bytes_per_seq / 1024.0,
    }
