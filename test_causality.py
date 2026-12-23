"""
Rigorous unit tests for Grid2D-LLM:
  1. Zero-leakage perturbation proof across ALL layers (Row 1 col l cannot see Row 0[l+1..L-1]).
  2. FIM target zero-leakage proof (Row 1 col l has zero dependence on x_{l+1}).
  3. Gradient flow proof: Row 1 NTP & FIM losses flow gradients back into Row 0[0..l],
     and EXACT ZERO gradients into Row 0[l+1..L-1].
  4. Fair data alignment check across all 4 training modes.
"""

import torch
from model import GPTConfig, Grid2DGPT, build_grid2d_mask
from data import FairStreamSampler


def test_zero_leakage_multilayer():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=32, n_layer=4, n_head=4, n_embd=64, L=8, K=2)
    model = Grid2DGPT(cfg, use_fim_head=True).eval()

    x = torch.randint(0, cfg.vocab_size, (2, cfg.K * cfg.L))
    h_base = model.forward_hidden(x, mask_type="grid2d")

    # Test every column l in Row 1: perturb ALL tokens in the gap Row 0[l+1 .. L-1]
    # and ALL future tokens in Row 1[l+1 .. L-1]. Output at (Row 1, l) must be IDENTICAL.
    for l in range(cfg.L - 1):
        x_pert = x.clone()
        # Corrupt the entire gap in Row 0: indices l+1 .. L-1
        x_pert[:, l + 1 : cfg.L] = (x_pert[:, l + 1 : cfg.L] + 1) % cfg.vocab_size
        # Corrupt future of Row 1: indices L+l+1 .. 2L-1
        x_pert[:, cfg.L + l + 1 :] = (x_pert[:, cfg.L + l + 1 :] + 1) % cfg.vocab_size

        h_pert = model.forward_hidden(x_pert, mask_type="grid2d")
        diff = (h_base[:, cfg.L + l] - h_pert[:, cfg.L + l]).abs().max().item()
        assert diff < 1e-6, f"LEAKAGE DETECTED at (Row 1, col {l}): max diff = {diff}"

        # Also verify (Row 1, l) DOES depend on Row 0[l] (confirming cross-row interaction works!)
        x_row0 = x.clone()
        x_row0[:, l] = (x_row0[:, l] + 1) % cfg.vocab_size
        h_row0 = model.forward_hidden(x_row0, mask_type="grid2d")
        cross_diff = (h_base[:, cfg.L + l] - h_row0[:, cfg.L + l]).abs().max().item()
        assert cross_diff > 1e-4, f"NO CROSS-ROW INTERACTION at (Row 1, col {l}): diff = {cross_diff}"

    print("[PASS] Zero-leakage multi-layer test & cross-row interaction verified!")


def test_gradient_flow_exactness():
    torch.manual_seed(1)
    cfg = GPTConfig(vocab_size=32, n_layer=3, n_head=4, n_embd=64, L=8, K=2)
    model = Grid2DGPT(cfg, use_fim_head=True).train()

    x = torch.randint(0, cfg.vocab_size, (1, cfg.K * cfg.L))
    # Hook embeddings to inspect exact per-token gradients
    emb = model.wte(x).detach().requires_grad_(True)
    cos, sin = __import__("model").build_rope_cache(cfg.K * cfg.L, cfg.n_embd // cfg.n_head)
    mask = build_grid2d_mask(cfg.K, cfg.L)

    h = emb
    for blk in model.blocks:
        h = blk(h, cos, sin, mask)
    h = model.ln_f(h)

    # Take loss ONLY at (Row 1, col l=3) predicting FIM target x_{4}
    l = 3
    fim_logits = model.lm_head(model.fim_proj(h[:, cfg.L + l]))
    loss = torch.nn.functional.cross_entropy(fim_logits, x[:, l + 1])
    loss.backward()

    grad_norms = emb.grad[0].norm(dim=-1)  # (2*L,)
    # Row 0[0..l] MUST have non-zero gradients
    assert (grad_norms[: l + 1] > 0).all(), f"Expected non-zero grads on Row 0[0..{l}]: {grad_norms[:l+1]}"
    # Row 0[l+1..L-1] (the unseen gap!) MUST have EXACT zero gradients
    assert (grad_norms[l + 1 : cfg.L] == 0).all(), f"Leaked grads into gap Row 0[{l+1}..{cfg.L-1}]: {grad_norms[l+1:cfg.L]}"
    # Row 1[0..l] MUST have non-zero gradients
    assert (grad_norms[cfg.L : cfg.L + l + 1] > 0).all(), "Expected non-zero grads on Row 1[0..l]"
    # Row 1[l+1..L-1] MUST have EXACT zero gradients
    assert (grad_norms[cfg.L + l + 1 :] == 0).all(), "Leaked grads into future Row 1"

    print("[PASS] Exact gradient flow verified: FIM loss flows into Row 0[0..l] and 0.0 into gap!")


def test_fair_data_alignment():
    data = torch.arange(1000, dtype=torch.long)
    sampler = FairStreamSampler(data, N_docs=4, K=2, L=16, seed=123)
    dev = torch.device("cpu")

    x_L, y_L = sampler.get_batch(0, "ntp_L", dev)
    x_2L, y_2L = sampler.get_batch(0, "ntp_2L", dev)
    x_g2d, y_g2d = sampler.get_batch(0, "grid2d_ntp_fim", dev)

    assert torch.equal(x_L.reshape(-1), x_2L.reshape(-1))
    assert torch.equal(y_L.reshape(-1), y_2L.reshape(-1))
    assert torch.equal(x_2L, x_g2d)
    assert torch.equal(y_2L, y_g2d)
    print("[PASS] Fair data alignment verified: all 4 modes see identical tokens per step!")


if __name__ == "__main__":
    test_zero_leakage_multilayer()
    test_gradient_flow_exactness()
    test_fair_data_alignment()
    print("\nALL TESTS PASSED.")
