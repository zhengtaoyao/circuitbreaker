import torch
from circuitbreaker.sae.topk import TopKSAE, BatchTopKSAE
from circuitbreaker.sae.jumprelu import JumpReLUSAE


def test_topk_sae_shapes_and_recon():
    torch.manual_seed(0)
    sae = TopKSAE(d_model=64, n_features=128, k=8)
    h = torch.randn(32, 64)
    h_hat, z, info = sae(h)
    assert h_hat.shape == h.shape
    assert z.shape == (32, 128)
    assert (z != 0).sum(-1).max().item() <= 8


def test_batchtopk_sae_average_l0():
    torch.manual_seed(0)
    sae = BatchTopKSAE(d_model=32, n_features=128, k=4)
    h = torch.randn(16, 32)
    h_hat, z, _ = sae(h)
    avg_l0 = (z != 0).float().sum(-1).mean().item()
    assert 1.0 <= avg_l0 <= 8.0


def test_jumprelu_sae_grads():
    torch.manual_seed(0)
    sae = JumpReLUSAE(d_model=16, n_features=64, threshold_init=0.05)
    h = torch.randn(8, 16, requires_grad=True)
    h_hat, z, info = sae(h)
    loss = ((h_hat - h) ** 2).mean() + 1e-3 * z.abs().mean()
    loss.backward()
    assert sae.W_enc.grad is not None
    assert sae.log_theta.grad is not None
