import torch
from circuitbreaker.surgery.projector import build_subspace_projector, project_off


def test_projector_kills_subspace():
    torch.manual_seed(0)
    D = torch.randn(32, 4)
    D = D / D.norm(dim=0, keepdim=True)
    P = build_subspace_projector(D, eta=1e-6)
    # P should be (approximately) idempotent
    assert torch.allclose(P @ P, P, atol=1e-3)
    # Vectors in span(D) should be (mostly) preserved by P
    coef = torch.randn(4)
    v = D @ coef
    assert torch.allclose(P @ v, v, atol=1e-2)


def test_project_off_removes_concept_direction():
    torch.manual_seed(0)
    D = torch.randn(16, 2); D = D / D.norm(dim=0, keepdim=True)
    P = build_subspace_projector(D, eta=1e-6)
    W = torch.randn(8, 16)
    W2 = project_off(P, W.T).T
    # W2 columns should have small inner product with D columns
    inner = (W2 @ D).abs().max().item()
    assert inner < 1e-2
