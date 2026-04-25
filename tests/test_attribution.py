import torch
from circuitbreaker.attribution.contrastive import contrastive_score, StreamingMoments


def test_contrastive_score_separates_means():
    torch.manual_seed(0)
    pos = torch.randn(64, 8) + torch.tensor([2.0, 0, 0, 0, 0, 0, 0, 0])
    neg = torch.randn(64, 8)
    s = contrastive_score(pos, neg)
    # First feature should have the largest absolute score
    assert s.abs().argmax() == 0


def test_streaming_moments_match_batch():
    torch.manual_seed(0)
    x = torch.randn(1024, 4)
    m = StreamingMoments(4)
    for chunk in x.split(64):
        m.update_batch(chunk)
    assert torch.allclose(m.mean.to(torch.float32), x.mean(0), atol=1e-4)
    assert torch.allclose(m.variance.to(torch.float32), x.var(0, unbiased=True), atol=1e-2)
