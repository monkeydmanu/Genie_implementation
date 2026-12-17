import torch

from geanies.blocks import FSQ, STBlock, STTransformer


def test_fsq_roundtrip_and_gradient():
    fsq = FSQ([8, 5, 5, 5])
    assert fsq.codebook_size == 1000
    z = torch.randn(64, 4, requires_grad=True)
    q = fsq(z)
    assert torch.allclose(fsq.from_indices(fsq.to_indices(q)), q.detach(), atol=1e-6)
    assert fsq.to_indices(q).max() < 1000
    all_codes = fsq.from_indices(torch.arange(1000))
    assert len(torch.unique(fsq.to_indices(all_codes))) == 1000  # bijection
    q.sum().backward()
    assert z.grad.abs().sum() > 0  # le straight-through laisse passer le gradient


def test_temporal_causality():
    torch.manual_seed(0)
    model = STTransformer(dim=32, heads=4, depth=2, P=16, T=6, causal=True).eval()
    x = torch.randn(2, 6, 16, 32)
    x2 = x.clone()
    x2[:, 3] += 1.0  # on modifie la frame 3
    with torch.no_grad():
        y, y2 = model(x), model(x2)
    assert torch.allclose(y[:, :3], y2[:, :3], atol=1e-5)  # les frames 0..2 ne voient pas le futur
    assert not torch.allclose(y[:, 3:], y2[:, 3:])


def test_adaln_zero_starts_as_identity():
    blk = STBlock(dim=32, heads=4, causal=True, cond_dim=8)
    x, cond = torch.randn(2, 5, 16, 32), torch.randn(2, 5, 8)
    assert torch.equal(blk(x, cond), x)
